// Host guards shared by serial and parallel workers. They can be exercised
// with a recording transport independently of the Python/CUDA entry points.
class BfsWorkerScope {
public:
    WorkerStreams& streams;
    bool finished = false;

    explicit BfsWorkerScope(bool enabled)
        : streams(gpu_easygraph::runtime::worker_streams()),
          previous_(bfs_worker_profile_enabled) {
        bfs_worker_profile_enabled = enabled;
    }
    ~BfsWorkerScope() {
        bfs_worker_profile_enabled = previous_;
        if (finished) return;
        // A failed submission can leave earlier copies in flight. Drain this
        // worker before its buffers can be reused, preserving the first error.
        cudaStreamSynchronize(streams.compute());
        cudaStreamSynchronize(streams.pack());
        cudaStreamSynchronize(streams.transfer());
        cudaGetLastError();
    }
private:
    bool previous_;
};

// Pull reads outgoing rows as incoming rows. Compare global IDs, since a
// partition numbers owned vertices before halos even in a sorted CSR.
void require_bfs_reverse_edges(const PartitionedBfsPlan& plan) {
    std::map<std::uint64_t, std::vector<std::uint64_t>> unordered_rows;
    for (const auto& part : plan.partitions) {
        for (std::size_t u = 0; u < part.owned_vertex_count; ++u) {
            const auto source = part.local_to_global[u];
            for (int edge = part.offsets[u]; edge < part.offsets[u + 1]; ++edge) {
                const std::size_t target = part.indices[edge];
                const auto global = part.local_to_global[target];
                const auto& owner = plan.partitions[part.owners[target]];
                const auto v = target < part.owned_vertex_count ? target : plan.owner_local(global);
                const int first = owner.offsets[v], last = owner.offsets[v + 1];
                // Memory CSR rows are sorted by global destination. Manifests
                // can use other orders, so a failed lookup needs an exact check.
                int lo = first, hi = last;
                while (lo < hi) {
                    const int mid = lo + (hi - lo) / 2;
                    if (owner.local_to_global[owner.indices[mid]] < source) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < last && owner.local_to_global[owner.indices[lo]] == source) continue;
                // Index an unordered hub once for all its neighbors.
                // Sorted symmetric CSR needs no scratch.
                auto& row = unordered_rows[global];
                if (row.empty()) {
                    row.reserve(last - first);
                    for (int i = first; i < last; ++i)
                        row.push_back(owner.local_to_global[owner.indices[i]]);
                    std::sort(row.begin(), row.end());
                }
                if (!std::binary_search(row.begin(), row.end(), source))
                    throw std::invalid_argument("BFS dense pull requires a symmetric CSR: missing reverse edge");
            }
        }
    }
}

struct BfsPinnedHostState {
    std::mutex lease_mutex;
    std::vector<std::shared_ptr<PinnedHostBuffer> > host_payloads;
    std::vector<std::shared_ptr<PinnedHostBuffer> > host_counts;
    std::vector<std::shared_ptr<PinnedHostBuffer> > output_buffers;
    std::vector<gpu_easygraph::runtime::GpuLocalPinnedAllocationInfo> output_placement;
    std::size_t allocation_count = 0;
    std::size_t retained_bytes = 0;

    void clear() {
        host_payloads.clear();
        host_counts.clear();
        output_buffers.clear();
        output_placement.clear();
        retained_bytes = 0;
        allocation_count = 0;
    }

    void grow(std::shared_ptr<PinnedHostBuffer>& buffer, std::size_t bytes) {
        if (bytes == 0 || (buffer && buffer->size() >= bytes)) return;
        const std::size_t old_bytes = buffer ? buffer->size() : 0U;
        buffer.reset();
        buffer = std::make_shared<PinnedHostBuffer>(bytes);
        retained_bytes += bytes - old_bytes;
        ++allocation_count;
    }

    void ensure(const PartitionedBfsPlan& plan, bool use_host_staging, bool pull,
                bool numa_local_output, int colocated_device, std::size_t output_width) {
        const std::size_t count = plan.partitions.size();
        host_counts.resize(count);
        output_buffers.resize(count);
        output_placement.resize(count);
        host_payloads.resize(count * count);
        for (std::size_t rank = 0; rank < count; ++rank) {
            grow(host_counts[rank], (colocated_device >= 0 ? 1U : count + 1U) * sizeof(int));
            const std::size_t bytes = plan.partitions[rank].owned_vertex_count * output_width;
            const int device = colocated_device >= 0 ? colocated_device : plan.partitions[rank].device_id;
            if (numa_local_output && bytes && (!output_buffers[rank] || output_buffers[rank]->size() < bytes ||
                                               output_placement[rank].logical_device != device)) {
                const std::size_t previous = output_buffers[rank] ? output_buffers[rank]->size() : 0;
                output_buffers[rank].reset();
                output_buffers[rank] = gpu_easygraph::runtime::make_gpu_local_pinned_host_buffer(
                    bytes, device, &output_placement[rank]);
                retained_bytes = retained_bytes - previous + bytes;
                ++allocation_count;
            } else if (!numa_local_output) {
                const bool allocation_needed = bytes && (!output_buffers[rank] || output_buffers[rank]->size() < bytes);
                grow(output_buffers[rank], bytes);
                if (allocation_needed) output_placement[rank].allocation_cpu = sched_getcpu();
            }
        }
        if (use_host_staging) {
            for (std::size_t source = 0; source < count; ++source) {
                const BfsDenseRouteLayout dense_layout =
                    gpu_easygraph::runtime::build_bfs_dense_route_layout(plan, source);
                for (std::size_t destination = 0; destination < count; ++destination) {
                    const std::size_t capacity = plan.route(source, destination).capacity();
                    if (!pull && !capacity) continue;
                    const std::size_t dense_words =
                        dense_layout.outgoing_word_offsets[destination + 1U] -
                        dense_layout.outgoing_word_offsets[destination];
                    grow(host_payloads[source * count + destination], std::max(
                        capacity * sizeof(int), dense_words * sizeof(std::uint32_t)));
                }
            }
        }
    }
};

// Only the caller owns the lock. Keep every borrowed buffer through the gang
// drain and the last caller-side scatter, including when reuse is disabled.
struct BfsPinnedLease {
    std::shared_ptr<BfsPinnedHostState> state;
    std::unique_lock<std::mutex> lock;
    bool reuse, cache_hit = false;
    double wait_seconds = 0.0, release_seconds = 0.0;
    std::size_t new_allocations = 0, working_bytes = 0;

    BfsPinnedLease(std::string key, const PartitionedBfsPlan& plan,
                   bool use_host_staging, bool pull, bool numa_local_output,
                   int colocated_device, std::size_t output_width) {
        const char* setting = std::getenv("EGMGPU_BFS_PINNED_REUSE");
        reuse = !setting || std::string(setting) != "0";
        py::gil_scoped_release release;
        if (reuse) {
            key += numa_local_output ? ":numa-local-output" : ":caller-output";
            state = std::static_pointer_cast<BfsPinnedHostState>(
                gpu_easygraph::runtime::runtime_manager().acquire_resident_resource(
                    key, []() { return std::make_shared<BfsPinnedHostState>(); }, &cache_hit));
        } else {
            state = std::make_shared<BfsPinnedHostState>();
        }
        const auto begin = SteadyClock::now();
        lock = std::unique_lock<std::mutex>(state->lease_mutex);
        wait_seconds = elapsed_seconds(begin, SteadyClock::now());
        // A serial worker can serve different numbers of virtual partitions.
        if (state->host_counts.size() != plan.partitions.size()) {
            state->clear();
            cache_hit = false;
        }
        const auto before = state->allocation_count;
        try {
            state->ensure(plan, use_host_staging, pull, numa_local_output,
                          colocated_device, output_width);
        } catch (...) {
            state->clear();
            throw;
        }
        new_allocations = state->allocation_count - before;
        working_bytes = state->retained_bytes;
    }

    void finish(SharedBfsExecution& shared) {
        const auto begin = SteadyClock::now();
        shared.host_payloads.clear();
        shared.host_counts.clear();
        shared.output_buffers.clear();
        lock = std::unique_lock<std::mutex>();
        state.reset();
        if (!reuse) release_seconds = elapsed_seconds(begin, SteadyClock::now());
    }

    void report(py::dict& out) const {
        out["host_pinned_release_seconds"] = release_seconds;
        out["host_pinned_lease_wait_seconds"] = wait_seconds;
        out["host_pinned_reuse"] = reuse;
        out["host_pinned_cache_hit"] = cache_hit;
        out["host_pinned_new_allocations"] = new_allocations;
        out["host_pinned_working_bytes"] = working_bytes;
        out["host_pinned_retained_bytes"] = reuse ? working_bytes : 0U;
    }
};

#ifdef EASYGRAPH_ENABLE_GPU
SharedBfsExecution::SharedBfsExecution(
    const PartitionedBfsPlan& plan,
    const std::shared_ptr<BfsPinnedHostState>& pinned,
    BfsFrontierPolicy requested_policy,
    const BfsFrontierThresholds& calibrated_thresholds)
    : barrier(plan.partitions.size()),
      ranks(plan.partitions.size()),
      global_active(0),
      iterations(0),
      converged(false),
      policy(requested_policy),
      thresholds(calibrated_thresholds),
      selected_kind(BfsFrontierKind::Sparse),
      phases(plan.partitions.size(), "not_started"),
      host_payloads(pinned->host_payloads),
      host_counts(pinned->host_counts),
      output_buffers(pinned->output_buffers) {}

// One physical GPU executes the original owner partitions in global BFS
// levels. Complete remote candidate exchange is retained within that device.
py::dict run_serial_partitioned_bfs(
    const std::shared_ptr<MultiPartitionGraph>& graph, std::uint64_t source,
    std::uint64_t max_iterations, const std::string& frontier_policy_text,
    int device, double dense_vertex_enter, double dense_vertex_exit,
    double dense_edge_enter, double dense_edge_exit, double dense_boundary_enter) {
    if (!graph || !graph->vertex_count())
        throw std::invalid_argument("serial-partition BFS requires a nonempty graph");
    if (source >= graph->vertex_count())
        throw std::out_of_range("BFS source vertex is outside the graph");
    const auto status = gpu_easygraph::runtime::runtime_manager().status();
    if (!status.running || std::find(status.device_ids.begin(), status.device_ids.end(), device) == status.device_ids.end())
        throw std::invalid_argument("serial-partition BFS device outside active runtime");
    std::vector<int> virtual_devices;
    for (const auto& part : graph->partitions()) virtual_devices.push_back(part.device_id);
    // Upload ownership ranks are virtual. Their group describes the original
    // partition layout; device_id describes the single actual placement.
    if (std::find(virtual_devices.begin(), virtual_devices.end(), device) == virtual_devices.end())
        throw std::invalid_argument("serial BFS target must name one original logical partition device");
    const auto policy = gpu_easygraph::runtime::parse_bfs_frontier_policy(frontier_policy_text);
    BfsFrontierThresholds thresholds;
    thresholds.dense_vertex_enter=dense_vertex_enter; thresholds.dense_vertex_exit=dense_vertex_exit;
    thresholds.dense_edge_enter=dense_edge_enter; thresholds.dense_edge_exit=dense_edge_exit;
    thresholds.dense_boundary_enter=dense_boundary_enter;
    gpu_easygraph::runtime::validate_bfs_frontier_thresholds(thresholds);
    const char* edge_setting = std::getenv("EGMGPU_BFS_EDGE_SCHEDULE");
    const std::string edge_schedule = edge_setting ? edge_setting : "warp";
    if (edge_schedule != "warp" && edge_schedule != "thread")
        throw std::invalid_argument("EGMGPU_BFS_EDGE_SCHEDULE must be thread or warp");
    const int sparse_ctas_per_row = bfs_sparse_ctas_per_row(edge_schedule);
    const bool profile = bfs_profile_setting("EGMGPU_BFS_SERIAL_PROFILE",
        bfs_profile_setting("EGMGPU_BFS_PROFILE", false));
    const bool direct_assembly = bfs_direct_result_assembly();
    const BfsHostAssembly host_assembly = bfs_host_assembly(true, direct_assembly);
    const bool core_output_team16 = owner_output::enabled(true);
    if (core_output_team16 && host_assembly != BfsHostAssembly::Workers)
        throw std::invalid_argument("serial BFS team16 requires worker host assembly");
    // One actual GPU worker executes every virtual owner sequentially.
    const int core_output_width = core_output_team16 ? owner_output::requested_width(1U) : 1;
    const auto core_output_placement = std::make_shared<const owner_output::CpuPlacement>(
        owner_output::parse_placement(core_output_team16, 1U));
    const bool numa_local_output = bfs_numa_local_output();
    const BfsDenseDirection dense_direction = bfs_dense_direction(*graph);
    auto begin = SteadyClock::now();
    const auto acquired = acquire_bfs_plan(*graph, virtual_devices, dense_direction.pull, device);
    const double preparation_wall=elapsed_seconds(begin,SteadyClock::now());
    const auto plan=acquired.plan;
    const std::size_t count=plan->partitions.size(), source_rank=plan->owner_rank(source), source_local=plan->owner_local(source);
    if (!max_iterations) max_iterations=graph->vertex_count();
    begin=SteadyClock::now();
    BfsPinnedLease pinned("bfs:serial:pinned:"+std::to_string(device), *plan, false,
                          dense_direction.pull, numa_local_output, device, sizeof(std::int64_t));
    const double pinned_wall=elapsed_seconds(begin,SteadyClock::now());
    begin=SteadyClock::now();
    auto assembled_distances=allocate_bfs_host_output(plan->vertex_count,host_assembly);
    const double host_result_allocation_seconds=elapsed_seconds(begin,SteadyClock::now());
    const auto task_preparation_begin=SteadyClock::now();
    auto shared=std::make_shared<SharedBfsExecution>(*plan,pinned.state,policy,thresholds);
    shared->record_frontier=profile;
    shared->host_assembly=host_assembly;
    shared->core_output_team16=core_output_team16;
    shared->core_output_width=core_output_width;
    shared->core_output_workers=1U;
    shared->core_output_placement=core_output_placement;
    shared->host_usage_profile=bfs_profile_setting("EGMGPU_BFS_HOST_USAGE_PROFILE",false);
    shared->worker_gpu_numa=bfs_worker_gpu_numa();
    shared->assembled_distances=std::move(assembled_distances);
    auto wall=std::make_shared<std::map<std::string,double> >();
    auto events=std::make_shared<std::map<std::string,double> >();
    for(auto& part:shared->ranks){part.warp_edges=edge_schedule=="warp";part.sparse_ctas_per_row=sparse_ctas_per_row;part.direct_routes=true;part.move_output=true;part.trim_barriers=true;}
    std::vector<gpu_easygraph::runtime::NativeRuntime::Task> tasks;
    tasks.push_back([shared,plan,wall,events,count,source_rank,source_local,max_iterations,profile,dense_direction](int worker_device){
        BfsWorkerScope worker(profile);
        if(shared->host_usage_profile)shared->serial_worker_usage.start();
        gpu_easygraph::runtime::run_with_gpu_worker_cpu_placement(
            worker_device,shared->worker_gpu_numa,shared->host_usage_profile,&shared->serial_cpu_placement,[&](){
        auto& registry=gpu_easygraph::runtime::partitioned_bfs_state_registry();
        auto start=SteadyClock::now();
        for(std::size_t rank=0;rank<count;++rank){
            auto& part=shared->ranks[rank];
            part.view=registry.acquire(*plan->prepared_uploads[rank],&part.device_view_cache_hit,&part.shared_arrays);
            part.workspace=registry.workspace(part.view,part.sparse_ctas_per_row!=0);
            part.high_degree_workspace_bytes=part.workspace->high_degree_capacity_bytes();
            part.resident_bytes=part.view->resident_bytes()+part.workspace->capacity_bytes();
        }
        (*wall)["state_acquire"]=elapsed_seconds(start,SteadyClock::now());
        const auto stream=worker.streams.compute();
        CudaEventTimer init_timer("measure serial BFS initialization"),
            scan_timer("measure serial BFS expansion"),combine_timer("measure serial BFS combine"),
            control_timer("measure serial BFS level counts"),output_timer("measure serial BFS output");
        init_timer.start(stream);start=SteadyClock::now();
        for(std::size_t rank=0;rank<count;++rank){
            auto& part=shared->ranks[rank];const auto& view=part.view->view();auto& work=*part.workspace;
            if(view.outgoing_route_offsets.back())check_cuda(cudaMemsetAsync(work.send_flags(),0,
                view.outgoing_route_offsets.back()*sizeof(int),stream),"clear serial BFS remote seen");
            gpu_easygraph::partitioned::initialize_bfs_frontiers(work.distances(),work.current_frontier(),
                work.current_bitmap(),view.owned_vertex_count,rank==source_rank?static_cast<int>(source_local):-1,stream);
            part.current_count=rank==source_rank?1U:0U;
            part.reached_count=part.current_count;
        }
        init_timer.end(stream);(*wall)["initialization_submission"]=elapsed_seconds(start,SteadyClock::now());
        for(std::uint64_t iteration=1;iteration<=max_iterations;++iteration){
            select_frontier(*plan, *shared, iteration);
            const auto kind = shared->selected_kind;
            start=SteadyClock::now();scan_timer.start(stream);
            // Convert every owner before any pull replica reads a peer's
            // current bitmap. All operations use this same ordered stream.
            for(auto& part:shared->ranks){
                const auto& view=part.view->view();auto& work=*part.workspace;
                if(part.begin_round(kind))
                    gpu_easygraph::partitioned::build_bfs_frontier_bitmap(work.current_frontier(),part.current_count,work.current_bitmap(),view.owned_vertex_count,stream);
            }
            if(kind==BfsFrontierKind::Dense && dense_direction.pull){
                for(std::size_t destination=0;destination<count;++destination){
                    auto& work=*shared->ranks[destination].workspace;
                    for(std::size_t source=0;source<count;++source){
                        const auto words=work.dense_send_word_count(source);
                        if(source==destination||!words)continue;
                        check_cuda(cudaMemcpyAsync(work.dense_send_bitmap(source),shared->ranks[source].workspace->current_bitmap(),
                            words*sizeof(std::uint32_t),cudaMemcpyDeviceToDevice,stream),"serial BFS immutable pull frontier replica");
                    }
                }
            }
            for(std::size_t rank=0;rank<count;++rank){
                auto& part=shared->ranks[rank];const auto& view=part.view->view();auto& work=*part.workspace;
                if(work.next_count())check_cuda(cudaMemsetAsync(work.next_count(),0,sizeof(int),stream),"clear serial BFS next count");
                if(kind==BfsFrontierKind::Sparse){
                    if(!part.current_count)continue;
                    if(view.outgoing_route_offsets.back())
                        check_cuda(cudaMemsetAsync(work.send_counts(),0,count*sizeof(int),stream),"clear serial BFS send counts");
                    gpu_easygraph::partitioned::expand_bfs_sparse(view.offsets,view.indices,view.halo_route_slots,
                        work.distances(),work.current_frontier(),part.current_count,work.next_frontier(),work.next_count(),work.send_flags(),
                        view.owned_vertex_count,iteration,stream,part.warp_edges,view.route_destination_ranks,
                        view.route_owner_local_ids,view.outgoing_route_offsets_device,work.send_values(0),work.send_counts(),
                        part.sparse_ctas_per_row,work.high_degree_rows(),work.high_degree_control(),work.high_degree_grid_limit());
                }else{
                    const auto words=gpu_easygraph::runtime::bfs_bitmap_word_count(view.owned_vertex_count);
                    if(words)check_cuda(cudaMemsetAsync(work.next_bitmap(),0,words*sizeof(std::uint32_t),stream),"clear serial BFS next bitmap");
                    if(dense_direction.pull){
                        gpu_easygraph::partitioned::expand_bfs_pull(view.offsets,view.indices,view.halo_route_slots,
                            view.route_destination_ranks,view.route_owner_local_ids,view.outgoing_dense_word_offsets_device,
                            work.distances(),work.current_bitmap(),work.dense_send_bitmap(0),work.next_bitmap(),work.next_frontier(),
                            work.next_count(),view.owned_vertex_count,iteration,stream,dense_direction.lanes);
                        continue;
                    }
                    if(!part.current_count)continue;
                    const auto outgoing=view.outgoing_dense_word_offsets.back();
                    if(view.outgoing_route_offsets.back())check_cuda(cudaMemsetAsync(work.dense_send_bitmap(0),0,outgoing*sizeof(std::uint32_t),stream),"clear serial BFS outgoing bitmap");
                    gpu_easygraph::partitioned::expand_bfs_dense(view.offsets,view.indices,view.halo_route_slots,
                        view.route_destination_ranks,view.route_owner_local_ids,view.outgoing_dense_word_offsets_device,work.distances(),
                        work.current_bitmap(),work.next_bitmap(),work.next_frontier(),work.next_count(),work.dense_send_bitmap(0),
                        view.owned_vertex_count,iteration,stream,part.warp_edges,work.send_flags());
                }
            }
            scan_timer.end(stream);(*wall)["expansion_submission"]+=elapsed_seconds(start,SteadyClock::now());
            start=SteadyClock::now();combine_timer.start(stream);
            for(std::size_t destination=0;destination<count && !(kind==BfsFrontierKind::Dense && dense_direction.pull);++destination){
                auto& part=shared->ranks[destination];const auto& view=part.view->view();auto& work=*part.workspace;
                for(std::size_t source=0;source<count;++source){
                    if(!shared->ranks[source].sends_to(destination))continue;
                    auto& sender=*shared->ranks[source].workspace;
                    ++shared->serial_combine_launches;
                    if(kind==BfsFrontierKind::Sparse){
                        gpu_easygraph::partitioned::apply_bfs_owner_candidates_device_count(sender.send_values(destination),
                            sender.send_counts()+destination,plan->route(source,destination).capacity(),work.distances(),
                            work.next_frontier(),work.next_count(),view.owned_vertex_count,iteration,stream);
                    }else{
                        gpu_easygraph::partitioned::apply_bfs_owner_bitmap(sender.dense_send_bitmap(destination),sender.dense_send_word_count(destination),
                            work.distances(),work.next_bitmap(),work.next_frontier(),work.next_count(),view.owned_vertex_count,iteration,stream);
                    }
                }
            }
            combine_timer.end(stream);(*wall)["owner_combine_submission"]+=elapsed_seconds(start,SteadyClock::now());
            start=SteadyClock::now();control_timer.start(stream);
            for(std::size_t rank=0;rank<count;++rank){
                auto& part=shared->ranks[rank];int* target=static_cast<int*>(shared->host_counts[rank]->data());*target=0;
                if(part.workspace->next_count())check_cuda(cudaMemcpyAsync(target,part.workspace->next_count(),sizeof(int),cudaMemcpyDeviceToHost,stream),"serial BFS complete layer count");
            }
            control_timer.end(stream);check_cuda(cudaStreamSynchronize(stream),"serial BFS complete global layer");
            (*wall)["layer_count_and_preceding_work_completion"]+=elapsed_seconds(start,SteadyClock::now());
            if(iteration==1)(*events)["initialization"]=init_timer.seconds();
            (*events)["expansion"]+=scan_timer.seconds();(*events)["owner_combine"]+=combine_timer.seconds();(*events)["layer_count_d2h"]+=control_timer.seconds();
            start=SteadyClock::now();shared->global_active=0;
            for(std::size_t rank=0;rank<count;++rank){
                auto& part=shared->ranks[rank];part.next_count=*static_cast<const int*>(shared->host_counts[rank]->data());
                if(part.next_count<0||static_cast<std::size_t>(part.next_count)>part.view->view().owned_vertex_count)
                    throw std::runtime_error("invalid serial BFS next count");
                shared->global_active+=static_cast<std::size_t>(part.next_count);
                part.reached_count+=static_cast<std::uint64_t>(part.next_count);
            }
            shared->iterations=iteration;shared->converged=shared->global_active==0;
            for(auto& part:shared->ranks){part.current_count=static_cast<std::size_t>(part.next_count);part.workspace->advance_frontier();}
            (*wall)["global_termination"]+=elapsed_seconds(start,SteadyClock::now());
            if(shared->converged)break;
        }
        if(!shared->converged)return;
        if(shared->host_usage_profile){
            shared->serial_before_output_usage.begin=shared->serial_worker_usage.begin;
            shared->serial_before_output_usage.finish();
            shared->serial_output_usage.begin=shared->serial_before_output_usage.end;
        }
        start=SteadyClock::now();output_timer.start(stream);
        for(std::size_t rank=0;rank<count;++rank){
            auto& part=shared->ranks[rank];const auto owned=part.view->view().owned_vertex_count;
            if(owned)check_cuda(cudaMemcpyAsync(shared->output_buffers[rank]->data(),part.workspace->distances(),owned*sizeof(std::int64_t),cudaMemcpyDeviceToHost,stream),"serial BFS complete distances");
        }
        output_timer.end(stream);check_cuda(cudaStreamSynchronize(stream),"serial BFS complete output");
        (*wall)["output_d2h"]=elapsed_seconds(start,SteadyClock::now());(*events)["output_d2h"]=output_timer.seconds();
        if(shared->host_usage_profile)shared->serial_output_usage.finish();
        if(shared->host_assembly==BfsHostAssembly::Workers){
            start=SteadyClock::now();
            for(std::size_t rank=0;rank<count;++rank)assemble_bfs_rank_output(*plan,shared,rank);
            (*wall)["host_owner_assembly"]=elapsed_seconds(start,SteadyClock::now());
        }
        });
        worker.finished=true;
        for(auto& part:shared->ranks){part.workspace.reset();part.view.reset();}
        if(shared->host_usage_profile)shared->serial_worker_usage.finish();
    });
    const double host_task_preparation_seconds=elapsed_seconds(task_preparation_begin,SteadyClock::now());
    begin=SteadyClock::now();
    {py::gil_scoped_release release;gpu_easygraph::runtime::runtime_manager().execute_gang(std::vector<int>(1U,device),std::move(tasks));}
    const double execution_wall=elapsed_seconds(begin,SteadyClock::now());
    if(!shared->converged)throw std::runtime_error("serial-partition BFS did not finish within max_iterations");
    NativeBfsResult native;
    {
        py::gil_scoped_release release;
        native=merge_bfs_result(*plan,shared,true,direct_assembly);
        pinned.finish(*shared);
    }
    begin=SteadyClock::now();
    py::dict out;out["values_dense"]=move_bfs_result_array(&native);
    out["python_materialization_seconds"]=elapsed_seconds(begin,SteadyClock::now());out["native_merge_seconds"]=native.merge_seconds;
    out["state_preparation_seconds"]=preparation_wall;out["host_pinned_preparation_seconds"]=pinned_wall;
    pinned.report(out);
    out["owner_combine_launches"]=shared->serial_combine_launches;
    out["host_plan_cache_hit"]=acquired.cache_hit;out["device_processing_seconds"]=execution_wall;
    out["execution_mode"]="serial_partitions_one_gpu";out["partition_count"]=count;out["physical_gpu_count"]=1;out["devices_used"]=std::vector<int>(1U,device);
    out["source"]=source;out["iterations"]=shared->iterations;out["converged"]=shared->converged;out["reachable_vertex_count"]=native.reachable;
    out["unreachable_vertex_count"]=graph->vertex_count()-native.reachable;out["unreachable_distance"]=-1;
    out["route_mode"]="direct";out["output_mode"]="move";out["sync_mode"]="one_layer_completion";out["edge_schedule"]=edge_schedule;
    out["sparse_schedule"]=bfs_sparse_schedule_name(sparse_ctas_per_row);
    out["high_degree_threshold"]=gpu_easygraph::partitioned::kBfsHighDegreeThreshold;
    out["result_assembly"]=native.direct_assembly?"direct":"zeroed";
    out["host_assembly"]=bfs_host_assembly_name(host_assembly);
    out["core_output_team_version"]="stage4_core_owner_output_v1";
    out["core_output_team_policy"]=core_output_team16?"team16":"original";
    out["core_output_workers"]=1U;
    out["core_output_requested_per_worker"]=core_output_width;
    out["core_output_cpu_placement"]=owner_output::placement_to_python(*core_output_placement);
    py::list core_output_observations;
    for(const auto& part:shared->ranks)
        core_output_observations.append(owner_output::to_python(part.core_output_observation));
    out["core_output_observations"]=std::move(core_output_observations);
    out["host_result_allocation_seconds"]=host_result_allocation_seconds;
    out["host_task_preparation_seconds"]=host_task_preparation_seconds;
    out["host_assembly_timing_scope"]=host_assembly==BfsHostAssembly::Workers
        ?"one physical worker visits owners sequentially; selected CPU team copies/normalizes each owner including first-touch, nested in device_processing wall"
        :"caller sequential owner copy/normalization including first-touch, nested in native_merge wall";
    out["device_processing_timing_scope"]="runtime gang wall including GPU execution, D2H and selected worker CPU output assembly";
    out["output_pinned_placement"]=numa_local_output?"numa_local":"caller";
    out["dense_direction"]=dense_direction.pull?"pull":"push";out["pull_lanes"]=dense_direction.lanes;
    out["serial_expansion_timing_scope"]=dense_direction.pull?"frontier conversion, same-device frontier replication and local expansion":"frontier conversion and local expansion";
    out["frontier_policy"]=frontier_policy_text;out["communication_backend"]="same_device_owner_queues";out["inter_gpu_transfer_bytes"]=0;
    out["complete_output_d2h_bytes"]=graph->vertex_count()*sizeof(std::int64_t);
    out["device_view_cache_hit"]=native.device_view_cache_hit;out["aggregate_resident_device_bytes"]=native.resident_bytes;
    py::list cache_parts;for(std::size_t rank=0;rank<count;++rank){const auto& part=shared->ranks[rank];py::dict item;
        item["partition_rank"]=rank;item["physical_device"]=device;item["device_view_cache_hit"]=part.device_view_cache_hit;
        item["shared_array_hits"]=part.shared_arrays.hits;item["shared_array_new_bytes"]=part.shared_arrays.new_bytes;
        item["shared_array_retained_bytes"]=part.shared_arrays.retained_bytes;item["resident_device_bytes"]=part.resident_bytes;
        item["high_degree_workspace_bytes"]=part.high_degree_workspace_bytes;
        item["host_assembly_seconds"]=part.host_assembly_seconds;
        if(shared->host_usage_profile)item["host_owner_assembly_usage"]=bfs_usage_window_dict(part.host_assembly_usage);
        item["reachable_owned_vertex_count"]=part.reached_count;cache_parts.append(item);}
    out["partition_cache_statistics"]=cache_parts;
    out["host_usage_profile_enabled"]=shared->host_usage_profile;
    out["worker_cpu_placement_policy"]=shared->worker_gpu_numa?"gpu_numa":"none";
    out["serial_worker_cpu_placement"]=bfs_worker_cpu_placement_dict(shared->serial_cpu_placement);
    out["worker_cpu_placement_scope"]="one actual GPU worker task, current allowed mask intersect actual GPU NUMA CPUs; restore before task return; caller assembly is outside this policy";
    if(shared->host_usage_profile){
        py::dict usage;usage["worker_total"]=bfs_usage_window_dict(shared->serial_worker_usage);
        usage["before_output"]=bfs_usage_window_dict(shared->serial_before_output_usage);
        usage["output_gather"]=bfs_usage_window_dict(shared->serial_output_usage);
        out["serial_worker_thread_usage"]=std::move(usage);
        out["host_usage_scope"]="one actual worker, whole worker reported once; logical-rank host owner windows are sequential, nested only in workers mode; caller mode is on another thread after worker completion; wall minus CPU is unattributed blocking/wait/descheduling";
        out["diagnostic_performance_eligible"]=false;
    }
    out["serial_partition_wall_seconds"]=*wall;out["serial_partition_device_seconds"]=profile?py::object(py::cast(*events)):py::none();out["profile_enabled"]=profile;
    report_frontier(out, *shared, true);
    return out;
}
#endif
