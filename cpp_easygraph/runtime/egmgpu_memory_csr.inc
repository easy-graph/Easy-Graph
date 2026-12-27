// Included by egmgpu_partition_loader_bindings.cpp. This path never writes a
// file. It publishes the same byte layout and digests as a range manifest.
namespace easygraph { namespace egmgpu {

struct NativeCSRBuilder {
    using Graph = std::shared_ptr<MultiPartitionGraph>;
    using I = std::int32_t;
    using U = std::uint64_t;

    // Each digest covers one complete array. Process the largest columns
    // first so independent partitions, or topology and weights on one GPU,
    // can overlap without introducing a different digest convention.
    struct DigestJob {
        const unsigned char* data;
        std::size_t bytes;
        std::string* destination;
        const WeightColumn* packed;
    };

    template<class T>
    static void add_job(std::vector<DigestJob>& jobs, const ImmutableHostArray<T>& a,
                        std::string& destination) {
        jobs.push_back({reinterpret_cast<const unsigned char*>(a.data()),
                        static_cast<std::size_t>(a.payload_bytes()), &destination, nullptr});
    }

    struct WeightJob {
        std::future<int> maximum;  // Ready as soon as the last input read is done.
        std::future<std::string> digest;
    };

    static void hash_arrays(const Graph& g, std::vector<WeightJob>& pending) {
        const auto start = BindingClock::now();
        std::vector<DigestJob> jobs;
        jobs.reserve(g->partitions_.size() * 5);
        std::size_t bytes = 0, busy = 0;
        for (auto& part : g->partitions_) {
            add_job(jobs, part.offsets, part.offsets_sha256);
            add_job(jobs, part.indices, part.indices_sha256);
            add_job(jobs, part.owners, part.owners_sha256);
            add_job(jobs, part.local_to_global, part.local_to_global_sha256);
            if (!g->weighted_) continue;
            const auto& weights = part.weights_float64;
            if (std::size_t(part.partition_id) < pending.size()) {
                // Count the logical bytes once. Reclaim slots already free
                // on sparse graphs or partitions with short weight columns.
                bytes += weights.payload_bytes();
                auto& digest = pending[part.partition_id].digest;
                if (digest.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
                    part.weights_sha256 = digest.get();
                else
                    ++busy;
                continue;
            }
            if (weights.packed()) {
                jobs.push_back({nullptr, static_cast<std::size_t>(weights.payload_bytes()),
                                &part.weights_sha256, &weights});
            } else {
                add_job(jobs, weights.dense(), part.weights_sha256);
            }
        }
        for (const auto& job : jobs) bytes += job.bytes;
        auto& profile = g->import_profile_;
        profile.memory_digest_bytes = bytes;
        if (!pending.empty() ||
            (Sha256::accelerated() && host_partition_width(jobs.size(), bytes) > 1)) {
            std::sort(jobs.begin(), jobs.end(), [](const DigestJob& a, const DigestJob& b) {
                return a.bytes > b.bytes;
            });
            // Hash exactly the logical FP64 bytes even for a byte base.
            // No Python buffer or callback enters a worker.
            py::gil_scoped_release release;
            profile.memory_digest_workers = busy + host_partition_tasks(
                jobs.size(), bytes, [&](std::size_t index) {
                    const auto& job = jobs[index];
                    if (job.packed) {
                        *job.destination = job.packed->sha256<Sha256>();
                        return;
                    }
                    Sha256 hash;
                    if (job.bytes) hash.update(job.data, job.bytes);
                    *job.destination = hash.final_hex();
                }, busy);
            for (std::size_t d = 0; d < pending.size(); ++d) {
                if (pending[d].digest.valid())
                    g->partitions_[d].weights_sha256 = pending[d].digest.get();
            }
        } else {
            profile.memory_digest_workers = 1;
            for (const auto& job : jobs) {
                if (job.packed) {
                    py::gil_scoped_release release;
                    *job.destination = job.packed->sha256<Sha256>();
                    continue;
                }
                *job.destination = job.bytes ? hashlib_weight_sha256(g, job.data, job.bytes)
                                             : Sha256().final_hex();
            }
        }
        profile.memory_digest_seconds = seconds_since(start);
    }

    static void seal(const Graph& g) {
        // Only metadata is passed to Python's canonical manifest signer. The
        // arrays used in the digests are private and already immutable.
        auto document = py::module_::import("easygraph.gpu._memory")
            .attr("_make_document")(g).cast<py::dict>();
        const py::dict graph = document["graph"].cast<py::dict>();
        const py::dict view = document["view"].cast<py::dict>();
        g->topology_signature_ = graph["topology_sha256"].cast<std::string>();
        g->weight_signature_ = g->weighted_ ? graph["weight_sha256"].cast<std::string>() : "";
        g->view_signature_ = view["signature"].cast<std::string>();
    }

    static void validate_id(const std::string& id) {
        if (id.empty() || id.find(char(0)) != std::string::npos)
            throw std::invalid_argument("Graph ID must be nonempty and contain no NUL");
    }

    static int max_weight(const MultiPartitionGraph& g) {
        return g.snapshot_origin_ == "native_memory" ? -1 : g.certified_max_u8_;
    }

    static Graph topology(const Graph& source, const std::string& id) {
        if (!source || source->snapshot_origin_ != "memory_csr")
            throw std::invalid_argument("Expected a prepared CSR snapshot");
        validate_id(id);
        const auto start = BindingClock::now();
        Graph g(new MultiPartitionGraph(*source));
        g->import_profile_ = GraphImportProfile();
        g->import_profile_.policy = "memory_csr";
        g->graph_id_ = id;
        g->weighted_ = false;
        g->weight_key_.clear();
        g->certified_max_u8_ = -1;
        for (auto& part : g->partitions_) {
            part.weight_type = PartitionWeightType::kNone;
            part.weights_float64 = WeightColumn();
            part.weights_sha256.clear();
            part.native_weight_patch.reset();
        }
        seal(g);
        g->import_profile_.native_total_seconds = seconds_since(start);
        return g;
    }

    static std::pair<I, I> locate(
            const MultiPartitionGraph& g, const std::pair<I, I>& edge) {
        if (edge.first < 0 || edge.second < 0 ||
            U(edge.first) >= g.vertex_count_ || U(edge.second) >= g.vertex_count_)
            throw py::index_error("Vertex outside the prepared graph");
        auto it = std::lower_bound(g.partitions_.begin(), g.partitions_.end(), U(edge.first),
            [](const PartitionCSR& p, U u) { return p.vertex_end <= u; });
        const auto u = U(edge.first) - it->vertex_begin;
        const I stop = it->offsets[u + 1];
        I lo = it->offsets[u], hi = stop;
        while (lo < hi) {
            const I mid = lo + (hi - lo) / 2;
            if (it->local_to_global[it->indices[mid]] < U(edge.second)) lo = mid + 1;
            else hi = mid;
        }
        if (lo == stop || it->local_to_global[it->indices[lo]] != U(edge.second))
            throw py::key_error("Weight commits require an existing edge");
        return {it->partition_id, lo};
    }

    static std::vector<std::pair<I, I>> positions(
            const MultiPartitionGraph& g, const std::vector<std::pair<I, I>>& edges) {
        if (g.snapshot_origin_ != "memory_csr")
            throw std::invalid_argument("Position lookup needs canonical rows");
        std::vector<std::pair<I, I>> result;
        result.reserve(edges.size());
        for (const auto& edge : edges) result.push_back(locate(g, edge));
        return result;
    }

    // Bulk translation is limited to exact builtin containers and numbers.
    // If a conversion could call user code, defer to the Python path before
    // invoking it. Iterators and custom labels are therefore consumed once.
    static py::object numeric_updates(const MultiPartitionGraph& g, py::handle items) {
        if (!g.weighted_ || g.snapshot_origin_ != "memory_csr")
            throw std::invalid_argument("Expected a prepared weighted input");
        if (!PyList_CheckExact(items.ptr()) && !PyTuple_CheckExact(items.ptr()))
            return py::none();
        const auto count = static_cast<std::size_t>(PySequence_Fast_GET_SIZE(items.ptr()));
        const auto limit = count * (g.directed_ ? 1U : 2U);
        std::vector<std::pair<I, I>> edges;
        std::vector<double> weights;
        std::vector<U> keys;
        edges.reserve(limit);
        weights.reserve(limit);
        keys.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            PyObject* row = PySequence_Fast_GET_ITEM(items.ptr(), i);
            if ((!PyTuple_CheckExact(row) && !PyList_CheckExact(row)) ||
                PySequence_Fast_GET_SIZE(row) != 3) return py::none();
            PyObject* from = PySequence_Fast_GET_ITEM(row, 0);
            PyObject* to = PySequence_Fast_GET_ITEM(row, 1);
            PyObject* cost = PySequence_Fast_GET_ITEM(row, 2);
            if (!PyLong_CheckExact(from) || !PyLong_CheckExact(to) ||
                (!PyFloat_CheckExact(cost) && !PyLong_CheckExact(cost))) return py::none();
            int overflow = 0;
            const auto u = PyLong_AsLongLongAndOverflow(from, &overflow);
            if (overflow || u < 0 || U(u) >= g.vertex_count_) return py::none();
            const auto v = PyLong_AsLongLongAndOverflow(to, &overflow);
            if (overflow || v < 0 || U(v) >= g.vertex_count_) return py::none();
            const double value = PyFloat_CheckExact(cost) ? PyFloat_AS_DOUBLE(cost)
                                                          : PyLong_AsDouble(cost);
            if (PyErr_Occurred()) {
                if (!PyErr_ExceptionMatches(PyExc_OverflowError)) throw py::error_already_set();
                PyErr_Clear();
                return py::none();
            }
            if (value < 0.0 || !std::isfinite(value)) return py::none();
            edges.emplace_back(I(u), I(v));
            weights.push_back(value);
            if (!g.directed_ && u != v) {
                edges.emplace_back(I(v), I(u));
                weights.push_back(value);
            }
            keys.push_back(!g.directed_ && u > v ? (U(v) << 32) | U(u)
                                                  : (U(u) << 32) | U(v));
        }
        std::vector<std::pair<I, I>> indices;
        {
            // Only private vectors and immutable graph data below this line.
            py::gil_scoped_release release;
            std::sort(keys.begin(), keys.end());
            if (std::adjacent_find(keys.begin(), keys.end()) != keys.end())
                throw std::invalid_argument("Repeated edge in a single commit");
            const auto bytes = edges.size() * (2 * sizeof(edges.front()) + sizeof(double))
                              + keys.size() * sizeof(U);
            constexpr std::size_t slice = 32768;
            const auto slices = (edges.size() + slice - 1) / slice;
            if (host_partition_width(slices, bytes) == 1) {
                indices = positions(g, edges);
            } else {
                // Reserve all output slots before starting workers. The
                // partition map is read-only. Disjoint writes preserve the
                // exact input order, including a reverse arc across slices.
                indices.resize(edges.size());
                host_partition_tasks(slices, bytes, [&](std::size_t task) {
                    const auto stop = std::min(edges.size(), (task + 1) * slice);
                    for (std::size_t i = task * slice; i < stop; ++i)
                        indices[i] = locate(g, edges[i]);
                });
            }
        }
        py::list translated(indices.size());
        for (std::size_t i = 0; i < indices.size(); ++i)
            translated[i] = py::make_tuple(indices[i].first, indices[i].second, weights[i]);
        return translated;
    }

    static void require_vector(const py::array& a) {
        if (a.ndim() != 1 || a.itemsize() <= 0 || !(a.flags() & py::array::c_style) ||
            reinterpret_cast<std::uintptr_t>(a.data()) % a.itemsize())
            throw std::invalid_argument("Expected an aligned, contiguous 1-D CSR array");
    }

    // A byte is already finite, nonnegative and integral. Widen a cache-sized
    // run at a time and compute its maximum from the very same reads. No tail
    // padding is published, and the weight digest still uses binary64 bytes.
    static void widen_bytes(std::vector<double>& dst, const std::uint8_t* src,
                            U first, U last, int& maximum) {
        constexpr U block = 1024;
        double scratch[block];
        for (U base = first; base < last; base += block) {
            const U count = std::min(block, last - base);
            std::uint8_t hi = 0;
            for (U j = 0; j < count; ++j) {
                const auto v = src[base + j];
                hi = std::max(hi, v);
                scratch[j] = double(v);
            }
            maximum = std::max(maximum, int(hi));
            dst.insert(dst.end(), scratch, scratch + count);
        }
    }

    // A private prefix table ranks remote vertices without a dense int32
    // position for every host vertex on each concurrent partition. Each
    // word covers 32 vertices. The prefix is the local ID of its first halo.
    struct HaloWord {
        std::uint32_t mask = 0;
        std::uint32_t start = 0;

        static unsigned count(std::uint32_t bits) {
#if defined(__GNUC__) || defined(__clang__)
            return unsigned(__builtin_popcount(bits));
#else
            bits -= (bits >> 1) & 0x55555555u;
            bits = (bits & 0x33333333u) + ((bits >> 2) & 0x33333333u);
            return ((bits + (bits >> 4)) & 0x0f0f0f0fu) * 0x01010101u >> 24;
#endif
        }
        void mark(U v) { mask |= 1u << (v & 31); }
        I rank(U v) const { return I(start + count(mask & ((1u << (v & 31)) - 1u))); }
        void append(std::vector<U>& globals, U base) const {
            for (std::uint32_t bits = mask; bits; bits &= bits - 1) {
                globals.push_back(base + count((bits & (0u - bits)) - 1u));
            }
        }
    };

    static int copy_weights(PartitionCSR& part, const std::uint8_t* u8,
                            const double* fp64, U a, U b) {
        if (u8 && b - a >= (1U << 20) && Sha256::accelerated()) {
            std::vector<std::uint8_t> data(u8 + a, u8 + b);
            const int maximum = *std::max_element(data.begin(), data.end());
            part.weight_type = PartitionWeightType::kFloat64;
            part.weights_float64 = WeightColumn::from_bytes(std::move(data));
            return maximum;
        }
        std::vector<double> values;
        values.reserve(b - a);
        int maximum = 0;
        if (u8) {
            widen_bytes(values, u8, a, b, maximum);
        } else if (a < b) {
            values.assign(fp64 + a, fp64 + b);
            maximum = easygraph::egmgpu::certify_host_weights(
                values.data(), values.size(), "Weights must be finite and nonnegative");
        }
        part.weight_type = PartitionWeightType::kFloat64;
        part.weights_float64 = std::move(values);
        return maximum;
    }

    static Graph prepare(const py::array& row, const py::array& col,
                         const py::object& weights, const std::vector<I>& devices,
                         const std::string& id, bool directed,
                         std::vector<I> cuts) {
        const auto start = BindingClock::now();
        validate_id(id);
        const std::uint16_t one = 1;
        if (*reinterpret_cast<const unsigned char*>(&one) != 1)
            throw std::invalid_argument("Native CSR preparation requires little-endian data");
        require_vector(row);
        require_vector(col);
        const bool wide = row.dtype().is(py::dtype::of<std::int64_t>());
        if ((!wide && !row.dtype().is(py::dtype::of<I>())) ||
            !col.dtype().is(py::dtype::of<I>()))
            throw std::invalid_argument("Expected int32/int64 offsets and int32 indices");
        if (row.size() <= 1 || row.size() - 1 > std::numeric_limits<I>::max())
            throw std::invalid_argument("Vertex count must fit positive int32");
        const U n = row.size() - 1, m = col.size();
        if (devices.empty() || devices.size() > n ||
            std::set<I>(devices.begin(), devices.end()).size() != devices.size() ||
            *std::min_element(devices.begin(), devices.end()) < 0)
            throw std::invalid_argument("Expected distinct nonnegative devices with nonempty ranges");
        const auto* r64 = wide ? static_cast<const std::int64_t*>(row.data()) : nullptr;
        const auto* r32 = wide ? nullptr : static_cast<const I*>(row.data());
        const auto offset = [=](U u) -> U { return wide ? U(r64[u]) : U(r32[u]); };
        if (offset(0) != 0 || offset(n) != m)
            throw std::invalid_argument("CSR endpoints disagree with arc count");
        const I* c = static_cast<const I*>(col.data());
        py::array w;
        bool u8 = false;
        if (!weights.is_none()) {
            if (!py::isinstance<py::array>(weights))
                throw std::invalid_argument("Expected a NumPy weight array");
            w = weights.cast<py::array>();
            require_vector(w);
            u8 = w.dtype().is(py::dtype::of<std::uint8_t>());
            if (U(w.size()) != m || (!u8 && !w.dtype().is(py::dtype::of<double>())))
                throw std::invalid_argument("Expected one uint8 or float64 weight per arc");
        }
        Graph g(new MultiPartitionGraph());
        g->graph_id_ = id;
        g->generation_ = 1;
        g->vertex_count_ = n;
        g->adjacency_count_ = g->edge_count_ = m;
        g->directed_ = directed;
        g->weighted_ = !weights.is_none();
        g->weight_key_ = g->weighted_ ? "weight" : "";
        g->view_orientation_ = directed ? "outgoing" : "undirected";
        g->ownership_encoding_ = "range";
        g->snapshot_origin_ = "memory_csr";
        g->import_profile_.policy = "memory_csr";
        g->certified_max_u8_ = g->weighted_ ? 0 : -1;
        g->partitions_.resize(devices.size());
        const U p = devices.size();
        if (cuts.empty()) {
            cuts.reserve(p + 1);
            for (U d = 0; d <= p; ++d) cuts.push_back(I(n * d / p));
        }
        if (cuts.size() != p + 1 || cuts.front() != 0 || cuts.back() != I(n))
            throw std::invalid_argument("Partition cuts must span all CSR rows");
        for (U d = 0; d < p; ++d) {
            if (cuts[d] >= cuts[d + 1])
                throw std::invalid_argument("Partition cuts must be strictly increasing");
        }
        // Resolve every Python buffer under the GIL. The caller holds the
        // GIL until all readers finish. Workers read raw arrays and write
        // disjoint native fields only. No callbacks or Python objects enter
        // the loop, including on a validation failure.
        const auto* byte_cost = u8 ? static_cast<const std::uint8_t*>(w.data()) : nullptr;
        const auto* wide_cost = g->weighted_ && !u8
            ? static_cast<const double*>(w.data()) : nullptr;
        std::vector<U> spans(p + 1);
        std::vector<int> maxima(p, 0);
        for (U d = 0; d < p; ++d) {
            const U a = offset(cuts[d]), b = offset(cuts[d + 1]);
            if (a > b || b > m || b - a > U(std::numeric_limits<I>::max()))
                throw std::invalid_argument("Each CSR partition must fit int32 offsets");
            spans[d + 1] = b;
            g->partitions_[d].weight_type = PartitionWeightType::kNone;
        }
        auto& profile = g->import_profile_;
        const auto partition_start = BindingClock::now();
        const U tasks = g->weighted_ ? 2 * p : p;
        const U bytes = (n + 1) * sizeof(I) + m * (sizeof(I) + (g->weighted_ ? 8 : 0));
        // Leave a slot for every topology task. A spare weight worker can
        // continue straight into its own immutable column's full digest.
        const auto width = host_partition_width(tasks, bytes);
        const auto spare = g->weighted_ && width > p && Sha256::accelerated() ? width - p : 0;
        // Async futures join before the inputs or graph are destroyed,
        // including on a topology or weight validation error.
        std::vector<WeightJob> pending;
        pending.reserve(spare);
        for (U d = 0; d < spare; ++d) {
            std::promise<int> copied;
            auto maximum = copied.get_future();
            auto run = [&, d](std::promise<int> ready) -> std::string {
                auto& part = g->partitions_[d];
                try {
                    const auto high = copy_weights(
                        part, byte_cost, wide_cost, spans[d], spans[d + 1]);
                    ready.set_value(high);
                } catch (...) {
                    ready.set_exception(std::current_exception());
                    throw;
                }
                return part.weights_float64.sha256<Sha256>();
            };
            try {
                pending.push_back({std::move(maximum),
                    std::async(std::launch::async, run, std::move(copied))});
            } catch (const std::system_error&) {
                break;  // Unstarted copies stay in the ordinary task queue.
            }
        }
        const auto busy = pending.size();
        auto prepare_job = [&](std::size_t job) {
            const U d = job < p ? job : job - p + busy;
            auto& part = g->partitions_[d];
            const U a = spans[d], b = spans[d + 1];
            if (job >= p) {
                maxima[d] = copy_weights(part, byte_cost, wide_cost, a, b);
                return;
            }
            const U first = cuts[d], last = cuts[d + 1];
            part.partition_id = I(d);
            part.device_id = devices[d];
            part.ownership_encoding = "range";
            part.has_vertex_range = true;
            part.vertex_begin = first;
            part.vertex_end = last;
            part.owned_vertex_count = last - first;
            part.adjacency_count = b - a;
            part.cut_edge_count = 0;
            std::vector<I> offsets(last - first + 1);
            std::vector<HaloWord> halo(p > 1 ? (n + 31) / 32 : 0);
            std::vector<I> indices;
            if (p == 1) indices.reserve(m);
            for (U u = first; u < last; ++u) {
                const U left = offset(u), right = offset(u + 1);
                if (left < a || right > b || right < left)
                    throw std::invalid_argument("Offsets must be monotone within the CSR");
                offsets[u - first + 1] = I(right - a);
                I prev = -1;
                const auto checked = [&](U j) -> I {
                    const I v = c[j];
                    if (v <= prev || U(v) >= n)
                        throw std::invalid_argument("Expected sorted distinct, in-range destinations");
                    prev = v;
                    return v;
                };
                if (p == 1) {
                    // Global IDs are local IDs. Store the exact value checked.
                    for (U j = left; j < right; ++j) indices.push_back(checked(j));
                    continue;
                }
                for (U j = left; j < right; ++j) {
                    const I v = checked(j);
                    if (U(v) < first || U(v) >= last) {
                        ++part.cut_edge_count;
                        halo[U(v) >> 5].mark(U(v));
                    }
                }
            }
            U total = last - first;
            for (auto& word : halo) {
                word.start = std::uint32_t(total);
                total += HaloWord::count(word.mask);
            }
            std::vector<U> globals;
            globals.reserve(total);
            for (U u = first; u < last; ++u) globals.push_back(u);
            for (U i = 0; i < halo.size(); ++i) halo[i].append(globals, i << 5);
            part.halo_vertex_count = globals.size() - part.owned_vertex_count;
            std::vector<I> owners(globals.size(), I(d));
            // Halo globals are strictly increasing. Sweep the actual cuts
            // rather than inferring ownership from equal-length ranges.
            U owner = 0;
            for (U j = part.owned_vertex_count; j < globals.size(); ++j) {
                while (globals[j] >= U(cuts[owner + 1])) ++owner;
                owners[j] = I(owner);
            }
            if (p > 1) {
                indices.reserve(b - a);
                for (U j = a; j < b; ++j) {
                    const U v = c[j];
                    indices.push_back(first <= v && v < last ? I(v - first) : halo[v >> 5].rank(v));
                }
            }
            part.indices = std::move(indices);
            part.offsets = std::move(offsets);
            part.local_to_global = std::move(globals);
            part.owners = std::move(owners);
        };
        profile.partition_workers = busy + host_partition_tasks(
            tasks - busy, bytes, prepare_job, busy);
        for (std::size_t d = 0; d < busy; ++d) maxima[d] = pending[d].maximum.get();
        // Only the remaining digest work and joins count toward the next
        // disjoint wall interval. All borrowed buffers are idle now.
        profile.partitions_wall_seconds = seconds_since(partition_start);
        if (g->weighted_) {
            g->certified_max_u8_ = *std::min_element(maxima.begin(), maxima.end()) < 0
                ? -1 : *std::max_element(maxima.begin(), maxima.end());
        }
        hash_arrays(g, pending);
        seal(g);
        g->import_profile_.native_total_seconds = seconds_since(start);
        return g;
    }
};

}}  // namespace easygraph::egmgpu
