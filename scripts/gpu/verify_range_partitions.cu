// Compare the exact source-rank conversion and destination assembly with
// the CPU reference. This white-box check runs ranks in sequence on the
// selected physical device. It is *not* a multi-GPU scaling measurement.
// Build as a standalone verification program, never as part of the library.
#include "pagerank_range_transpose.cu"

#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace gpu_easygraph::runtime;
using Parts = std::vector<PageRankOutgoingPartition>;
using Pull = std::vector<PageRankHostPartition>;

void require(bool cond, const std::string& label) {
    if (!cond) throw std::runtime_error(label);
}

void equal_result(const Pull& got, const Pull& expected) {
    require(got.size() == expected.size(), "partition count");
    for (std::size_t i = 0; i < got.size(); ++i) {
        const auto& a = got[i]; const auto& b = expected[i];
        require(a.partition_id == b.partition_id && a.device_id == b.device_id, "labels");
        require(a.owned_vertex_count == b.owned_vertex_count, "vertices");
        require(a.incoming_offsets == b.incoming_offsets, "offsets");
        require(a.incoming_sources == b.incoming_sources, "local sources");
        require(a.incoming_weights == b.incoming_weights, "weights");
        require(a.local_to_global == b.local_to_global, "global IDs");
        require(a.owners == b.owners, "owners");
        require(a.owned_out_weight == b.owned_out_weight, "denominators");
    }
}

Parts make_graph(std::mt19937& rng, int ranks, int variant) {
    std::vector<int> cuts(1,0);
    for (int i = 0; i < ranks; ++i) {
        const int length = variant % 7 == 1 && i % 2 == 0 ? 1 :
            1 + rng() % (variant < 10 ? 27 : 1409);
        cuts.push_back(cuts.back() + length);
    }
    const int n = cuts.back();
    Parts result(ranks);
    for (int rank = 0; rank < ranks; ++rank) {
        const int first = cuts[rank], end = cuts[rank+1];
        auto& p = result[rank];
        p.partition_id = p.device_id = rank;
        p.owned_vertex_count = end-first;
        std::vector<int> local(n,-1);
        auto register_id = [&](int v) {
            if (local[v] < 0) {
                local[v] = int(p.local_to_global.size());
                p.local_to_global.push_back(v);
                const auto pos = std::upper_bound(cuts.begin(),cuts.end(),v);
                p.owners.push_back(int(pos - cuts.begin())-1);
            }
            return local[v];
        };
        for (int v = first; v < end; ++v) register_id(v);
        p.outgoing_offsets.push_back(0);
        for (int u = first; u < end; ++u) {
            const int degree = u == first ? 2 * ranks + 1 : rng() % 21;
            std::vector<int> row;
            for (int i = 0; i < degree; ++i) {
                int v = int(rng()%n);
                if (variant%9 == 0) v = first + int(rng()%(end-first));
                if (variant%9 == 2) v = 0;
                if (variant%9 == 4) v = cuts[(i+rank)%ranks];
                if (variant%9 == 6) v = cuts[(rank+1)%ranks];
                row.push_back(register_id(v));
            }
            if (variant%2) std::sort(row.begin(),row.end());
            if (variant%3 == 0) std::reverse(row.begin(),row.end());
            p.outgoing_destinations.insert(p.outgoing_destinations.end(),row.begin(),row.end());
            p.outgoing_offsets.push_back(int(p.outgoing_destinations.size()));
        }
    }
    return result;
}

int main(int argc, char** argv) try {
    const int device = argc < 2 ? 0 : std::stoi(argv[1]);
    int count = 0;
    require(cudaGetDeviceCount(&count)==cudaSuccess && device>=0 && device<count,"device");
    std::mt19937 rng(442371);
    for (int ranks = 1; ranks <= 8; ++ranks) {
        for (int rep = 0; rep < 56; ++rep) {
            auto parts = make_graph(rng, ranks, rep % 28);
            if (rep >= 28) {
                for (auto& p : parts) {
                    for (std::size_t j = 0; j < p.outgoing_destinations.size(); ++j)
                        p.outgoing_weights.push_back(j % 13 == 0 ? 0.0 :
                            j % 7 == 0 ? 1.e19 : (rng() % 1237) * 0.001);
                }
            }
            const auto views = page_rank_outgoing_views(parts);
            int n = 0, edges = 0;
            for (const auto& p : parts) {
                n += int(p.owned_vertex_count);
                edges += int(p.outgoing_destinations.size());
            }
            std::vector<int> cuts;
            require(consecutive(views,n,cuts),"contiguous ownership");
            // Vary row cuts independently of destinations, including
            // empty rows. Preserve source order when appending the slabs.
            std::vector<RangePiece> pieces;
            for (int s = 0; s < ranks; ++s) {
                int owned = int(parts[s].owned_vertex_count);
                const int splits = 1 + (rep + s)%4;
                for (int i=0; i<splits; ++i) {
                    int begin = owned*i/splits, end = owned*(i+1)/splits;
                    if (views[s].outgoing_offsets[begin] == views[s].outgoing_offsets[end])
                        continue;
                    pieces.emplace_back();
                    convert_range(views[s], cuts, device, UINT64_MAX, pieces.back(), begin, end);
                    require(!pieces.back().declined, "unexpected refusal");
                }
            }
            for (bool materialize : {false,true}) {
                Pull got(ranks);
                for (int d = 0; d < ranks; ++d)
                    assemble_range(views,pieces,cuts,d,materialize,got[d]);
                const auto expected = build_destination_owned_page_rank_packed_borrowed(
                    views,n,materialize);
                equal_result(got,expected);
                if (ranks == 1) {
                    PageRankCuSparseTransposeMetrics info;
                    auto whole = build_whole_contiguous_page_rank_cusparse_borrowed(
                        views, n, materialize, device, &info);
                    equal_result(whole, expected);
                    const auto bytes = 4ULL*(n + 1 + edges) + (rep >= 28 ? 8ULL*edges : 0);
                    require(info.d2h_bytes == bytes && info.h2d_bytes == bytes &&
                            info.temporary_explicit_device_peak_bytes == bytes*2 + info.workspace_bytes,
                            "temporary storage accounting");
                }
            }
            std::cout<<"{\"logical_ranks\":"<<ranks<<",\"device\":"<<device
                     <<",\"rep\":"<<rep<<",\"n\":"<<n<<",\"m\":"<<edges
                     <<",\"source_windows\":" << pieces.size() <<",\"weight_modes\":2,\"verified_fields\":9}"<<std::endl;
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
