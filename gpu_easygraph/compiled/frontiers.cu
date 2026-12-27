// Precompile common single-source grids. Keep the source, queue
// size and argument layout identical to the runtime-compiled variants.
#include <cooperative_groups.h>
#define BATCH 0
#define PACKED 0
#define WIDE 0
#define INTEGER_DISTANCE 1
#define WEIGHTED 0
using SourceArg = int;
using Cost = float;

#define VISITED_BITMAP 0
#define GROUP_SIZE 8
#define EDGE_BITS 8
#define DIRECTION 0
#define frontier eg_bfs_0_8_8_0
namespace bfs_0_8_8_0 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 4
#define EDGE_BITS 6
#define DIRECTION 0
#define frontier eg_bfs_1_4_6_0
namespace bfs_1_4_6_0 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 4
#define EDGE_BITS 6
#define DIRECTION 1
#define frontier eg_bfs_1_4_6_1
namespace bfs_1_4_6_1 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 2
#define EDGE_BITS 6
#define DIRECTION 0
#define frontier eg_bfs_1_2_6_0
namespace bfs_1_2_6_0 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 2
#define EDGE_BITS 6
#define DIRECTION 1
#define frontier eg_bfs_1_2_6_1
namespace bfs_1_2_6_1 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 8
#define EDGE_BITS 7
#define DIRECTION 1
#define frontier eg_bfs_1_8_7_1
namespace bfs_1_8_7_1 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 4
#define EDGE_BITS 5
#define DIRECTION 0
#define frontier eg_bfs_1_4_5_0
namespace bfs_1_4_5_0 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION

#define VISITED_BITMAP 1
#define GROUP_SIZE 8
#define EDGE_BITS 8
#define DIRECTION 1
#define frontier eg_bfs_1_8_8_1
namespace bfs_1_8_8_1 {
#include "_frontier.cuh"
}
#undef frontier
#undef VISITED_BITMAP
#undef GROUP_SIZE
#undef EDGE_BITS
#undef DIRECTION
#undef WIDE
#undef INTEGER_DISTANCE
#undef WEIGHTED

#define BINS 17

#define SPARSE_FACTOR 2LL
#define EDGE_BITS 6
#define BITMAP 0
#define bounded eg_sssp_6_0
namespace dial_6_0 {
#include "_bounded_paths.cuh"
}
#undef bounded
#undef BITMAP
#undef EDGE_BITS
#undef SPARSE_FACTOR

#define SPARSE_FACTOR 3LL
#define EDGE_BITS 7
#define BITMAP 0
#define bounded eg_sssp_7_0
namespace dial_7_0 {
#include "_bounded_paths.cuh"
}
#undef bounded
#undef BITMAP
#undef EDGE_BITS
#undef SPARSE_FACTOR

#define SPARSE_FACTOR 2LL
#define EDGE_BITS 8
#define BITMAP 0
#define bounded eg_sssp_8_0
namespace dial_8_0 {
#include "_bounded_paths.cuh"
}
#undef bounded
#undef BITMAP
#undef EDGE_BITS
#undef SPARSE_FACTOR

#define SPARSE_FACTOR 2LL
#define EDGE_BITS 8
#define BITMAP 1
#define bounded eg_sssp_8_1
namespace dial_8_1 {
#include "_bounded_paths.cuh"
}
#undef bounded
#undef BITMAP
#undef EDGE_BITS
#undef SPARSE_FACTOR
#undef BINS

#define SHORT_ROWS 0
#define buckets eg_windows_0
namespace windows_0 {
#include "_buckets.cuh"
}
#undef buckets
#undef SHORT_ROWS

#define SHORT_ROWS 1
#define buckets eg_windows_1
namespace windows_1 {
#include "_buckets.cuh"
}
#undef buckets
#undef SHORT_ROWS
#undef PACKED
#undef BATCH

// A device check should execute a kernel and read its result even on a
// machine with an empty compiler cache.
extern "C" __global__ void eg_probe(int* answer) {
    *answer = 0x45177;
}

namespace shared_ops {
#include "_union.cuh"
#include "_components_small.cuh"
#include "_components.cuh"
#include "_row_pieces.cuh"
#include "_transpose.cuh"
#include "_rank_rows.cuh"
#include "_rank_prepare.cuh"
#include "_buckets_pack.cuh"
}

// Each projection uses a fixed history width and a matching output type.

namespace history_6_0 {
#define DEPTH 6
#define observe eg_observe_6_0
#define observe_peak eg_observe_peak_6_0
#define combine eg_combine_6_0
using Target = double;
#include "_rank_projection.cuh"
#undef observe
#undef observe_peak
#undef combine
#undef DEPTH
}  // namespace history_6_0

namespace history_6_1 {
#define DEPTH 6
#define observe eg_observe_6_1
#define observe_peak eg_observe_peak_6_1
#define combine eg_combine_6_1
using Target = float;
#include "_rank_projection.cuh"
#undef observe
#undef observe_peak
#undef combine
#undef DEPTH
}  // namespace history_6_1

namespace history_10_0 {
#define DEPTH 10
#define observe eg_observe_10_0
#define observe_peak eg_observe_peak_10_0
#define combine eg_combine_10_0
using Target = double;
#include "_rank_projection.cuh"
#undef observe
#undef observe_peak
#undef combine
#undef DEPTH
}  // namespace history_10_0

namespace history_10_1 {
#define DEPTH 10
#define observe eg_observe_10_1
#define observe_peak eg_observe_peak_10_1
#define combine eg_combine_10_1
using Target = float;
#include "_rank_projection.cuh"
#undef observe
#undef observe_peak
#undef combine
#undef DEPTH
}  // namespace history_10_1

#define WIDE 0
#define INTEGER_DISTANCE 1
#define WEIGHTED 1
#define BATCH 0
#define PACKED 0
#define VISITED_BITMAP 0
#define GROUP_SIZE 8
#define EDGE_BITS 8
#define DIRECTION 0
#define frontier eg_byte_frontier
namespace small_weighted {
using Cost = unsigned char;
#include "_frontier.cuh"
}
#undef frontier
#undef DIRECTION
#undef EDGE_BITS
#undef GROUP_SIZE
#undef VISITED_BITMAP
#undef PACKED
#undef BATCH
#undef WEIGHTED
#undef INTEGER_DISTANCE
#undef WIDE

// Unweighted single-device and staged PageRank layouts.
#define EGGPU_RANK 111010000
#include "rank_case.cuh"
#define EGGPU_RANK 111011000
#include "rank_case.cuh"
#define EGGPU_RANK 111100000
#include "rank_case.cuh"
#define EGGPU_RANK 100100000
#include "rank_case.cuh"
#define EGGPU_RANK 111000000
#include "rank_case.cuh"
#define EGGPU_RANK 100000000
#include "rank_case.cuh"
#define EGGPU_RANK 000000000
#include "rank_case.cuh"
#define EGGPU_RANK 010000000
#include "rank_case.cuh"
#define EGGPU_RANK 000000001
#include "rank_case.cuh"
#define EGGPU_RANK 010000001
#include "rank_case.cuh"
#define EGGPU_RANK 000100000
#include "rank_case.cuh"
#define EGGPU_RANK 010100000
#include "rank_case.cuh"
#define EGGPU_RANK 011000000
#include "rank_case.cuh"
#define EGGPU_RANK 011000001
#include "rank_case.cuh"
#define EGGPU_RANK 011100000
#include "rank_case.cuh"
#define EGGPU_RANK 010010000
#include "rank_case.cuh"
#define EGGPU_RANK 010010001
#include "rank_case.cuh"
#define EGGPU_RANK 010010100
#include "rank_case.cuh"
#define EGGPU_RANK 011001000
#include "rank_case.cuh"
#define EGGPU_RANK 010000010
#include "rank_case.cuh"
#define EGGPU_RANK 011000010
#include "rank_case.cuh"
#define EGGPU_RANK 011001010
#include "rank_case.cuh"

namespace rank_delta {
#define encode eg_link_encode
#define decode eg_link_decode
#include "_rank_delta.cuh"
#undef encode
#undef decode
}

namespace rank_exchange {
#define crosses eg_link_crosses
#define mark eg_link_mark
#define count_bits eg_link_count_bits
#define enumerate_bits eg_link_enumerate_bits
#define pack eg_link_pack
#define unpack eg_link_unpack
#define read_remote eg_link_read_remote
#include "_rank_exchange.cuh"
#undef crosses
#undef mark
#undef count_bits
#undef enumerate_bits
#undef pack
#undef unpack
#undef read_remote
}
