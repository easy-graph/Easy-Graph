// Include once per layout. EGGPU_RANK is a token of nine binary digits,
// in the same order as the Python _kernel() key. Keep leading zeros in
// symbol names. Each specialization needs private types and device helpers.
#define EGGPU_PASTE_(a, b) a##b
#define EGGPU_PASTE(a, b) EGGPU_PASTE_(a, b)
#define EGGPU_FLAG(shift) ((EGGPU_PASTE(0b, EGGPU_RANK) >> (shift)) & 1)
#define RESIDENT EGGPU_FLAG(8)
#define NORMALIZED_INPUT EGGPU_FLAG(7)
#define SEPARATE EGGPU_FLAG(6)
#define CHEBYSHEV EGGPU_FLAG(5)
#define PROJECTED EGGPU_FLAG(4)
#define COMPACT_GATHER EGGPU_FLAG(3)
#define SHIFTED EGGPU_FLAG(2)
#define GROUPED EGGPU_FLAG(1)
#define REPLAY EGGPU_FLAG(0)
#define UNWEIGHTED 1
#define BYTE_WEIGHTS 0
// In the resident, ungrouped projection the row owner can perform
// damping immediately. This removes one pass over every vertex and
// one grid barrier. The external layout and history stay unchanged.
#if RESIDENT && NORMALIZED_INPUT && SEPARATE && PROJECTED && !SHIFTED && !GROUPED
#define EGGPU_FUSED_PROJECTION 1
#undef SEPARATE
#define SEPARATE 0
#endif
#define rank_tiles EGGPU_PASTE(eg_tiles_, EGGPU_RANK)
#define rank_total EGGPU_PASTE(eg_total_, EGGPU_RANK)
#define rank_finish EGGPU_PASTE(eg_finish_, EGGPU_RANK)
#define rank_sweep EGGPU_PASTE(eg_sweep_, EGGPU_RANK)

namespace EGGPU_PASTE(walk_, EGGPU_RANK) {
#include "_resident_rank.cuh"
}

#undef rank_tiles
#undef rank_total
#undef rank_finish
#undef rank_sweep
#undef ROW_INPUT
#undef COST_ARGUMENT
#undef PASS_COSTS
#undef RESIDENT
#undef NORMALIZED_INPUT
#undef SEPARATE
#undef CHEBYSHEV
#undef PROJECTED
#undef COMPACT_GATHER
#undef SHIFTED
#undef GROUPED
#undef REPLAY
#undef UNWEIGHTED
#undef BYTE_WEIGHTS
#undef EGGPU_FUSED_PROJECTION
#undef EGGPU_FLAG
#undef EGGPU_PASTE
#undef EGGPU_PASTE_
#undef EGGPU_RANK
