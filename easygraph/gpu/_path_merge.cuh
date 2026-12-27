#if BYTES || defined(EASYGRAPH_NATIVE_CSR)
// The unsigned pairs follow the word-aligned narrow column. A marker
// means either unreachable or a longer distance in the side table.
template<class T>
__device__ __forceinline__ unsigned words(unsigned n) {
    constexpr unsigned lanes = sizeof(unsigned) / sizeof(T);
    return (n + lanes - 1) / lanes;
}

#ifdef EASYGRAPH_NATIVE_CSR
template<class Word>
#else
extern "C"
#endif
__global__ void encode(const Value* result, Word* payload, unsigned n,
                       unsigned* count, unsigned limit) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Value v = result[i];
    constexpr Word marker = Word(-1);
#if INTEGER
    bool missing = v == ~0u;
    unsigned x = v;
#else
    bool missing = isinf(v) && v > 0;
    bool fits = v >= 0 && v < Value(4294967296.0);
    unsigned x = fits ? unsigned(v) : ~0u;
    // Preserve unexpected negative, fractional, or wider values via
    // a full transfer. n < 2^31, so the count cannot carry into bit 31.
    if (!missing && (!fits || Value(x) != v)) atomicOr(count, 1u << 31);
#endif
    payload[i] = x < marker ? Word(x) : marker;
    if (!missing && x >= marker) {
        unsigned slot = atomicAdd(count, 1u);
        if (slot < limit) {
            unsigned* tail = (unsigned*)payload + words<Word>(n) + 2 * slot;
            tail[0] = i;
            tail[1] = x;
        }
    }
}
#endif
#ifdef EASYGRAPH_NATIVE_CSR
template<class Word>
#else
extern "C"
#endif
__global__ void merge(Value* result, const Word* other, unsigned n,
                      unsigned extra) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
#if BYTES || defined(EASYGRAPH_NATIVE_CSR)
    if (i >= n) {
        unsigned slot = i - n;
        if (slot >= extra) return;
        const unsigned* tail = (const unsigned*)other + words<Word>(n) + 2 * slot;
        unsigned j = tail[0];
        Value v = Value(tail[1]);
        // Exactly one entry per long distance. Its ordinary lane sees
        // the marker and never accesses result[j].
        if (v < result[j]) result[j] = v;
        return;
    }
    Word v = other[i];
    if (v == Word(-1)) return;
#else
    if (i >= n) return;
    Word v = other[i];
#endif
    if (v < result[i]) result[i] = v;
}
