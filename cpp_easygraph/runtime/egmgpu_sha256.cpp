#include "egmgpu_sha256.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER) && !defined(EGGPU_SHA256_PORTABLE)
#include <cpuid.h>
#include <immintrin.h>
#define EGGPU_SHA_X86 1
#elif defined(__aarch64__) && defined(__ARM_FEATURE_SHA2) && !defined(__AARCH64EB__) && !defined(EGGPU_SHA256_PORTABLE)
#include <arm_neon.h>
#define EGGPU_SHA_ARM 1
#endif

namespace easygraph {
namespace egmgpu {
namespace {

const std::uint32_t kRoundConstants[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U,
    0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
    0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
    0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U,
    0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U,
    0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

#if defined(EGGPU_SHA_X86)
// Keep the extension portable. Only this function needs x86 SHA and SSSE3,
// and only full, contiguous blocks enter it. Padding and partial updates use
// the same scalar path on every processor.
bool has_sha_instructions() {
    unsigned int a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & (1U << 9)) &&
        __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1U << 29));
}

__attribute__((target("sha,ssse3")))
void process_sha_blocks(std::uint32_t* state, const unsigned char* input,
                        std::size_t blocks) {
    __m128i abef = _mm_set_epi32(state[0], state[1], state[4], state[5]);
    __m128i cdgh = _mm_set_epi32(state[2], state[3], state[6], state[7]);
    const __m128i reorder = _mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (std::size_t block = 0; block < blocks; ++block, input += 64) {
        const __m128i first = abef, second = cdgh;
        __m128i words[4];
        // At -O2 GCC can keep the four SHA message vectors in registers
        // if the slot and round offsets are compile-time constants.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 16
#endif
        for (int i = 0; i < 16; ++i) {
            const int slot = i & 3;
            if (i < 4) {
                const auto* chunk = reinterpret_cast<const __m128i*>(input + 16 * i);
                words[slot] = _mm_shuffle_epi8(_mm_loadu_si128(chunk), reorder);
            } else {
                const __m128i prior = words[(i - 1) & 3];
                const __m128i step = _mm_sha256msg1_epu32(words[slot], words[(i - 3) & 3]);
                const __m128i extra = _mm_alignr_epi8(prior, words[(i - 2) & 3], 4);
                words[slot] = _mm_sha256msg2_epu32(_mm_add_epi32(step, extra), prior);
            }
            const auto* round = reinterpret_cast<const __m128i*>(kRoundConstants + 4 * i);
            const __m128i mix = _mm_add_epi32(words[slot], _mm_loadu_si128(round));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, mix);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_srli_si128(mix, 8));
        }
        abef = _mm_add_epi32(abef, first);
        cdgh = _mm_add_epi32(cdgh, second);
    }
    std::uint32_t x[4], y[4];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(x), abef);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(y), cdgh);
    state[0] = x[3]; state[1] = x[2]; state[2] = y[3]; state[3] = y[2];
    state[4] = x[1]; state[5] = x[0]; state[6] = y[1]; state[7] = y[0];
}
#elif defined(EGGPU_SHA_ARM)
// AArch64 targets that explicitly include SHA2 (e.g. Apple Silicon).
// Four rounds per vector, with the same big-endian message words and
// standard SHA-256 padding as the portable implementation.
void process_sha_blocks(std::uint32_t* state, const unsigned char* input,
                        std::size_t blocks) {
    uint32x4_t abcd = vld1q_u32(state);
    uint32x4_t efgh = vld1q_u32(state + 4);
    for (std::size_t block = 0; block < blocks; ++block, input += 64) {
        const auto first = abcd, second = efgh;
        uint32x4_t words[4];
        for (int i = 0; i < 16; ++i) {
            const int k = i & 3;
            if (i < 4) {
                words[k] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(input + i * 16)));
            } else {
                const auto low = vsha256su0q_u32(words[k], words[(k+1)&3]);
                words[k] = vsha256su1q_u32(low, words[(k+2)&3], words[(k+3)&3]);
            }
            const auto mix = vaddq_u32(words[k], vld1q_u32(kRoundConstants + i*4));
            const auto old = abcd;
            abcd = vsha256hq_u32(abcd, efgh, mix);
            efgh = vsha256h2q_u32(efgh, old, mix);
        }
        abcd = vaddq_u32(abcd, first);
        efgh = vaddq_u32(efgh, second);
    }
    vst1q_u32(state, abcd);
    vst1q_u32(state + 4, efgh);
}
#endif

std::uint32_t rotate_right(std::uint32_t value, unsigned shift) {
    return (value >> shift) | (value << (32U - shift));
}

}  // namespace

bool Sha256::accelerated() {
#if defined(EGGPU_SHA_X86)
    static const bool available = has_sha_instructions();
    return available;
#elif defined(EGGPU_SHA_ARM)
    return true;
#else
    return false;
#endif
}

Sha256::Sha256()
    : byte_count_(0), buffer_size_(0), finalized_(false) {
    state_[0] = 0x6a09e667U;
    state_[1] = 0xbb67ae85U;
    state_[2] = 0x3c6ef372U;
    state_[3] = 0xa54ff53aU;
    state_[4] = 0x510e527fU;
    state_[5] = 0x9b05688cU;
    state_[6] = 0x1f83d9abU;
    state_[7] = 0x5be0cd19U;
    std::memset(buffer_, 0, sizeof(buffer_));
}

void Sha256::update(const unsigned char* data, std::size_t size) {
    if (finalized_) {
        throw std::logic_error("SHA-256 cannot be updated after finalization");
    }
    if (size != 0 && data == NULL) {
        throw std::invalid_argument("SHA-256 input pointer is null");
    }
    if (static_cast<std::uint64_t>(size) >
        (std::numeric_limits<std::uint64_t>::max)() - byte_count_) {
        throw std::overflow_error("SHA-256 byte count overflow");
    }
    byte_count_ += static_cast<std::uint64_t>(size);
    while (size != 0) {
#if defined(EGGPU_SHA_X86) || defined(EGGPU_SHA_ARM)
        if (accelerated() && buffer_size_ == 0 && size >= sizeof(buffer_)) {
            const std::size_t blocks = size / sizeof(buffer_);
            process_sha_blocks(state_, data, blocks);
            data += blocks * sizeof(buffer_);
            size -= blocks * sizeof(buffer_);
            continue;
        }
#endif
        const std::size_t copied =
            (std::min)(size, sizeof(buffer_) - buffer_size_);
        std::memcpy(buffer_ + buffer_size_, data, copied);
        buffer_size_ += copied;
        data += copied;
        size -= copied;
        if (buffer_size_ == sizeof(buffer_)) {
            transform(buffer_);
            buffer_size_ = 0;
        }
    }
}

void Sha256::transform(const unsigned char block[64]) {
#if defined(EGGPU_SHA_X86) || defined(EGGPU_SHA_ARM)
    if (accelerated()) {
        process_sha_blocks(state_, block, 1);
        return;
    }
#endif
    std::uint32_t words[64];
    for (std::size_t index = 0; index < 16; ++index) {
        words[index] =
            (static_cast<std::uint32_t>(block[index * 4]) << 24) |
            (static_cast<std::uint32_t>(block[index * 4 + 1]) << 16) |
            (static_cast<std::uint32_t>(block[index * 4 + 2]) << 8) |
            static_cast<std::uint32_t>(block[index * 4 + 3]);
    }
    for (std::size_t index = 16; index < 64; ++index) {
        const std::uint32_t s0 = rotate_right(words[index - 15], 7) ^
                                 rotate_right(words[index - 15], 18) ^
                                 (words[index - 15] >> 3);
        const std::uint32_t s1 = rotate_right(words[index - 2], 17) ^
                                 rotate_right(words[index - 2], 19) ^
                                 (words[index - 2] >> 10);
        words[index] = words[index - 16] + s0 + words[index - 7] + s1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t index = 0; index < 64; ++index) {
        const std::uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^
                                   rotate_right(e, 25);
        const std::uint32_t choice = (e & f) ^ ((~e) & g);
        const std::uint32_t temporary1 =
            h + sum1 + choice + kRoundConstants[index] + words[index];
        const std::uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^
                                   rotate_right(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temporary2 = sum0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temporary1;
        d = c;
        c = b;
        b = a;
        a = temporary1 + temporary2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

std::array<unsigned char, 32> Sha256::final_bytes() {
    if (finalized_) {
        throw std::logic_error("SHA-256 was already finalized");
    }
    const std::uint64_t bit_count = byte_count_ * 8U;
    buffer_[buffer_size_++] = 0x80U;
    if (buffer_size_ > 56) {
        std::memset(buffer_ + buffer_size_, 0, sizeof(buffer_) - buffer_size_);
        transform(buffer_);
        buffer_size_ = 0;
    }
    std::memset(buffer_ + buffer_size_, 0, 56 - buffer_size_);
    for (std::size_t index = 0; index < 8; ++index) {
        buffer_[63 - index] =
            static_cast<unsigned char>((bit_count >> (index * 8)) & 0xffU);
    }
    transform(buffer_);
    finalized_ = true;

    std::array<unsigned char, 32> result;
    for (std::size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<unsigned char>(state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return result;
}

std::string Sha256::final_hex() {
    static const char digits[] = "0123456789abcdef";
    const auto bytes = final_bytes();
    std::string text(64, '0');
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        text[2 * i] = digits[bytes[i] >> 4];
        text[2 * i + 1] = digits[bytes[i] & 15U];
    }
    return text;
}

std::string sha256_file(const std::string& path) {
    std::ifstream stream(path.c_str(), std::ios::binary);
    if (!stream) {
        throw std::runtime_error("cannot open file for SHA-256: " + path);
    }
    Sha256 digest;
    std::vector<unsigned char> buffer(1U << 20);
    while (stream) {
        stream.read(reinterpret_cast<char*>(&buffer[0]),
                    static_cast<std::streamsize>(buffer.size()));
        const std::streamsize count = stream.gcount();
        if (count > 0) {
            digest.update(&buffer[0], static_cast<std::size_t>(count));
        }
    }
    if (!stream.eof()) {
        throw std::runtime_error("failed while hashing file: " + path);
    }
    return digest.final_hex();
}

}  // namespace egmgpu
}  // namespace easygraph
