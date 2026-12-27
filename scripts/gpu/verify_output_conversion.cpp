// Check conversion, counts, guard zones and output lifetime without CUDA.
#include "egmgpu_output_preparation.h"
#include "egmgpu_owned_rows.h"

#include <algorithm>
#include <cstdint>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace easygraph::egmgpu::owned_rows;
using U = std::uint64_t;

namespace {
std::size_t checked = 0;

void check(bool ok) {
    if (!ok) throw std::runtime_error("Incorrect owned output or access outside the slice");
}

template<class T>
void distances_case(std::size_t size, std::size_t offset, Stores mode) {
    std::vector<U> ids(size);
    std::vector<T> input(size + 3);
    std::vector<double> expected(offset + size + 8, -99.), converted = expected;
    const T sentinel = std::numeric_limits<T>::max();
    const T invalid = sentinel - 1;
    const T finite = sentinel - 2;
    const T negative = std::numeric_limits<T>::is_signed ? static_cast<T>(-42) : finite;
    const T patterns[] = {T(0), T(1), T(3), T(41), T(42), finite, invalid, sentinel, negative};
    for (std::size_t i = 0; i < size; ++i) {
        ids[i] = i + offset;
        input[i + 3] = patterns[(i * 7 + offset) % 9];
    }
    for (U limit : {U(42), U(invalid), U(1) << 45}) {
        const U n = offset + size;
        U missing = 0, bad = 0;
        std::fill(converted.begin(), converted.end(), -99.);
        for (std::size_t i = 0; i < size; ++i) {
            const T x = input[i + 3];
            const bool none = x < 0 || x == sentinel;
            expected[offset + i] = none ? std::numeric_limits<double>::infinity() : double(x);
            missing += none;
            bad += !none && (U(x) >= limit || x == invalid);
        }
        const auto r = encoded_distances(ids.data(), 3, size, input.data(), sizeof(T),
                                         converted.data(), n, limit, mode);
        check(r.checked == size && r.invalid == bad && r.unreachable == missing);
        check(converted == expected);
        ++checked;
    }
}

void labels_case(std::size_t size, std::size_t offset, Stores mode) {
    std::vector<U> ids(size), input(size);
    std::vector<double> expected(offset + size + 8, -99.), converted = expected;
    U invalid = 0;
    const U n = offset + size;
    for (std::size_t i = 0; i < size; ++i) {
        ids[i] = i + offset;
        input[i] = i % 31 == 0 ? UINT64_MAX : (i % 37 == 0 ? n : i / 2);
        invalid += input[i] >= n;
        expected[offset + i] = static_cast<double>(input[i]);
    }
    check(labels(ids.data(), size, input.data(), converted.data(), n, mode) == invalid);
    check(converted == expected);
    ++checked;
}

std::size_t check_lifetime() {
    const std::size_t n = (1 << 20) + 811;
    std::vector<double> data(n + 3, 12.5);
    OutputPreparation pages;
    pages.begin(data.data() + 1, n, true);
    pages.populate();
    auto reader = std::async(std::launch::async, [&] { return pages.finish(); });
    const auto bytes = pages.finish();
    check(bytes == reader.get() && bytes <= n * sizeof(double));
    check(pages.stores() != Stores::Streaming || (pages.started() && bytes));
    for (int attempt = 0; attempt < 4; ++attempt) {
        try {
            OutputPreparation early;
            early.begin(data.data() + 1, n, true);
            throw attempt;
        } catch (int error) {
            check(error == attempt);
        }
    }
    check(std::all_of(data.begin(), data.end(), [](double x) { return x == 12.5; }));
    return pages.started() ? 1U : 0U;
}
}

int main() {
    for (auto mode : {Stores::Portable, Stores::Regular, Stores::Streaming}) {
        for (std::size_t size : {1U, 127U, 128U, 129U, 199U, 256U, 1025U, 131089U}) {
            for (std::size_t offset = 0; offset < 8; ++offset) {
                distances_case<std::uint8_t>(size, offset, mode);
                distances_case<std::uint16_t>(size, offset, mode);
                distances_case<std::uint32_t>(size, offset, mode);
                distances_case<std::int64_t>(size, offset, mode);
                labels_case(size, offset, mode);
            }
        }
    }
    const auto started = check_lifetime();
    std::cout << "checked=" << checked << " vector=" << vector_supported()
              << " population_started=" << started << std::endl;
}
