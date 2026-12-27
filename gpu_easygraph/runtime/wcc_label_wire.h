#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace gpu_easygraph { namespace runtime {

// Labels start at a validated dense global ID. Union and propagation can
// only lower them, and there is no reserved infinity value. This bound
// applies to IDs even when an original Python node key is much larger.
inline std::size_t wcc_label_wire_bytes(
    const char* setting, std::uint64_t vertex_count, bool distributed_forest) {
    const std::string mode = setting ? setting : "auto";
    if (mode != "auto" && mode != "u32" && mode != "u64")
        throw std::invalid_argument("EGGPU_WCC_LABEL_WIRE must be auto, u32 or u64");
    if (!distributed_forest || mode == "u64") return sizeof(std::uint64_t);
    if (vertex_count && vertex_count - 1 <= std::numeric_limits<std::uint32_t>::max())
        return sizeof(std::uint32_t);
    if (mode == "u32")
        throw std::invalid_argument("WCC global IDs do not fit the requested u32 exchange");
    return sizeof(std::uint64_t);
}

}}  // namespace gpu_easygraph::runtime
