#pragma once
#include "egmgpu_owned_rows.h"
#include "egmgpu_wcc_certificate.h"
#include "egmgpu_owner_output_team.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <atomic>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace easygraph { namespace egmgpu {
struct WccPublicObservation {
    std::atomic<std::uint64_t> converted{0}, invalid{0}, certified{0}, noncanonical{0};
    void conversion(std::uint64_t count, std::uint64_t bad) {
        converted.fetch_add(count,std::memory_order_relaxed);
        invalid.fetch_add(bad,std::memory_order_relaxed);
    }
};
inline bool write_wcc_public_label(std::uint64_t global, std::uint64_t label,
                                   double* output, std::uint64_t count) {
    if(global>=count || label>=count)return false;
    output[global]=static_cast<double>(label);
    return true;
}
inline void assemble_wcc_public_owned(const std::uint64_t* ids,std::size_t size,
    const std::uint64_t* input,double* output,std::uint64_t count,WccPublicObservation& observation,
    owned_rows::Stores stores = owned_rows::Stores::Regular) {
    observation.conversion(size, owned_rows::labels(ids, size, input, output, count, stores));
}
inline void assemble_wcc_public_tiled(const std::uint64_t* source_for_global,
    const std::uint64_t* const* sources,double* output,std::size_t begin,std::size_t end,
    std::uint64_t count,WccPublicObservation& observation) {
    std::uint64_t bad=0;
    for(std::size_t global=begin;global<end;++global){
        const auto source=source_for_global[global];
        bad+=!write_wcc_public_label(global,sources[source>>32][static_cast<std::uint32_t>(source)],output,count);
    }
    observation.conversion(end-begin,bad);
}

// The calling/GIL thread owns this request-private array throughout execute_gang.
// Workers borrow only data(). Certification starts only after every producer
// has joined, so its indirect label reads never race an output write.
class WccPublicOutput {
    pybind11::array_t<double> values_;
    std::uint64_t count_;
    bool certified_=false,published_=false;
public:
    explicit WccPublicOutput(std::uint64_t count, bool zeroed = false):count_(count){
        if(count>(std::uint64_t(1)<<53) || count>static_cast<std::uint64_t>(std::numeric_limits<pybind11::ssize_t>::max())/sizeof(double))
            throw std::overflow_error("WCC worker FP64 output requires an exact dense label domain and addressable host storage");
        const auto size = static_cast<pybind11::ssize_t>(count);
        if (!zeroed) {
            values_ = pybind11::array_t<double>(size);
            return;
        }
        // Keep the same independently owned NumPy array, including its
        // default allocator. Reject nonstandard storage before taking data().
        auto raw = pybind11::module_::import("numpy").attr("zeros")(
            size, pybind11::dtype::of<double>());
        if (Py_TYPE(raw.ptr()) != pybind11::detail::npy_api::get().PyArray_Type_ ||
            !pybind11::array_t<double, pybind11::array::c_style>::check_(raw))
            throw std::runtime_error("invalid WCC zero-filled output dtype");
        values_ = pybind11::reinterpret_steal<pybind11::array_t<double>>(raw.release());
        if (!values_.owndata() || values_.ref_count() != 1 || !values_.writeable() ||
            values_.ndim() != 1 || values_.shape(0) != size ||
            values_.strides(0) != static_cast<pybind11::ssize_t>(sizeof(double)) ||
            reinterpret_cast<std::uintptr_t>(values_.data()) % alignof(double))
            throw std::runtime_error("invalid WCC zero-filled output storage");
    }
    double* data(){
        if(certified_ || published_)throw std::logic_error("WCC public output is no longer writable");
        return values_.mutable_data();
    }
    // Caller obtains the raw pointer before releasing the GIL. No Python API
    // is called in the parallel certificate body or while the GIL is released.
    void certify(const double* values,WccPublicObservation& counts,int width,
                 wcc_certificate::Kernel kernel,
                 owner_output::Observation& threads,const std::vector<int>* cpus=nullptr,
                 const wcc_certificate::ZeroScatter* exceptions=nullptr){
        if(certified_ || published_)throw std::logic_error("WCC public output already certified or published");
        if(counts.converted.load()!=count_ || counts.invalid.load())
            throw std::runtime_error("WCC worker output has an incomplete or invalid exact label domain");
        if (exceptions && width != 1)
            throw std::logic_error("WCC exception certificate expects one complete owner");
        owner_output::run(count_,width,threads,[&](std::size_t begin,std::size_t end){
            const auto bad = exceptions ? exceptions->check(values, end)
                                        : kernel.check(values, begin, end);
            counts.certified.fetch_add(end-begin,std::memory_order_relaxed);
            counts.noncanonical.fetch_add(bad,std::memory_order_relaxed);
        },cpus);
        if(counts.certified.load()!=count_ || counts.noncanonical.load())
            throw std::runtime_error("WCC worker output failed the complete canonical label certificate");
        certified_=true;
    }
    pybind11::array_t<double> publish(){
        if(!certified_ || published_)throw std::logic_error("WCC public output requires one completed certificate before publication");
        published_=true;return std::move(values_);
    }
};
inline pybind11::dict wcc_public_output_proof(std::uint64_t n,const WccPublicObservation& counts,int threads){
    if(counts.converted.load()!=n || counts.certified.load()!=n || counts.invalid.load() || counts.noncanonical.load())
        throw std::runtime_error("WCC public output proof has incomplete checks");
    pybind11::dict out;
    out["version"]="native_wcc_worker_public_fp64_v1";out["requested"]="1";
    out["eligible"]=true;out["used"]=true;out["reason"]="complete_private_worker_scatter_and_certificate";
    out["producer"]="numpy_owned_fp64_worker_scatter";out["complete_vertices"]=n;
    out["converted_vertices"]=counts.converted.load();out["certified_vertices"]=counts.certified.load();
    out["invalid_vertices"]=counts.invalid.load();out["noncanonical_vertices"]=counts.noncanonical.load();
    out["certificate_threads"]=threads;out["certificate_preserved"]=true;out["values_bytes"]=n*sizeof(double);
    out["intermediate_uint64_bytes_avoided"]=n*sizeof(std::uint64_t);
    out["intermediate_payload_write_bytes_avoided"]=n*sizeof(std::uint64_t);
    return out;
}
}} // namespace easygraph::egmgpu
