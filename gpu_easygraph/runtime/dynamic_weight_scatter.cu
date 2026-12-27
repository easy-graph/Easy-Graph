#include <cuda_runtime.h>
#include <cstddef>
__global__ void dynamic_scatter(double* target,const int* position,const double* values,std::size_t count) {
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<count)target[position[i]]=values[i];
}
extern "C" cudaError_t eggpu_dynamic_scatter_f64(double* target,const int* position,const double* values,std::size_t count) {
 if(count)dynamic_scatter<<<unsigned((count+255)/256),256>>>(target,position,values,count);
 return cudaGetLastError();
}

template<bool Paired>
__global__ void dynamic_expand_f64(double* target, const unsigned char* data,
                                   std::size_t count, int origin) {
    const auto i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned value;
    if (Paired) {
        const unsigned code = data[i/2];
        value = unsigned(origin) + ((code >> ((i & 1)*4)) & 15u);
    } else value = data[i];
    target[i] = static_cast<double>(value);
}

extern "C" cudaError_t eggpu_dynamic_expand_f64(double* target, const unsigned char* data,
                                                std::size_t count, int origin) {
    if (!count) return cudaSuccess;
    const auto blocks = unsigned((count+255)/256);
    if (origin >= 0) dynamic_expand_f64<true><<<blocks,256>>>(target,data,count,origin);
    else dynamic_expand_f64<false><<<blocks,256>>>(target,data,count,origin);
    return cudaGetLastError();
}
