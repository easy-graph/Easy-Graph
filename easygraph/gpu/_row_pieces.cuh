
extern "C" __global__ void split_rows(const int* ptr, int2* pieces, int n, int chunk) {
    long long v=(long long)blockIdx.x * blockDim.x+threadIdx.x;
    if(v>=n) return;
    int count=(ptr[v+1]-ptr[v]-1)/chunk;
    if(count<=0)return;
    int base=1+atomicAdd(&pieces[0].x,count);
    for(int j=0;j<count;++j) pieces[base+j]=make_int2((int)v,ptr[v]+(j+1)*chunk);
}
