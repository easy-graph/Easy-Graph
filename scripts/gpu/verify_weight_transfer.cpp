#include "egmgpu_weight_transfer_cache.h"
#ifdef NDEBUG
#error Run this verification with assertions enabled
#endif
#include <stdexcept>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <chrono>
#include <vector>
#include <cassert>
#include <iostream>
#include <iomanip>
using namespace eg_transfer;
using Clock=std::chrono::steady_clock;
static bool reference(const double* values, std::size_t n, Byte* bytes) {
    for (std::size_t i=0; i<n; ++i) {
        const double x=values[i];
        if (!std::isfinite(x) || std::signbit(x) || x>255. || std::trunc(x)!=x)
            return false;
        bytes[i]=static_cast<Byte>(x);
    }
    return true;
}

void correctness(Encode encode) {
    const Encode expected=encode==scalar ? reference : scalar;
    std::mt19937_64 gen(896);
    for (int z=0;z<20000;++z){
        std::size_t len=1+gen()%521;
        std::vector<double>a(len);
        std::vector<Byte> out(len+2,135),ref(len+2,135);
        for(auto&v:a)v=double(gen()%256);
        if(z%4) {
            double& w=a[gen()%len];
            const double special[]={-0.,-1.,255.99,256.,1e-301,INFINITY,-INFINITY,NAN,
                std::numeric_limits<double>::denorm_min(),0.9,0.5,1./3.,1.e23,4294967295.,-4.e9};
            if(z%3)w=special[gen()%(sizeof(special)/sizeof(double))];
            else {
                const auto bits=gen();
                std::memcpy(&w,&bits,8);
            }
        }
        const bool valid=expected(a.data(),len,ref.data()+1);
        const bool actual=encode(a.data(),len,out.data()+1);
        assert(valid==actual && (!valid || ref==out));
        assert(out[0]==135&&out.back()==135);
    }
}
using easygraph::egmgpu::WeightColumn;
using easygraph::egmgpu::WeightTransferCache;
using Status=WeightTransferCache::Status;

static void lifetime() {
    WeightTransferCache cache;
    constexpr std::size_t n=4096;
    std::vector<double> a(n);
    for(std::size_t i=0; i<n; ++i) a[i]=double(i%256);
    WeightColumn x(a);
    assert(cache.lookup(x).status==Status::Skip);
    cache.reset(n/2-1);
    assert(cache.lookup(x).status==Status::Skip);
    cache.reset(2*n);
    assert(cache.lookup(x).status==Status::First);
    assert(cache.lookup(x).status==Status::Encoded);
    assert(cache.used()==n && x.owners()==1);
    auto packed=cache.lookup(x);
    assert(packed.status==Status::Hit);
    for(std::size_t i=0;i<n;++i) assert(packed.data[i]==a[i]);
    const auto id=x.base_id();
    x.set(25,11.);
    assert(id==x.base_id()&&cache.lookup(x).status==Status::First&&cache.used()==0);
    assert(cache.lookup(x).data[25]==11);
    WeightColumn y=x;
    y.apply({25,100},{256.5,-0.0},true);
    assert(y.sparse()&&cache.lookup(y).status==Status::Hit);
    assert(cache.lookup(y).data[25]==11&&y[25]==256.5);
    x.set(25,0.25);
    assert(x.base_id()!=y.base_id()&&cache.lookup(x).status==Status::First);
    assert(cache.lookup(x).status==Status::Invalid);
    assert(cache.lookup(y).status==Status::Hit);
    x=std::vector<double>(n,-0.0);
    assert(cache.lookup(x).status==Status::First);
    assert(cache.lookup(x).status==Status::Invalid);
    x=std::vector<double>(a);
    assert(cache.lookup(x).status==Status::First);
    assert(cache.lookup(x).data[25]==25);
    assert(cache.used()==2*n);
    {
        WeightColumn z(a);
        assert(cache.lookup(z).status==Status::First);
        assert(cache.lookup(y).status==Status::Hit);
        assert(cache.lookup(z).status==Status::Encoded);
        assert(cache.used()==2*n);
        assert(cache.lookup(y).status==Status::Hit);
        assert(cache.lookup(x).status==Status::First);
    }
    cache.purge();
    assert(cache.used()==n);
    cache.reset(0);
    assert(cache.used()==0 && cache.lookup(y).status==Status::Skip);
}

static unsigned decoded(const WeightTransferCache::Result& p, std::size_t i) {
    if (p.origin < 0) return p.data[i];
    return unsigned(p.origin) + ((p.data[i/2] >> ((i&1)*4)) & 15u);
}

static void check_pairs(Encode encode) {
    for (int start : {0, 1, 16, 33, 239, 240}) {
        for (int tail : {0,1,5,15,192,8191}) {
            const std::size_t n = 65536 + tail;
            std::vector<double> x(n);
            for (std::size_t i=0; i<n; ++i) x[i] = start + i%16;
            const auto bytes = n/2 + n%2;
            std::vector<Byte> out(bytes+1, 0xaf);
            assert(origin(x.data(),n,encode)==start);
            assert(pairs(x.data(),n,out.data(),start,encode)==Packing::Success);
            assert(out.back()==0xaf);
            WeightColumn a(x);
            WeightTransferCache cache;
            cache.reset(bytes);
            assert(cache.lookup(a).status==Status::First);
            auto hit=cache.lookup(a);
            assert(hit.status==Status::Encoded && hit.origin==start && hit.bytes==bytes);
            for (std::size_t i=0; i<n; ++i) assert(x[i]==decoded(hit,i));
            x.back()=start==240?221:255;
            assert(pairs(x.data(),n,out.data(),start,encode)==Packing::Wider);
            WeightColumn b(x);
            assert(cache.lookup(b).status==Status::First);
            assert(cache.lookup(b).status==Status::Skip);
            cache.reset(n);
            cache.lookup(b);
            auto wide=cache.lookup(b);
            assert(wide.status==Status::Encoded && wide.bytes==n && wide.origin<0);
            assert(decoded(wide,n-1)==x.back());
            for (double v:{-0., 1.5, std::numeric_limits<double>::denorm_min()}) {
                x.back()=v;
                assert(pairs(x.data(),n,out.data(),start,encode)==Packing::Inexact);
            }
        }
    }
}

static void stress() {
    WeightTransferCache cache;
    std::mt19937_64 gen(588);
    std::vector<WeightColumn> values(48);
    std::size_t hit=0;
    for(std::size_t i=0; i<150000; ++i) {
        if(i%1703==0)cache.reset(gen()%22000);
        auto& column=values[gen()%values.size()];
        auto mode=gen()%12;
        if(column.empty()||mode==0) {
            const auto size=1+gen()%2048;
            column=std::vector<double>(size,gen()%256);
        }
        if(mode==1) column=values[gen()%values.size()];
        if(!column.empty()&&mode==2) {
            const auto position=gen()%column.size();
            column.set(position,double(gen()%512)/2.);
        }
        if(!column.empty()&&mode==3) {
            const auto position=int(gen()%column.size());
            column.apply({position},{double(gen()%512)/2.},true);
        }
        auto result=cache.lookup(column);
        if(result.data) {
            if(result.status==Status::Hit) ++hit;
            auto unpack=column.materialize();
            for(std::size_t j=0; j<unpack.size(); ++j) unpack[j]=double(decoded(result,j));
            column.restore_overlay([&](const double*,const std::vector<int>& p,const std::vector<double>& v){
                for(std::size_t j=0; j<p.size(); ++j) unpack[p[j]]=v[j];
                return true;
            });
            auto expected=column.materialize();
            assert(!std::memcmp(expected.data(),unpack.data(),expected.size()*sizeof(double)));
        } else assert(result.status!=Status::Hit && result.status!=Status::Encoded);
        assert(cache.used()<=cache.budget());
    }
    assert(hit>150);
    std::cout<<"Cache trace 150000 operations with "<<hit<<" hits"<<std::endl;
}
int main(){
    std::vector<Encode> encoders={scalar};
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    if(__builtin_cpu_supports("avx2"))encoders.push_back(avx2);
    if(__builtin_cpu_supports("avx512f")&&__builtin_cpu_supports("avx512vl"))encoders.push_back(avx512);
#endif
    for (auto f:encoders) { correctness(f); check_pairs(f); }
    std::cout<<"Exact round trip "<<20000*encoders.size()<<" random cases"<<std::endl;
    lifetime();
    stress();
    return 0;
}
