#include "egmgpu_wcc_certificate.h"
#include <vector>
#include <random>
#include <algorithm>
#include <thread>
#include <numeric>
#include <cstring>
#include <cassert>
#include <iostream>

#ifdef NDEBUG
#error Verification requires assertions
#endif
namespace wc=easygraph::egmgpu::wcc_certificate;
using U=std::uint64_t;
using Buffer=std::vector<U>;
using Values=std::vector<double>;
static U pair(int local, int root) {
    U word;
    int v[] = {local, root};
    std::memcpy(&word, v, sizeof(word));
    return word;
}

static bool fails(Buffer rows, const Buffer& pairs, double initial=0.) {
    Values out(rows.size());
    out.back() = initial;
    wc::ZeroScatter state;
    int count = int(pairs.size());
    try {
        state.prepare(out.data(),out.size());
        state.write(rows.data(),pairs.data(),count);
        return state.check(out.data(),out.size()) != 0;
    } catch (const std::exception&) { return true; }
}

int main() {
    std::mt19937 gen(994);
    int cases = 0;
    for (int z=0;z<3200;++z) {
        const int n=z<8 ? 1<<z : 32+int(gen()%32768);
        const int count=int(gen()%(n/16+1));
        Buffer ids(n),local(n),packet;
        std::iota(ids.begin(),ids.end(),0);
        std::shuffle(ids.begin(),ids.end(),gen);
        for (int i=0;i<n;++i) local[ids[i]]=i;
        Values dense(n);
        Buffer chosen(ids);
        chosen.erase(std::find(chosen.begin(),chosen.end(),0));
        chosen.resize(count);
        std::sort(chosen.begin(),chosen.end());
        for (int i=0;i<count;++i) {
            const auto vertex=chosen[i];
            const auto root=i%5==0 ? vertex : chosen[i - i%5];
            packet.push_back(pair(int(local[vertex]),int(root)));
            dense[vertex]=double(root);
        }
        std::shuffle(packet.begin(),packet.end(),gen);
        wc::ZeroScatter proof;
        Values v(n);
        std::thread t;
        if (z<512) t=std::thread([&]{ proof.prepare(v.data(),v.size()); });
        proof.prepare(v.data(),v.size());
        proof.write(ids.data(),packet.data(),count);
        if (t.joinable()) t.join();
        assert(v==dense && !proof.check(v.data(),n) && !wc::scalar(v.data(),0,n));
        assert(proof.check(v.data(),n-1) && proof.check(dense.data(),n));
        if(count) {
            v[chosen[0]]=0.;
            assert(proof.check(v.data(),n));
        }
        ++cases;
    }
    Buffer rows(128);
    std::iota(rows.begin(),rows.end(),0);
    std::vector<Buffer> invalid={
        {pair(-1,1)},{pair(128,1)},{pair(3,-1)},{pair(6,0)},
        {pair(2,130)},{pair(1,2)},{pair(3,2)},{pair(0,1)},
        {pair(5,5),pair(5,5)},{pair(1,1),pair(2,1),pair(3,2)},
        Buffer(9,pair(7,7))};
    for(const auto& data:invalid)assert(fails(rows,data));
    assert(fails(rows,{},-0.) && fails(rows,{},1.) && fails(rows,{},NAN));
    rows[3]=999;assert(fails(rows,{pair(3,3)}));
    rows[3]=4;assert(fails(rows,{pair(3,4),pair(4,4)}));
    std::cout << cases << " canonical columns, 512 concurrent checks, 16 invalid inputs\n";
}
