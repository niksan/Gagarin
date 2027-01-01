#pragma once

#include <initializer_list>

namespace glimmer {

// Per-GPU memory estimate for the GGUF runner. The caller counts all
// replicated weights before division, including any GPU embedding table.
struct MemoryPlan {
    double weights;
    int devices,capacity,hidden,intermediate,ring;
    bool draft,sampled_draft;

    double need_mib(bool wide,int batch) const {
        const double kv=double(capacity)*(wide?6968:5512)+39.*ring*536;
        const double rows=double(batch)*(2.*(2*hidden+3*intermediate+2*4096+2*256+5*hidden)+
                                        (draft?10.*hidden:0)+(devices>1?8.*hidden:0));
        double fixed=(24+48+16+14)*1048576.+(draft?48.*1048576:0);
        // Lazy single-GPU sampler and CUB scratch storage.
        if(sampled_draft)fixed+=80.*1048576;
        // The last term covers the CUDA context, kernels and graphs.
        return ((weights+kv)/devices+rows+fixed)/1048576+(draft?755:685);
    }

    enum class KV { automatic,int8,q4 };
    struct Fit { bool fits,wide; int batch; double mib; };

    // Prefer larger batches, then INT8 global KV at each size. A fixed
    // width can use the small 64- and 16-row layouts as well.
    Fit choose(double budget,int fixed,KV kv) const {
        const double usable=budget*.96;
        for(int batch:{512,256,128,64,16})for(bool wide:{true,false}){
            if(fixed?batch!=fixed:batch<128)continue;
            if(kv!=KV::automatic&&wide!=(kv==KV::int8))continue;
            const double mib=need_mib(wide,batch);
            if(mib>usable)continue;
            return {true,wide,batch,mib};
        }
        const bool wide=kv==KV::int8;
        const int batch=fixed?fixed:128;
        return {false,wide,batch,need_mib(wide,batch)};
    }
};

}  // namespace glimmer
