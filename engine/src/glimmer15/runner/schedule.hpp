#pragma once

#include "prefix.hpp"
#include <algorithm>

namespace glimmer {

// Both the final prompt pass and the first decode use the decode bucket.
// Extra causal padding must fit the allocation and avoid draft-ring wrap.
struct PrefillTail {
    int tail,last,pad,required_end;

    static bool can_pad(int prompt,int last,int limit){
        return last>64&&last<128&&prompt+128-last<=limit;
    }

    static PrefillTail make(int prompt,int last,int batch,bool pad128,int wide){
        const int pad=wide?wide-last:pad128?128-last:0;
        const int tail=last==batch||pad||wide?0:(last-1)/16;
        return {tail,last-16*tail,pad,prompt+std::max(16,pad)};
    }
};

// Early full batches can skip the draft projection if every row expires
// before the first proposal and before any checkpoint that needs it.
struct DraftSchedule {
    int prompt,batch,window,early;
    bool prune,retain,recent;

    static DraftSchedule make(int prompt,int cached,int batch,int window,bool skip_offline,
                              bool prune,bool retain,bool recent){
        const int length=prune?prompt-cached:skip_offline?prompt:0;
        return {prompt,batch,window,std::max(0,(length-window)/batch),prune,retain,recent};
    }

    bool skip(int index,int chunks,int end) const {
        const bool needed_for_history=recent&&retain&&prompt-end<window+9*512+batch;
        return !needed_for_history&&index<chunks&&index<early&&
               (!prune||PrefixIndex::skip_draft(end,prompt,batch,window,retain));
    }
};

// Grid limits affect the number of attention partitions launched. Their
// split boundaries and KV indices stay fixed when the graph grows.
struct GraphSchedule {
    static int decode(int prompt,int need,int limit,bool buckets){
        if(!buckets)return limit;
        int reach=std::min(limit,prompt+16384+16);
        while(reach<need&&reach<limit)reach=std::min(limit,reach*2);
        return std::min(limit,need<=512?512:need<=1024?1024:need<=2048?2048:reach);
    }

    static int prefill(int need,int limit,bool grow){
        if(!grow)return limit;
        int k=8192;
        while(k<need)k+=k/2;
        return std::min(limit,k);
    }

    // A compact KV allocation can cap the grid below the request limit.
    // The final prompt pass shares the decode grid, including padded rows.
    int prompt,capacity,compact;
    bool buckets,grow;
    int prefill_bucket,decode_bucket;

    int limit() const {return compact?std::min(capacity,compact):capacity;}

    static GraphSchedule make(int prompt,int capacity,int compact,bool buckets,bool grow,
                              int first_end,int required_end){
        if(required_end>compact)compact=0;
        GraphSchedule plan{prompt,capacity,compact,buckets,grow,0,0};
        const int limit=plan.limit();
        plan.grow=grow&&limit>8192;
        plan.prefill_bucket=prefill(first_end,limit,plan.grow);
        plan.decode_bucket=decode(prompt,required_end,limit,buckets);
        return plan;
    }

    bool extend_prefill(int need){
        if(!grow||need<=prefill_bucket)return false;
        prefill_bucket=prefill(need,limit(),true);
        return true;
    }

    enum class Decode { replay,recapture,expand };
    Decode extend_decode(int need){
        if(need<=decode_bucket)return Decode::replay;
        // Moving the KV slabs invalidates the pointers captured for decode.
        // The current bucket cannot exceed the compact limit.
        const bool expand=compact&&need>compact;
        if(expand)compact=0;
        decode_bucket=decode(prompt,need,limit(),buckets);
        return expand?Decode::expand:Decode::recapture;
    }
};

}  // namespace glimmer
