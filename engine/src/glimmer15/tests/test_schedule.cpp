#include "runner/memory_plan.hpp"
#include "runner/schedule.hpp"

#include <stdexcept>

using namespace glimmer;

static void check(bool ok,const char* message){
    if(!ok)throw std::runtime_error(message);
}

static void check_graph_transitions(){
    using Decode=GraphSchedule::Decode;
    // At 129 cached rows, a 256-row block and a padded 65-row tail need
    // one more row than the 512-position decode graph can address.
    const auto tail=PrefillTail::make(450,65,256,true,0);
    auto padded=GraphSchedule::make(450,131072,0,true,true,129+256+16,tail.required_end);
    check(padded.decode_bucket==1024&&padded.extend_decode(1024)==Decode::replay,"padded decode bucket");
    check(padded.extend_decode(1025)==Decode::recapture&&padded.decode_bucket==2048,"next decode bucket");

    auto long_prompt=GraphSchedule::make(65536,131072,0,true,true,8193,65552);
    check(long_prompt.grow&&long_prompt.prefill_bucket==12288,"start from cached prefix");
    check(!long_prompt.extend_prefill(12288)&&long_prompt.extend_prefill(12289)&&
          long_prompt.prefill_bucket==18432&&long_prompt.decode_bucket==81936,"independent prefill grid");

    for(bool buckets:{false,true}){
        // The first speculative round fits exactly. One accepted row
        // moves the next sixteen-row verification across the KV boundary.
        auto compact=GraphSchedule::make(8176,262144,8192,buckets,true,528,8192);
        check(!compact.grow&&!compact.extend_prefill(8192)&&compact.decode_bucket==8192,"fixed compact grid");
        check(compact.extend_decode(8192)==Decode::replay,"exact compact boundary");
        check(compact.extend_decode(8193)==Decode::expand&&compact.compact==0&&
              compact.decode_bucket==(buckets?24576:262144),"KV expansion and recapture");
        check(compact.extend_decode(8209)==Decode::replay,"KV expanded twice");
        auto expanded=GraphSchedule::make(8177,262144,8192,buckets,true,528,8193);
        check(!expanded.compact&&expanded.grow&&expanded.extend_decode(8193)==Decode::replay,
              "first verification already exceeds compact KV");
    }

    // Replay the pre-refactor grid rules, including a request shorter than
    // the compact limit and a serial verifier advancing one row per round.
    for(int capacity:{4096,65536})for(int compact:{0,8192,16384})
    for(bool buckets:{false,true})for(bool grow:{false,true}){
        const int prompt=300;
        auto schedule=GraphSchedule::make(prompt,capacity,compact,buckets,grow,272,prompt+16);
        int limit=compact?std::min(capacity,compact):capacity;
        int live=GraphSchedule::decode(prompt,prompt+16,limit,buckets);
        check(schedule.grow==(grow&&limit>8192)&&schedule.decode_bucket==live,"initial graph state");
        for(int need=prompt+1;need<=capacity;++need){
            const bool expand=compact&&need>compact&&limit!=capacity;
            if(expand)limit=capacity;
            const bool recapture=need>live;
            if(recapture)live=GraphSchedule::decode(prompt,need,limit,buckets);
            const auto action=schedule.extend_decode(need);
            check((action==Decode::expand)==expand&&(action!=Decode::replay)==recapture&&
                  schedule.decode_bucket==live&&schedule.decode_bucket>=need,"decode grid differs from reference");
        }
    }
}

int main(){
    check_graph_transitions();
    check(PrefillTail::can_pad(1985,65,2048)&&!PrefillTail::can_pad(1986,65,2048),"draft ring wrap");
    check(!PrefillTail::can_pad(64,64,2048)&&!PrefillTail::can_pad(128,128,2048),"padding bounds");
    const auto padded=PrefillTail::make(1985,65,256,true,0);
    check(padded.tail==0&&padded.last==65&&padded.pad==63&&padded.required_end==2048,"padded shadow pass");
    const auto wide=PrefillTail::make(2048,64,256,false,64);
    check(wide.tail==0&&wide.last==64&&wide.pad==0&&wide.required_end==2064,"aligned wide pass");
    for(int batch:{16,64,128,256,512})for(int last=1;last<=batch;++last){
        const auto plain=PrefillTail::make(256+last,last,batch,false,0);
        check(plain.tail*16+plain.last==last&&plain.last>0&&plain.pad==0,"missing tail rows");
        check(last==batch?plain.tail==0:plain.last<=16,"ordinary tail width");
    }

    auto offline=DraftSchedule::make(8192,0,256,2048,true,false,false,false);
    check(offline.early==24&&offline.skip(23,31,6144)&&!offline.skip(24,31,6400),"offline expiry");
    auto cached=DraftSchedule::make(40960,32768,256,2048,false,true,true,true);
    check(cached.early==24&&cached.skip(0,31,33024)&&!cached.skip(5,31,34304),"recent checkpoints");
    check(!cached.skip(0,0,33024),"only full batches can skip drafting");

    check(GraphSchedule::prefill(1,65536,false)==65536,"fixed prefill");
    check(GraphSchedule::prefill(8192,65536,true)==8192&&
          GraphSchedule::prefill(8193,65536,true)==12288&&
          GraphSchedule::prefill(12289,16384,true)==16384,"prefill growth");
    for(int split:{512,1024,2048}){
        check(GraphSchedule::decode(300,split,65536,true)==split,"decode bucket");
        check(GraphSchedule::decode(300,split+1,65536,true)>split,"decode growth");
    }
    const int first=16384+300+16;
    check(GraphSchedule::decode(300,first,65536,true)==first&&
          GraphSchedule::decode(300,first+1,65536,true)==2*first,"long decode");
    check(GraphSchedule::decode(300,first+1,first,true)==first&&
          GraphSchedule::decode(300,1,65536,false)==65536,"capacity limit");

    using KV=MemoryPlan::KV;
    MemoryPlan plan{0,1,524288,6656,19968,2560,true,false};
    const double full=plan.need_mib(true,512);
    check(full-plan.need_mib(false,512)==728.0,"global KV bytes");
    plan.sampled_draft=true;
    check(plan.need_mib(true,512)==full+80,"sampler reserve");
    const double budget=(full+79)/.96;
    auto fit=plan.choose(budget,0,KV::automatic);
    check(fit.fits&&!fit.wide&&fit.batch==512,"prefer batch width");
    fit=plan.choose(budget,0,KV::int8);
    check(fit.fits&&fit.wide&&fit.batch==256,"forced INT8");
    fit=plan.choose(budget,512,KV::int8);
    check(!fit.fits&&fit.mib==full+80,"forced prefill");
    fit=plan.choose(65536,16,KV::q4);
    check(fit.fits&&!fit.wide&&fit.batch==16,"explicit narrow batch");
    fit=plan.choose(1,0,KV::automatic);
    check(!fit.fits&&fit.mib==plan.need_mib(false,128),"minimum memory report");
}
