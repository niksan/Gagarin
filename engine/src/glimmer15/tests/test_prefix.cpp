#include "runner/prefix.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

int main() try {
    using glimmer::PrefixIndex;
    using glimmer::PrefillPlan;
    // Text-only prefix scanning must stop at the very first mismatch.
    std::array<int,4098> text{}, edited{};
    for(int i=0;i<int(text.size());i++)text[i]=edited[i]=i%202048;
    if(PrefixIndex::text_common(nullptr,nullptr,0))throw std::runtime_error("empty prefix");
    for(int n:{0,1,15,16,17,31,32,33,1023,1024,4096}){
        for(int pos=0;pos<=n;pos++){
            edited[pos+1]^=1;
            if(PrefixIndex::text_common(text.data()+1,edited.data()+1,n)!=pos)
                throw std::runtime_error("text prefix mismatch");
            edited[pos+1]^=1;
        }
    }

    for(auto text:{"16","64","128","256","512"})
        if(PrefillPlan::parse_width(text)!=std::stoi(text))throw std::runtime_error("valid --ubatch");
    for(auto text:{"","-16","32","0"," 64","64x","128.0","+512","1024","4294967312"})
        if(PrefillPlan::parse_width(text))throw std::runtime_error("invalid --ubatch");
    if(PrefillPlan::fit_width(512,32)!=16 || PrefillPlan::fit_width(512,64)!=64 ||
       PrefillPlan::fit_width(256,200)!=128 || PrefillPlan::fit_width(64,524288)!=64)
        throw std::runtime_error("incorrect prefill capacity limit");
    // A sliding checkpoint keeps overlapping rows in place. Compare it
    // with an absolute reference through host and device wraparounds.
    for(int unit:{1,32}){
        constexpr int window=2048;
        const int slots=window/unit+(unit>1);
        std::array<int,window> ring{};
        ring.fill(-1);
        PrefixIndex saved;
        for(int end:{257,2047,2048,2049,2079,2080,2145,4096,4111,4111,8193,32768,32899}){
            int start=saved.save_start(0,end,window);
            if(start!=std::max(saved.ends[0],end-window))throw std::runtime_error("redundant snapshot rows");
            int stop=(end+unit-1)/unit;
            for(int i=start/unit;i<stop;){
                auto span=PrefixIndex::copy_span(i,stop,unit==1?2048:80,slots);
                if(span.count<=0 || span.host+span.count>slots)throw std::runtime_error("bad checkpoint extent");
                for(int j=0;j<span.count;j++)ring[span.host+j]=i+j;
                i+=span.count;
            }
            saved.note(0,end);
            for(int i=std::max(0,end-window)/unit;i<stop;i++)
                if(ring[i%slots]!=i)throw std::runtime_error("missing or stale checkpoint row");
            if(saved.save_start(1,end,window)!=std::max(0,end-window))
                throw std::runtime_error("periodic checkpoint must remain complete");
        }
        saved.cut(1000);
        if(saved.save_start(0,2559,window)!=511)throw std::runtime_error("reused discarded rows");
    }
    PrefixIndex index;
    auto expect = [&](int common, int end, int want) {
        auto hit = index.choose(common, end);
        if (hit.count != want) throw std::runtime_error("incorrect reusable prefix");
    };
    expect(4100, 4100, 0);
    index.note(1, 32768);
    index.note(2, 65536);
    index.note(0, 72960);
    if(index.can_reuse_decode(false, false) || index.can_reuse_decode(true, true) ||
       !index.can_reuse_decode(true, false))
        throw std::runtime_error("packed decode and wide prefill have different rounding");
    index.live = true;
    expect(73400, 73400, 73400);
    expect(73399, 73400, 72960);
    expect(72959, 73400, 65536);
    expect(50000, 73400, 32768);
    expect(0, 73400, 0);
    index.cut(32768);
    expect(73900, 73900, 32768);
    index.note(2, 65618); // unaligned start after a previous reply
    expect(65617, 73900, 32768);
    expect(65618, 73900, 65618);
    index.clear();
    expect(73900, 73900, 0);
    if(index.slot(32512,32768,90000,256)!=1 ||
       index.slot(32768,33024,90000,256)!=-1 ||
       index.slot(3328,3584,3840,256)!=0 ||
       index.slot(32700,32956,90000,256)!=1)
        throw std::runtime_error("checkpoint missed or too frequent");
    // Every slot, including the one closest to the question, must have
    // the same 2048 draft rows it would have had without the fast path.
    for(int width:{16,64,128,256,512}) for(int start:{0,25,2049,31769,32768,73005}){
        for(int p:{start+2160,start+70011,start+131354}){
            int skipped_to=start;
            for(int end=start+width;end<p;end+=width){
                if(index.skip_draft(end,p,width,2048,true))skipped_to=end;
                if(index.slot(end-width,end,p,width)>=0&&skipped_to>start&&skipped_to>end-2048)
                    throw std::runtime_error("incomplete checkpoint after draft skip");
            }
            if(skipped_to>p-2048||(p-start>70000&&skipped_to==start))
                throw std::runtime_error("wrong draft history for first generation step");
        }
    }
    if(!index.skip_draft(30720,70000,256,2048,true) ||
       index.skip_draft(30976,70000,256,2048,true) ||
       index.skip_draft(32768,70000,256,2048,true) ||
       !index.skip_draft(32768,70000,256,2048,false) ||
       index.skip_draft(68000,70000,256,2048,false))
        throw std::runtime_error("draft skip boundary");
    for(int batch:{16,64,128,256,512}) for(int end:{257,2049,32768,32769,65555,524271}){
        for(int last=1; last<=batch && last<=end; ++last){
            int width=PrefixIndex::tail_width(end,last,batch,524288,true);
            if(width && (width<last || width>batch || end-last+width>524288 ||
                         (end-last)/32768!=(end-1)/32768 || (width!=128 && width!=256)))
                throw std::runtime_error("unsafe wide tail");
        }
    }
    for(int batch:{64,128,256,512}) for(int last=49;last<=64;++last){
        const int expected=last==batch?0:64;
        if(PrefixIndex::tail_width(512+last,last,batch,576,true,true)!=expected ||
           PrefixIndex::tail_width(512+last,last,batch,575,true,true)!=0 ||
           PrefixIndex::tail_width(32769,last,batch,524288,true,true)!=0 ||
           PrefixIndex::tail_width(32768,last,batch,524288,true,true)!=expected ||
           PrefixIndex::tail_width(32769,last,batch,524288,false,true)!=expected)
            throw std::runtime_error("incorrect single-GPU 64-row tail");
    }
    if(PrefixIndex::tail_width(512,48,128,524288,false,true)!=0 ||
       PrefixIndex::tail_width(512,49,128,524288,false,false)!=128 ||
       PrefixIndex::tail_width(512,65,128,524288,false,true)!=128 ||
       PrefixIndex::tail_width(512,129,256,524288,false,true)!=256)
        throw std::runtime_error("incorrect narrow tail boundary");
    if(PrefixIndex::tail_width(4095,255,256,524288,true)!=256 ||
       PrefixIndex::tail_width(3930,90,256,524288,true)!=128 ||
       PrefixIndex::tail_width(4000,48,256,524288,false)!=0 ||
       PrefixIndex::tail_width(32769,129,256,524288,true)!=0 ||
       PrefixIndex::tail_width(32769,129,256,524288,false)!=256 ||
       PrefixIndex::tail_width(524271,170,256,524288,true)!=0)
        throw std::runtime_error("incorrect prefill tail selection");
    // An adaptive run may coalesce pairs of 256-row passes, but must
    // preserve every periodic and final rollback point of the old schedule.
    for(int cached:{0,32768,32801,65536}) for(int length=1;length<=68000;length+=13){
        const int end=cached+length;
        auto plan=glimmer::PrefillPlan::make(length,512,true,cached,true);
        if(plan.last<=0||plan.last>plan.width||plan.halves<0||plan.halves>2||
           plan.chunks*plan.width+256*plan.halves+plan.last!=length)
            throw std::runtime_error("invalid adaptive prefill plan");
        auto checkpoints=[&](auto schedule){
            PrefixIndex x;
            int pos=cached;
            for(int i=0;i<schedule.chunks+schedule.halves;i++){
                int width=i<schedule.chunks?schedule.width:256;
                int slot=x.slot(pos,pos+width,end,256);
                if(slot>=0)x.note(slot,pos+width);
                pos+=width;
            }
            return x.ends;
        };
        auto ref=glimmer::PrefillPlan::make(length,256,false,cached,true);
        if(checkpoints(plan)!=checkpoints(ref))throw std::runtime_error("changed rollback point");
    }
    for(int length:{512,640,768,795,825,960,1024,8191,16384,507888}){
        auto plan=glimmer::PrefillPlan::make(length,512,true,0,false);
        if(plan.width!=512 || plan.chunks!=((length-1)/512) ||
           (plan.last>256 && plan.last!=512))
            throw std::runtime_error("slow adaptive tail");
    }
    int snapshots=0;
    for(int p=0;p+256<1048576;p+=256){
        int slot=index.slot(p,p+256,1048576,256);
        if(slot>=0){
            ++snapshots;
            index.note(slot,p+256);
        }
    }
    if(snapshots!=32) throw std::runtime_error("excess snapshot memory");
    expect(1048500,1048576,1048320);
    std::cout<<"bounded prompt checkpoints OK\n";
} catch(const std::exception& e){ std::cerr<<e.what()<<"\n";return 1; }
