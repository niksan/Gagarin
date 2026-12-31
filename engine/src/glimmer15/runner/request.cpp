#include "request.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <charconv>
#include <ostream>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace glimmer {
void write_ids(std::ostream& out,const int* ids,size_t count){
    // Leave room for a comma, sign and ten digits of a 32-bit ID.
    char buf[4096];
    auto p=buf;
    for(size_t i=0;i<count;i++){
        if(buf+sizeof(buf)-p<12){
            out.write(buf,p-buf);
            p=buf;
        }
        if(i)*p++=',';
        p=std::to_chars(p,buf+sizeof(buf),ids[i]).ptr;
    }
    if(p!=buf)out.write(buf,p-buf);
}

// A long list of IDs dominates request parsing. For the compact form
// emitted by glimmer_serve, read decimal IDs straight into their final
// storage. Any other spelling goes through the normal JSON parser.
static size_t leading_ids(const std::string& line,int capacity,int vocab,std::vector<int>& ids){
    constexpr char prefix[]=R"({"ids":[)";
    if(line.size()<4096 || line.compare(0,sizeof(prefix)-1,prefix)!=0)return 0;
    ids.clear();
    auto p=line.data()+sizeof(prefix)-1,end=line.data()+line.size();
    while(p<end && ids.size()<size_t(capacity)){
        // A Muse token ID has at most six digits. Fall back to the
        // general JSON parser for every other form, including overflow.
        if(*p<'0'||*p>'9')return 0;
        unsigned id=*p-'0';
        auto next=p+1;
        while(next<end && *next>='0' && *next<='9'){
            if(next-p==6)return 0;
            id=id*10+(*next++-'0');
        }
        if(next==end || (*p=='0' && next-p>1) || id>=unsigned(vocab))return 0;
        ids.push_back(int(id));
        if(*next==']' && end-next>=2 && next[1]==',')return size_t(next+2-line.data());
        if(*next!=',')return 0;
        p=next+1;
    }
    return 0;
}

bool parse_request(const std::string& line,int capacity,int vocab,
                   std::vector<int>& ids,int& tokens,Options* options) {
    using json=nlohmann::json;
    if(line.size()>size_t(capacity)*16+256) return false;
    auto offset=leading_ids(line,capacity,vocab,ids);
    json j;
    if(offset){
        j=json::parse("{"+line.substr(offset),nullptr,false);
        // Keep the JSON library's treatment of duplicate object keys.
        if(!j.is_object() || j.contains("ids"))offset=0;
        else j["ids"]=nullptr;
    }
    if(!offset)j=json::parse(line,nullptr,false);
    if(!j.is_object() || (!options && j.size()!=2) || !j.contains("ids") || !j.contains("max_tokens"))
        return false;
    if(options){
        *options=Options{};
        auto& o=*options;
        o.top_k=std::min(o.top_k,vocab);
        for(auto& [key,v]:j.items()){
            if(key=="ids" || key=="max_tokens")continue;
            if(key=="stream" && v.is_boolean())o.stream=v;
            else if(key=="feedback" && v.is_boolean())o.feedback=v;
            else if(key=="reuse" && v.is_boolean())o.reuse=v;
            else if(key=="image_rows" && v.is_number_unsigned() && v.get<uint64_t>()<=8192)o.image_rows=v;
            else if(key=="temperature" && v.is_number() && v>=0 && v<=2)o.temperature=v;
            else if(key=="top_p" && v.is_number() && v>0 && v<=1)o.top_p=v;
            else if(key=="min_p" && v.is_number() && v>=0 && v<=1)o.min_p=v;
            else if(key=="top_k" && v.is_number_unsigned() && v.get<uint64_t>()<=uint64_t(vocab))o.top_k=v;
            else if(key=="seed" && v.is_number_integer())o.rng.seed(v.get<uint64_t>());
            else return false;
        }
        if(o.feedback && !o.stream)return false;
        if(o.temperature>0 && !j.contains("seed"))o.rng.seed(std::random_device{}());
    }
    auto& input=j.at("ids");
    auto& limit=j.at("max_tokens");
    if((!offset && (!input.is_array() || input.empty())) || !limit.is_number_unsigned() ||
       limit.get<uint64_t>()<1 || capacity<=16 || limit.get<uint64_t>()>uint64_t(capacity-16)) return false;
    tokens=limit.get<int>();
    if((offset?ids.size():input.size())+tokens+16>size_t(capacity)) return false;
    if(!offset){
        ids.clear();
        ids.reserve(input.size());
        for(auto& id:input){
            if(!id.is_number_unsigned() || id.get<uint64_t>()>=uint64_t(vocab)) return false;
            ids.push_back(id.get<int>());
        }
    }
    if(options && options->image_rows){
        // Negative IDs never arrive from the wire. They index normalized BF16
        // rows for prefill only, and cannot match a text-only cache entry.
        int rows=0;
        for(auto& id:ids)if(id==200092)id=-(++rows);
        if(rows!=options->image_rows)return false;
    }
    return true;
}

// Input scores have already been rounded and soft-capped by the target.
int Options::sample(const std::vector<float>& logits){
    const bool sorted=top_p<1 && top_k>0 && top_k<=256 && size_t(top_k)<logits.size();
    std::vector<int> ids(sorted?size_t(top_k):logits.size());
    std::iota(ids.begin(),ids.end(),0);
    auto better=[&](int a,int b){
        return logits[a]==logits[b]?a<b:logits[a]>logits[b];
    };
    if(sorted){
        // Keep only k indices. Candidates arrive in increasing ID order,
        // so an equal logit never displaces the earlier ID at the cutoff.
        std::make_heap(ids.begin(),ids.end(),better);
        auto consider=[&](int i){
            if(logits[i]<=logits[ids.front()])return;
            std::pop_heap(ids.begin(),ids.end(),better);
            ids.back()=i;
            std::push_heap(ids.begin(),ids.end(),better);
        };
        int i=top_k;
#if defined(__SSE2__) || defined(_M_X64)
        // The cutoff never decreases. A whole block below it cannot
        // change the heap. Visit remaining candidates in original order.
        for(;i+16<=int(logits.size());i+=16){
            const auto* p=logits.data()+i;
            auto cut=_mm_set1_ps(logits[ids.front()]);
            auto a=_mm_and_ps(_mm_cmple_ps(_mm_loadu_ps(p),cut),_mm_cmple_ps(_mm_loadu_ps(p+4),cut));
            auto b=_mm_and_ps(_mm_cmple_ps(_mm_loadu_ps(p+8),cut),_mm_cmple_ps(_mm_loadu_ps(p+12),cut));
            if(_mm_movemask_ps(_mm_and_ps(a,b))==15)continue;
            for(int j=0;j<16;j++)consider(i+j);
        }
#endif
        for(;i<int(logits.size());i++)consider(i);
        std::sort_heap(ids.begin(),ids.end(),better);
    }else if(top_k && size_t(top_k)<ids.size()){
        std::nth_element(ids.begin(),ids.begin()+top_k,ids.end(),better);
        ids.resize(top_k);
    }
    double peak=logits[sorted?ids.front():*std::min_element(ids.begin(),ids.end(),better)];
    if(min_p>0){
        double cutoff=peak+temperature*std::log(min_p);
        ids.erase(std::remove_if(ids.begin(),ids.end(),[&](int i){return logits[i]<cutoff;}),ids.end());
    }
    if(top_p<1 && !sorted)std::sort(ids.begin(),ids.end(),better);
    std::vector<double> cdf;
    cdf.reserve(ids.size());
    double total=0;
    for(int i:ids){
        total+=std::exp((logits[i]-peak)/temperature);
        cdf.push_back(total);
    }
    auto end=std::lower_bound(cdf.begin(),cdf.end(),total*top_p);
    double draw=std::uniform_real_distribution<double>(0,*end)(rng);
    return ids[std::upper_bound(cdf.begin(),end,draw)-cdf.begin()];
}
}
