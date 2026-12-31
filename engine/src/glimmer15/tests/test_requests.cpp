#include "runner/request.hpp"
#include "runner/control.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>
#include <stdexcept>

int main() try {
    // Unaligned final chunks, exact buffer boundaries and every token ID.
    std::vector<int> all_ids;
    std::ostringstream ref;
    for(int i=0;i<202048;i++){
        if(i)ref<<',';
        ref<<i;
        all_ids.push_back(i);
    }
    std::ostringstream wire;
    glimmer::write_ids(wire,nullptr,0);
    if(!wire.str().empty())throw std::runtime_error("empty ID output");
    glimmer::write_ids(wire,all_ids.data(),all_ids.size());
    if(wire.str()!=ref.str())throw std::runtime_error("full ID output");
    for(int n:{1,8,16,1020,1021,1022,1023,1024,1025}){
        std::ostringstream line,expected;
        glimmer::write_ids(line,all_ids.data()+100,n);
        for(int j=0;j<n;j++)expected<<(j?",":"")<<100+j;
        if(line.str()!=expected.str())throw std::runtime_error("ID output chunk");
    }
    std::vector<int> ids;
    int tokens=0;
    auto parse=[&](const char* s){return glimmer::parse_request(s,32,202048,ids,tokens);};
    if(!parse(R"({"ids":[0,202047],"max_tokens":14})") ||
       tokens!=14 || ids!=std::vector<int>{0,202047})
        throw std::runtime_error("valid request");
    for(auto s:{"", "[]", "null", R"({"ids":[0]})",
                R"({"ids":[0,1],"max_tokens":15})", R"({"ids":[],"max_tokens":1})",
                R"({"ids":[202048],"max_tokens":1})", R"({"ids":[-1],"max_tokens":1})",
                R"({"ids":[0],"max_tokens":0})", R"({"ids":[0],"max_tokens":1.25})",
                R"({"ids":[0],"max_tokens":18446744073709551615})"})
        if(parse(s)) throw std::runtime_error("invalid request accepted");
    if(!parse(R"({"ids":[0],"max_tokens":1})") || tokens!=1 || ids.size()!=1)
        throw std::runtime_error("state after invalid input");

    glimmer::Options options;
    if(!glimmer::parse_request(R"({"ids":[1],"max_tokens":3,"temperature":0,"top_k":0,"top_p":1})",
                              32,202048,ids,tokens,&options) ||
       options.temperature!=0 || options.top_k!=0 || options.top_p!=1)
        throw std::runtime_error("explicit greedy settings");
    if(!glimmer::parse_request(R"({"ids":[1],"max_tokens":3})",32,202048,ids,tokens,&options) ||
       options.temperature!=1 || options.top_k!=64 || options.top_p!=0.95 || options.min_p!=0)
        throw std::runtime_error("Muse generation defaults");
    if (!glimmer::parse_request(R"({"ids":[42],"max_tokens":524271})",524288,202048,ids,tokens,&options) ||
        tokens != 524271 ||
        glimmer::parse_request(R"({"ids":[42],"max_tokens":524272})",524288,202048,ids,tokens,&options) ||
        glimmer::parse_request(R"({"ids":[42],"max_tokens":4294967297})",524288,202048,ids,tokens,&options))
        throw std::runtime_error("answer may fill the window up to the speculative reserve");
    for(int capacity:{65536,262144,524288,1048576}){
        const int n=capacity-16384-16;
        std::string input=R"({"ids":[0)";
        for(int i=1;i<n;i++)input+=",0";
        const std::string tail=R"(],"max_tokens":16384})";
        if(!glimmer::parse_request(input+tail,capacity,202048,ids,tokens,&options) ||
           int(ids.size())!=n || tokens!=16384 ||
           glimmer::parse_request(input+",0"+tail,capacity,202048,ids,tokens,&options))
            throw std::runtime_error("long prompt boundary");
    }
    if(!glimmer::parse_request(R"({"ids":[3,200092,200092],"image_rows":2,"max_tokens":1})",
                               32,202048,ids,tokens,&options) || ids!=std::vector<int>{3,-1,-2})
        throw std::runtime_error("image row indexing");
    for(auto rows:{"2","0.5","-1","8193"})
        if(glimmer::parse_request(std::string(R"({"ids":[200092],"max_tokens":1,"image_rows":)")+rows+"}",
                                  32,202048,ids,tokens,&options))
            throw std::runtime_error("invalid image rows accepted");
    auto opts=[&](std::string fields){
        return glimmer::parse_request(R"({"ids":[1],"max_tokens":1,)"+fields+"}",32,4,ids,tokens,&options);
    };
    for(auto s:{R"("stream":1)", R"("feedback":true)", R"("temperature":-1)",
                R"("top_k":5)", R"("top_k":-1)", R"("seed":2.5)", R"("min_p":1.1)",
                R"("reuse":0)", R"("top_p":0)", R"("unknown":false)"}){
        if(opts(s))throw std::runtime_error("invalid option accepted");
    }
    if(!opts(R"("stream":true,"feedback":true,"reuse":false,"temperature":1,"seed":-1,"top_k":1)")
       || !options.feedback || options.reuse || options.sample({1,2,5,4})!=2)
        throw std::runtime_error("stream or top-k");
    for(auto s:{R"("temperature":1,"min_p":0.9)",R"("temperature":1,"top_p":0.1)"}) {
        if(!opts(s)||options.top_k!=4||options.stream||!options.reuse)
            throw std::runtime_error("options reset");
        for(int i=0;i<32;i++)
            if(options.sample({1,2,5,4})!=2)throw std::runtime_error("sample filter");
    }

    // The CUDA frontend writes a compact leading array. Validate it as
    // strictly as arbitrary JSON, even when it contains thousands of IDs.
    std::string packed=R"({"ids":[0)";
    for(int i=1;i<4096;i++)packed+=",12345";
    auto request=[&](std::string tail){
        return glimmer::parse_request(packed+tail,8192,202048,ids,tokens,&options);
    };
    if(!request(R"(,200092],"max_tokens":3,"image_rows":1,"temperature":0})") ||
       ids.size()!=4097 || ids.front()!=0 || ids[4095]!=12345 || ids.back()!=-1 || options.temperature!=0)
        throw std::runtime_error("long request with image");
    for(std::string bad:{"","-0","-1","1.0","1e0","+1","01","null","[5]","202048","4294967296"})
        if(request(","+bad+R"(],"max_tokens":3})"))
            throw std::runtime_error("invalid packed ID accepted");
    if(request(R"(],"max_tokens":3,"temperature":7})") ||
       request(R"(],"max_tokens":1,"ids":[]})") ||
       !request(R"(, 45 ], "max_tokens":1})") || ids.back()!=45 ||
       !request(R"(],"max_tokens":1,"ids":[42]})") || ids!=std::vector<int>{42})
        throw std::runtime_error("JSON fallback");
    if(!request(R"(,99999,100000,202047],"max_tokens":3})") ||
       ids[4096]!=99999 || ids[4097]!=100000 || ids.back()!=202047 ||
       request(R"(,1000000],"max_tokens":1})"))
        throw std::runtime_error("decimal ID boundaries");
    // Ties at the top-k boundary must favour smaller IDs. Check the
    // sorted CDF against a full sort with the same draws.
    std::vector<float> logits(4096);
    for(int i=0;i<4096;i++)logits[i]=(i*37%43)*0.1f;
    for(int k:{1,2,16,64,127,255,256,257}){
        glimmer::Options sample,reference;
        sample.top_k=k;
        reference.top_k=0;
        auto limited=logits;
        std::vector<int> order;
        for(int i=0;i<int(logits.size());i++)order.push_back(i);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[a]>logits[b];});
        for(int i=k;i<int(order.size());i++)limited[order[i]]=-1e9f;
        for(int n=0;n<16;n++)
            if(sample.sample(logits)!=reference.sample(limited))
                throw std::runtime_error("top-k order");
    }

    // A block that fails the cutoff at its last lane and a partial tail.
    for(int k:{1,17,64,256})for(int tail=0;tail<16;tail++){
        std::vector<float> scores(k+64+tail,-30);
        for(int i=0;i<k;i++)scores[i]=float(i%7);
        scores[k+15]=10;
        scores.back()=11;
        glimmer::Options fast,ref_sample;
        fast.top_k=k;
        ref_sample.top_k=0;
        auto limited=scores;
        std::vector<int> order;
        for(int i=0;i<int(scores.size());i++)order.push_back(i);
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return scores[a]>scores[b];});
        for(int i=k;i<int(order.size());i++)limited[order[i]]=-1e9f;
        for(int step=0;step<64;step++)
            if(fast.sample(scores)!=ref_sample.sample(limited))
                throw std::runtime_error("top-k block and tail");
        if(fast.rng!=ref_sample.rng)throw std::runtime_error("top-k RNG state");
    }

    glimmer::Control v;
    v.load("","0.25","51:51");
    if(v.first!=51 || v.last!=51 || v.scale!=0.25f || !v.directions.empty())
        throw std::runtime_error("control settings");
    for(auto range:{"0:1","51:52","2:1","1","1:1:1","1:"}){
        try { v.load("","1",range); }
        catch(const std::runtime_error&) { continue; }
        throw std::runtime_error("invalid layer range accepted");
    }
    std::cout<<"request tests passed\n";
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
