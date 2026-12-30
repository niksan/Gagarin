// Compare the packed lookup with the original CPU dequantize -> BF16 ->
// CUDA lookup path, including the draft, vision sentinels and graph replay.
#include "glimmer/kernels/embedding.cuh"
#include "glimmer/runtime/graph.cuh"
#include "strata/quant/dequant.hpp"
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using namespace glimmer;
using embedding::B;
using embedding::H;

static void check(cudaError_t e){
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
int main() try {
    constexpr int vocab=37,offset=2,stride=H/256*144;
    std::mt19937 rng(37);
    std::vector<uint8_t> table(vocab*stride);
    for(auto& c:table)c=uint8_t(rng());
    for(size_t i=0;i<table.size();i+=144){
        // Keep both FP16 factors finite, including subnormal values.
        for(int j:{1,3})if((table[i+j]&0x7c)==0x7c)table[i+j]^=4;
    }
    std::vector<float> row(H);
    std::vector<B> dense(vocab*H);
    for(int i=0;i<vocab;i++){
        if(!strata::quant::dequant_row(strata::quant::Type::Q4_K,table.data()+i*stride,row.data(),H))
            throw std::runtime_error("missing reference Q4_K decoder");
        for(int j=0;j<H;j++)dense[i*H+j]=B(row[j]);
    }
    std::vector<int> input(512+offset);
    for(auto& token:input)token=int(rng()%vocab);
    input[offset]=vocab-1;
    input[offset+1]=-1;
    input[offset+2]=vocab;
    input[offset+3]=0;
    int *ids,*pos;
    uint8_t* codes;
    B *expanded,*out;
    check(cudaMalloc(&ids,input.size()*sizeof(int)));
    check(cudaMalloc(&pos,sizeof(int)));
    check(cudaMalloc(&codes,table.size()));
    check(cudaMalloc(&expanded,dense.size()*sizeof(B)));
    check(cudaMalloc(&out,512*H*sizeof(B)));
    check(cudaMemcpy(ids,input.data(),input.size()*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(pos,&offset,sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemcpy(codes,table.data(),table.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(expanded,dense.data(),dense.size()*sizeof(B),cudaMemcpyHostToDevice));
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(int count:{1,16,64,128,256,512})for(bool raw:{false,true}){
        auto run=[&](linear::Weight weight){
            Graph graph;
            check(graph.capture(stream,[&](cudaStream_t st){
                embedding::launch(weight,ids,out,pos,count,st,raw);
                return cudaGetLastError();
            }));
            std::vector<uint16_t> result(count*H);
            check(cudaMemsetAsync(out,0xa5,result.size()*sizeof(B),stream));
            check(graph.replay(stream));
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy(result.data(),out,result.size()*sizeof(B),cudaMemcpyDeviceToHost));
            return result;
        };
        auto ref=run({{vocab,H,0,30},reinterpret_cast<uint8_t*>(expanded),nullptr});
        auto got=run({{vocab,H,0,12},codes,nullptr});
        if(got!=ref)throw std::runtime_error("packed Q4_K lookup differs from BF16 reference");
        if(count>1)for(int j=H;j<3*H;j++)if(got[j]!=0xa5a5)
            throw std::runtime_error("invalid token overwrote embedding");
    }
    check(cudaStreamDestroy(stream));
    for(void* p:std::vector<void*>{ids,pos,codes,expanded,out})check(cudaFree(p));
    std::puts("Packed Q4_K embeddings match BF16 for target and draft");
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
