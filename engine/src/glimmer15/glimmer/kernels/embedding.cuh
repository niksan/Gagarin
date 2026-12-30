#pragma once
#include "linear.cuh"

namespace glimmer::embedding {
using B=linear::bf;
constexpr int H=6656;

// Packed Q4_K token_embd lookup adapted from Tundra SM86 0d8242025
// (Alexey Fateev, MIT). A warp reads one 32-value group. Preserve the
// existing BF16 rounding *before* target RMSNorm and for raw draft rows.
__device__ __forceinline__ B q4k(const uint8_t* row,int col){
    const auto* block=row+(col/256)*144;
    const auto* scales=block+4;
    int group=col/32%8;
    unsigned dm=*reinterpret_cast<const unsigned*>(block);
    float d=__half2float(__ushort_as_half(dm&65535));
    float low=__half2float(__ushort_as_half(dm>>16));
    int scale=group<4 ? scales[group]&63 : (scales[group+4]&15)|((scales[group-4]>>6)<<4);
    int bias=group<4 ? scales[group+4]&63 : (scales[group+4]>>4)|((scales[group]>>6)<<4);
    int q=(block[16+32*(group/2)+col%32]>>(4*(group%2)))&15;
    return B(__fsub_rn(__fmul_rn(d*scale,float(q)),low*bias));
}

template<bool Q4K>
__global__ void lookup(linear::Weight w,const int* ids,B* out,const int* pos,bool raw){
    int r=blockIdx.x,token=ids[(pos?*pos:0)+r];
    if(unsigned(token)>=unsigned(w.l.n))return;
    float sum=0;
    B v[13];
    #pragma unroll
    for(int j=0;j<13;++j){
        int col=j*512+threadIdx.x;
        if constexpr(Q4K)v[j]=q4k(w.codes+size_t(token)*(H/256*144),col);
        else if(w.l.ggml==30)v[j]=reinterpret_cast<const B*>(w.codes)[token*H+col];
        else{
            auto h=w.meta[w.l.param(token,col)];
            int q=(w.codes[w.l.code(token,col)]>>((col&1)*4))&15;
            v[j]=B((q+__half2float(__ushort_as_half(h.offset)))*__half2float(__ushort_as_half(h.scale)));
        }
        sum+=float(v[j])*float(v[j]);
    }
    if(raw){
        for(int j=0;j<13;j++)out[r*H+512*j+threadIdx.x]=v[j];
        return;
    }
    __shared__ float tmp[16];
    for(int k=16;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    if(!(threadIdx.x%32))tmp[threadIdx.x/32]=sum;
    __syncthreads();
    sum=tmp[threadIdx.x%16];
    for(int k=8;k;k/=2)sum+=__shfl_xor_sync(~0u,sum,k);
    float inv=1.f/sqrtf(sum/H+1e-5f);
    #pragma unroll
    for(int j=0;j<13;++j)out[r*H+512*j+threadIdx.x]=B(float(v[j])*inv);
}

inline void launch(linear::Weight w,const int* ids,B* out,const int* pos,
                   int rows,cudaStream_t stream,bool raw=false){
    if(w.l.ggml==12)lookup<true><<<rows,512,0,stream>>>(w,ids,out,pos,raw);
    else lookup<false><<<rows,512,0,stream>>>(w,ids,out,pos,raw);
}
} // namespace glimmer::embedding
