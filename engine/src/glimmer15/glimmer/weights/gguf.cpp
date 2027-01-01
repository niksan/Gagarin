#include "weights.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <set>

namespace glimmer {
using namespace std;
namespace {
void expect(bool ok,const string& what){
    if(!ok)throw runtime_error("Glimmer GGUF: "+what);
}
uint16_t bf16(float f){
    uint32_t u=bit_cast<uint32_t>(f);
    return (u+0x7fff+((u>>16)&1))>>16;
}
float half(const uint8_t* p){
    int h=p[0]|(p[1]<<8),e=(h>>10)&31;
    float m=e?ldexp(float((h&1023)|1024),e-25):ldexp(float(h&1023),-24);
    return h>>15?-m:m;
}
void dequant_q4k(const uint8_t* src,size_t blocks,uint16_t* dst){
    #pragma omp parallel for schedule(static)
    for(size_t b=0;b<blocks;b++){
        auto x=src+144*b,q=x+4;
        float d=half(x),m=half(x+2);
        for(int s=0;s<8;s+=2){
            auto scale=[&](int i){return i<4?q[i]&63:(q[i+4]&15)|((q[i-4]>>6)<<4);};
            auto low=[&](int i){return i<4?q[i+4]&63:(q[i+4]>>4)|((q[i]>>6)<<4);};
            float a=d*scale(s),c=m*low(s),a1=d*scale(s+1),c1=m*low(s+1);
            // Low and high nibbles share a single source byte.
            #pragma omp simd
            for(int j=0;j<32;j++){
                unsigned v=x[16+16*s+j];
                dst[256*b+32*s+j]=bf16(a*(v&15)-c);
                dst[256*b+32*s+32+j]=bf16(a1*(v>>4)-c1);
            }
        }
    }
}
}
void Weights::load_gguf(const filesystem::path& path,bool draft){
    auto file=make_shared<strata::GgufFile>(path.string());
    maps.emplace_back(file,static_cast<const uint8_t*>(nullptr));
    auto arch=file->get("general.architecture");
    expect(arch&&arch->s==(draft?"dflash":"muse-glimmer"),"wrong architecture");
    constexpr int H=6656,I=19968,V=202048;
    auto param=[&](string key,double expected){
        auto v=file->get(arch->s+"."+key);
        expect(v&&v->is_num()&&abs(v->num()-expected)<=1e-6*expected,key);
    };
    param("block_count",draft?5:52);param("embedding_length",H);param("feed_forward_length",I);
    param("attention.head_count",32);param("attention.head_count_kv",draft?8:2);
    param("attention.key_length",128);param("attention.value_length",128);
    param("attention.layer_norm_rms_epsilon",1e-5);
    param("attention.sliding_window",2048);param("rope.freq_base",500000);
    auto pattern=file->get(arch->s+".attention.sliding_window_pattern");
    expect(pattern&&pattern->items.size()==(draft?5u:52u),"sliding window pattern");
    for(size_t i=0;i<pattern->items.size();i++)
        expect(pattern->items[i].u==unsigned(draft||i%4!=3),"sliding window layer");
    if(draft){
        param("block_size",16);param("conv_kernel_size",2);param("conv_group_size",16);
        param("selector_rank",256);param("selector_top_k",16);param("attention.causal",0);
        auto taps=file->get("dflash.target_layers");
        expect(taps&&taps->items.size()==5,"draft taps");
        for(size_t i=0;i<5;i++)expect(taps->items[i].u==2+12*i,"draft tap index");
    }else{
        param("logit_scale",1./sqrt(26.));param("final_logit_softcapping",20);
    }
    const auto size=file->file_size()-file->data_start();
    vector<pair<uint64_t,uint64_t>> spans;
    for(const auto& t:file->tensors()){
        auto bytes=strata::tensor_payload_bytes(t);
        expect(bytes&&t.offset<=size&&bytes<=size-t.offset&&t.offset%32==0,
               "invalid payload: "+t.name);
        spans.emplace_back(t.offset,t.offset+bytes);
    }
    sort(spans.begin(),spans.end());
    for(size_t i=1;i<spans.size();i++)
        expect(spans[i-1].second<=spans[i].first,"overlapping payloads");
    auto find=[&](const string& name,vector<uint64_t> shape)->const strata::TensorInfo&{
        auto t=file->find(name);
        // Some writers always emit four dimensions with trailing unit axes.
        if(t&&t->shape.size()>shape.size())shape.resize(t->shape.size(),1);
        expect(t&&t->shape==shape,"missing or wrong shape: "+name);
        return *t;
    };
    auto mat=[&](string key,string name,int n,int k,bool permute=false){
        const auto& t=find(name+".weight",{uint64_t(k),uint64_t(n)});
        static const set<uint32_t> allowed={8,10,11,12,13,14,16,17,18,19,21,22,23,29,42};
        bool embed=name=="token_embd";
        expect(embed?(t.type==30 || t.type==14 || t.type==8 || t.type==12):allowed.count(t.type)!=0,
               "matrix type: "+name);
        int block,bytes;
        expect(strata::block_geometry(t.type,block,bytes)&&k%256==0,"block: "+name);
        if(embed && t.type==12){
            // Keep the original Q4_K rows for CUDA lookup. The scale and
            // minimum are the only floating-point fields of each block.
            // Finite FP16 factors cannot overflow a Q4_K decode in FP32.
            expect(block==256&&bytes==144,"Q4_K token embedding layout");
            const auto* src=file->tensor_data(t);
            int bad=0;
            #pragma omp parallel for reduction(|:bad) schedule(static)
            for(int i=0;i<n*(k/256);i++){
                const auto* p=src+size_t(i)*144;
                bad|=(p[1]&0x7c)==0x7c || (p[3]&0x7c)==0x7c;
            }
            expect(!bad,"invalid quantized token embeddings");
        }else if(embed && t.type!=30){
            // Preserve the model's own token table. Only this table enters
            // the existing BF16 lookup path. All projections stay quantized.
            const auto type=static_cast<strata::quant::Type>(t.type);
            const auto* src=file->tensor_data(t);
            const size_t stride=size_t(k/block)*bytes;
            auto data=shared_ptr<uint16_t[]>(new uint16_t[size_t(n)*k]);
            int bad=0;
            #pragma omp parallel reduction(|:bad)
            {
                vector<float> row(k);
                #pragma omp for schedule(static)
                for(int i=0;i<n;++i){
                    if(!strata::quant::dequant_row(type,src+size_t(i)*stride,row.data(),k)){
                        bad=1;continue;
                    }
                    for(int j=0;j<k;++j){
                        if(!isfinite(row[j]))bad=1;
                        data[size_t(i)*k+j]=bf16(row[j]);
                    }
                }
            }
            expect(!bad,"invalid quantized token embeddings");
            maps.emplace_back(data,reinterpret_cast<const uint8_t*>(data.get()));
            linear[key]={n,k,maps.back().get(),nullptr,nullptr,30,512,false};
            return;
        }
        linear[key]={n,k,file->tensor_data(t),nullptr,nullptr,int(t.type),bytes*(256/block),permute};
    };
    // Small dense draft projections use the existing BF16 selector and convolution kernels.
    auto aux=[&](string key,string name,uint64_t n,uint64_t k){
        const auto& t=find(name+".weight",{k,n});
        // Later DFlash GGUFs store these 13 projections directly in BF16.
        // The GGUF mapping is retained by Weights for the lifetime of the view.
        if(t.type==30){
            const auto* src=file->tensor_data(t);
            int bad=0;
            #pragma omp parallel for reduction(|:bad) schedule(static)
            for(size_t i=0;i<n*k;i++){
                uint16_t bits;
                memcpy(&bits,src+2*i,sizeof(bits));
                bad|=(bits&0x7f80)==0x7f80;
            }
            expect(!bad,"nonfinite draft projection: "+name);
            tensors[key]={src,n*k*2,{n,k},"BF16"};
            return;
        }
        expect(t.type==12,"expected Q4_K or BF16: "+name);
        auto data=shared_ptr<uint16_t[]>(new uint16_t[n*k]);
        dequant_q4k(file->tensor_data(t),n*k/256,data.get());
        maps.emplace_back(data,reinterpret_cast<const uint8_t*>(data.get()));
        tensors[key]={maps.back().get(),n*k*2,{n,k},"BF16"};
    };
    auto gain=[&](string key,string name,vector<uint64_t> shape,bool shifted=false){
        const auto& t=find(name,shape);
        expect(t.type==0,"expected F32: "+name);
        auto p=reinterpret_cast<const float*>(file->tensor_data(t));
        auto data=shared_ptr<uint16_t[]>(new uint16_t[t.elements()]);
        for(size_t i=0;i<t.elements();i++){
            expect(isfinite(p[i]),"nonfinite gain: "+name);
            data[i]=bf16(p[i]-(shifted?1.f:0.f));
        }
        maps.emplace_back(data,reinterpret_cast<const uint8_t*>(data.get()));
        tensors[key]={maps.back().get(),t.elements()*2,{shape.rbegin(),shape.rend()},"BF16"};
    };
    const string base=draft?"":"model.language_model.";
    gain(base+"norm.weight","output_norm.weight",{H});
    if(draft){
        gain("hidden_norm.weight","enc.output_norm.weight",{H});
        mat("fc","fc",H,5*H);
        aux("candidate_selector.hidden_projection.weight","selector_hidden",256,H);
        aux("candidate_selector.predecessor_codebook","selector_predecessor",V,256);
        aux("candidate_selector.successor_codebook","selector_successor",V,256);
    }else{
        mat(base+"embed_tokens","token_embd",V,H);
        mat("lm_head","output",V,H);
    }
    for(int i=0;i<(draft?5:52);i++){
        string a=base+"layers."+to_string(i)+".",b="blk."+to_string(i)+".";
        // Target GGUF has interleaved RoPE pairs. The draft already uses split halves.
        mat(a+"self_attn.q_proj",b+"attn_q",4096,H,!draft);
        mat(a+"self_attn.k_proj",b+"attn_k",draft?1024:256,H,!draft);
        mat(a+"self_attn.v_proj",b+"attn_v",draft?1024:256,H);
        mat(a+"self_attn.o_proj",b+"attn_output",H,4096);
        mat(a+"mlp.gate_proj",b+"ffn_gate",I,H);
        mat(a+"mlp.up_proj",b+"ffn_up",I,H);
        mat(a+"mlp.down_proj",b+"ffn_down",H,I);
        gain(a+"input_layernorm.weight",b+"attn_norm.weight",{H},!draft);
        gain(a+"post_attention_layernorm.weight",b+(draft?"ffn_norm.weight":"post_attention_norm.weight"),{H},!draft);
        if(draft){
            for(string p:{"q","k"})gain(a+"self_attn."+p+"_norm.weight",b+"attn_"+p+"_norm.weight",{128});
            for(string p:{"attn","ffn"}){
                string c=a+(p=="attn"?"attention_conv":"mlp_conv");
                aux(c+".kernel_projection.weight",b+p+"_conv_proj",1664,H);
                gain(c+".base_kernel",b+p+"_conv_base",{H,2,2});
            }
        }else{
            mat(a+"self_attn.gate_proj",b+"attn_gate",4096,H);
            gain(a+"pre_feedforward_layernorm.weight",b+"ffn_norm.weight",{H},true);
            gain(a+"post_feedforward_layernorm.weight",b+"post_ffw_norm.weight",{H},true);
            // The fixed target kernel applies these two scalars itself.
            for(string p:{"q","k"}){
                const auto& t=find(b+"attn_"+p+"_norm.weight",{128});
                expect(t.type==0,"expected F32: "+t.name);
                auto f=reinterpret_cast<const float*>(file->tensor_data(t));
                for(int j=0;j<128;j++)expect(abs(f[j]-(p=="q"?3.87f:1.f))<1e-5f,t.name);
            }
        }
    }
}
} // namespace glimmer
