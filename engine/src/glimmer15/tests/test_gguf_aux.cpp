// Optional CPU check using a Muse draft with Q4_K or BF16 auxiliary tensors. Build with glimmer_weights
// and ../../include on the include path. Pass the draft GGUF as argv[1].
#include "glimmer/weights/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/quant/dequant.hpp"
#include <bit>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv)try{
    if(argc!=2)return 2;
    glimmer::Weights draft(argv[1],true);
    strata::GgufFile file(argv[1]);
    size_t values=0;
    auto check=[&](const std::string& source,const std::string& target){
        auto tensor=file.find(source+".weight");
        const auto& bf=draft.at(target);
        if(!tensor||(tensor->type!=12&&tensor->type!=30)||bf.dtype!="BF16"||bf.bytes!=2*tensor->elements())
            throw std::runtime_error("invalid auxiliary projection");
        auto data=file.tensor_data(*tensor);
        if(tensor->type==30){
            if(std::memcmp(data,bf.data,bf.bytes)!=0)
                throw std::runtime_error("native BF16 mismatch in "+source);
            values+=tensor->elements();
            return;
        }
        for(size_t b=0;b<tensor->elements()/256;b++){
            float row[256];
            if(!strata::quant::dequant_row(strata::quant::Type::Q4_K,data+144*b,row,256))
                throw std::runtime_error("missing reference Q4_K decoder");
            for(size_t j=0;j<256;j++){
                auto bits=std::bit_cast<uint32_t>(row[j]);
                uint16_t expected=(bits+0x7fff+((bits>>16)&1))>>16,value;
                std::memcpy(&value,bf.data+2*(256*b+j),2);
                if(value!=expected)throw std::runtime_error("BF16 mismatch in "+source);
                values++;
            }
        }
    };
    check("selector_hidden","candidate_selector.hidden_projection.weight");
    check("selector_predecessor","candidate_selector.predecessor_codebook");
    check("selector_successor","candidate_selector.successor_codebook");
    for(int i=0;i<5;i++)for(std::string p:{"attn","ffn"})
        check("blk."+std::to_string(i)+"."+p+"_conv_proj","layers."+std::to_string(i)+
              (p=="attn"?".attention_conv":".mlp_conv")+".kernel_projection.weight");
    std::cout<<"Auxiliary BF16 values checked: "<<values<<"\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
