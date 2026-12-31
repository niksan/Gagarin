#include "gguf_tile.hpp"
#include <cstring>
#include <array>
#include <stdexcept>

namespace glimmer::gguf {
namespace {
unsigned u16(const uint8_t* p){return p[0]|(p[1]<<8);}
unsigned u32(const uint8_t* p){return u16(p)|(u16(p+2)<<16);}
struct Tile {
    uint8_t* p;
    // Little-endian bit fields at a byte offset. Fields never overlap.
    void bits(int offset,int bit,unsigned value){
        // A field is at most 16 bits. Avoid a data-dependent loop over
        // bytes, particularly the branch on a zero field.
        auto dst=p+offset+bit/8;
        unsigned x=value<<(bit%8);
        dst[0]|=uint8_t(x);
        if(x>>8)dst[1]|=uint8_t(x>>8);
        if(x>>16)dst[2]|=uint8_t(x>>16);
    }
    // Both layouts keep each field inside a byte. Four columns share
    // a word in the SIMD mask layout, one column per byte.
    void plane(int offset,int width,int lane,int s,int j,unsigned value){
        int group=2*s+j/4,per=8/width;
        p[offset+lane*8*width+4*(group/per)+j%4]|=uint8_t(value<<(width*(group%per)));
    }
    // Eight columns share a word, one per nibble, for PRMT selectors.
    void nibble(int offset,int width,int lane,int s,int j,unsigned value){
        int per=4/width;
        p[offset+lane*8*width+4*(s/per)+j/2]|=uint8_t(value<<(4*(j%2)+width*(s%per)));
    }
    // Sixteen six-bit fields in three words. The last one uses the gaps.
    void six(int offset,int i,unsigned value){
        if(i<15)bits(offset+4*(i/5),6*(i%5),value);
        else for(int k=0;k<3;k++)bits(offset+4*k,30,(value>>(2*k))&3);
    }
};
// Each IQ3_S sign byte contributes two bits to each of four
// output bytes. Four successive steps fill one 32-bit sign word.
constexpr auto sign_pairs=[]{
    std::array<uint32_t,256> table{};
    for(int q=0;q<256;q++)for(int j=0;j<8;j++)
        table[q]|=uint32_t((q>>j)&1)<<(8*(j%4)+j/4);
    return table;
}();
// Pack the eight IQ3_XXS sign selectors of a lane into its 4+2+1
// byte planes. Selector 7 fills the gaps in the first and last planes.
void iq3_xxs(int r,const uint8_t* x,Tile z){
    unsigned scales=0;
    for(int s=0;s<8;s++){
        unsigned a=u32(x+66+4*s);
        scales|=(a>>28)<<(4*s);
        for(int t=0;t<4;t++)
            std::memcpy(z.p+(4*r+t)*16+2*s,x+2+8*s+2*t,2);
    }
    for(int t=0;t<4;t++){
        int lane=4*r+t;
        auto get=[&](int s){return (u32(x+66+4*s)>>(7*t))&127;};
        unsigned a=get(0)|(get(1)<<7)|(get(2)<<14)|(get(3)<<21)|(get(7)<<28);
        unsigned b=get(4)|(get(5)<<7)|(get(6)<<14);
        for(int j=0;j<4;j++)z.p[512+lane*4+j]=uint8_t(a>>(8*j));
        z.p[640+lane*2]=uint8_t(b);
        z.p[641+lane*2]=uint8_t(b>>8);
        z.p[704+lane]=uint8_t((b>>16)|((get(7)>>4)<<5));
    }
    for(int j=0;j<4;j++)z.p[736+4*r+j]=uint8_t(scales>>(8*j));
    std::memcpy(z.p+768+2*r,x,2);
}

// The two low index bytes from adjacent IQ3_S steps are interleaved.
// Collect the ninth bits for all eight steps before writing each plane.
void iq3_s(int r,const uint8_t* x,Tile z){
    for(int t=0;t<4;t++){
        int lane=4*r+t;
        unsigned hi=0;
        for(int s=0;s<8;s+=2){
            auto in=x+2+8*s+2*t;
            auto out=z.p+16*lane+2*s;
            out[0]=in[0];out[1]=in[8];
            out[2]=in[1];out[3]=in[9];
            for(int j=0;j<2;j++){
                unsigned pair=(x[66+s+j]>>(2*t))&3;
                hi|=((pair&1)|((pair&2)<<7))<<(s+j);
            }
        }
        z.p[768+2*lane]=uint8_t(hi);
        z.p[769+2*lane]=uint8_t(hi>>8);
        for(int s=0;s<8;s+=4){
            const auto* signs=x+74+4*s+t;
            uint32_t v=sign_pairs[signs[0]]|(sign_pairs[signs[4]]<<2)
                |(sign_pairs[signs[8]]<<4)|(sign_pairs[signs[12]]<<6);
            auto out=z.p+512+lane*8+4*(s/4);
            for(int j=0;j<4;j++)out[j]=uint8_t(v>>(8*j));
        }
    }
    std::memcpy(z.p+832+4*r,x+106,4);
    std::memcpy(z.p+864+2*r,x,2);
}

// A Q3_K pair contains two columns. Transpose their low/high nibbles
// together, both for the 2-bit codes and for the extra bit plane.
void q3_k(int r,const uint8_t* x,Tile z){
    for(int t=0;t<4;t++){
        int lane=4*r+t;
        for(int j=0;j<4;j++){
            auto q=x+8*t+2*j;
            auto split=[&](int offset,const uint8_t* src){
                auto dst=z.p+offset+j;
                dst[0]=(src[0]&15)|(src[1]<<4);
                dst[4]=(src[0]>>4)|(src[1]&240);
            };
            split(16*lane,q+32);
            split(16*lane+8,q+64);
            split(512+8*lane,q);
        }
    }
    for(int i=0;i<16;i++){
        auto q=x+96;
        unsigned v=(q[i%8]>>(4*(i/8)))&15;
        v|=((q[8+i%4]>>(2*(i/4)))&3)<<4;
        int s=i/2,word=768+8*r+4*(i%2),rest=832+4*r+2*(i%2);
        if(s<5)z.bits(word,6*s,v);
        else if(s<7)z.bits(rest,6*(s-5),v);
        else{z.bits(word,30,v&3);z.bits(rest,12,v>>2);}
    }
    std::memcpy(z.p+864+2*r,x+108,2);
}
template<int type>
void block(int r,const uint8_t* x,Tile z){
    if(type==18)return iq3_xxs(r,x,z);
    if(type==21)return iq3_s(r,x,z);
    if(type==11)return q3_k(r,x,z);
    auto row=[&](int offset,int stride,const uint8_t* src,int bytes){
        std::memcpy(z.p+offset+r*stride,src,bytes);
    };
    // Eight 7-bit fields per lane in planes of 4, 2 and 1 bytes. Fields 0-3
    // fill the word, 4-6 the rest, and the last one uses the 4+3 spare bits.
    auto seven=[&](int offset,int lane,int s,unsigned value){
        if(s<4)z.bits(offset+4*lane,7*s,value);
        else if(s<6)z.bits(offset+128+2*lane,7*(s-4),value);
        else if(s==6){
            z.bits(offset+128+2*lane,14,value&3);
            z.bits(offset+192+lane,0,value>>2);
        }else{
            z.bits(offset+4*lane,28,value&15);
            z.bits(offset+192+lane,5,value>>4);
        }
    };
    for(int s=0;s<8;s++)for(int t=0;t<4;t++){
        int lane=4*r+t,i=4*s+t;
        auto each=[&](auto f){for(int j=0;j<8;j++)f(j);};
        switch(type){
        case 16:{
            auto q=x+2+8*s;
            unsigned a=u32(q+4);
            z.bits(lane*8,8*s,q[t]);
            seven(256,lane,s,(a>>(7*t))&127);
            if(!t)z.bits(480+4*r,4*s,a>>28);
            break;
        }
        case 17:z.bits(lane*16,16*s,u16(x+2+2*i));break;
        case 22:
            z.bits(lane*8,8*s,x[2+i]);
            each([&](int j){z.nibble(256,1,lane,s,j,(x[34+i]>>j)&1);});
            z.bits(512+lane*2,2*s,(x[66+s]>>(2*t))&3);
            break;
        case 19:{
            unsigned h=u16(x+34+2*s);
            z.bits(lane*8,8*s,x[2+i]);
            // Bits 0-15 and 16-23 of each lane are separate planes.
            unsigned v=(h>>(3*t))&7;
            for(int j=0;j<3;j++){
                int k=3*s+j;
                if(k<16)z.bits(256+lane*2,k,(v>>j)&1);
                else z.bits(320+lane,k-16,(v>>j)&1);
            }
            if(!t)z.bits(352+4*r,4*s,h>>12);
            break;
        }
        case 29:
            z.bits(lane*8,8*s,x[i]);
            z.bits(256+lane*4,4*s,(x[32+i/2]>>(4*(i%2)))&15);
            if(t%2==0)z.bits(384+8*r+2*t,3*s,(u16(x+48+2*(i/8))>>(3*((i/2)%4)))&7);
            break;
        case 42:{
            auto q=x+18*(i/8)+2;
            each([&](int j){z.nibble(0,2,lane,s,j,(u16(q+2*(i%8))>>(2*j))&3);});
            if(i%8==0)row(512+2*(i/8),8,q-2,2);
            break;
        }
        case 10:
            each([&](int j){z.plane(0,2,lane,s,j,(x[16+32*(s/4)+8*t+j]>>(2*(s%4)))&3);});
            break;
        case 23:
            // PRMT selectors: four consecutive nibbles in each half word.
            each([&](int j){z.bits(lane*32+4*s,4*j,(x[8+16*s+8*(t%2)+j]>>(4*(t/2)))&15);});
            break;
        case 12:case 13:
            each([&](int j){
                int base=type==12?16:48;
                z.plane(0,4,lane,s,j,(x[base+32*(s/2)+8*t+j]>>(4*(s%2)))&15);
                if(type==13)z.plane(1024,1,lane,s,j,(x[16+8*t+j]>>s)&1);
            });
            break;
        case 14:
            // Each pair of 4-column halves supplies the low nibbles
            // for two steps. The high plane interleaves two-bit fields.
            if(s%4<2)for(int j=0;j<4;j++){
                auto q=x+64*(s/4)+32*(s%2)+8*t+j;
                auto dst=z.p+32*lane+4*s+j;
                dst[0]=(q[0]&15)|(q[4]<<4);
                dst[8]=(q[0]>>4)|(q[4]&240);
                auto h=x+128+32*(s/4)+8*t+j;
                unsigned a=h[0]>>(4*(s%2)),b=h[4]>>(4*(s%2));
                z.p[1024+16*lane+8*(s/4)+4*(s%2)+j]=
                    (a&3)|((b&3)<<2)|((a&12)<<2)|((b&12)<<4);
            }
            break;
        case 8:std::memcpy(z.p+lane*64+8*s,x+34*s+2+8*t,8);break;
        default:throw std::invalid_argument("GGUF tile type");
        }
    }
    auto k_scale=[&](const uint8_t* q,int s,bool min){
        if(s<4)return q[s+4*min]&63;
        return min?(q[s+4]>>4)|((q[s]>>6)<<4):(q[s+4]&15)|((q[s-4]>>6)<<4);
    };
    switch(type){
        case 16:row(512,2,x,2);break;
        case 17:row(512,8,x+66,8);row(576,2,x,2);break;
        case 22:row(576,8,x+74,8);row(640,2,x,2);break;
        case 19:row(384,2,x,2);break;
        case 29:{
            // The FP16 scale is spread over the high nibbles of four words.
            unsigned d=0;
            for(int i=0;i<4;i++)d|=(u16(x+48+2*i)>>12)<<(4*i);
            z.bits(384+8*r,24,d&255);
            z.bits(388+8*r,24,d>>8);
            break;
        }
        case 10:
            // Scales of columns 0-15 and 16-31 of each step are separate words.
            for(int i=0;i<16;i++)z.p[512+16*r+8*(i%2)+i/2]=x[i];
            row(640,4,x+80,4);
            break;
        case 23:
            for(int s=0;s<8;s++){
                unsigned v=((x[4+s/2]>>(4*(s%2)))&15)|(((u16(x+2)>>(2*s))&3)<<4);
                if(s<7)z.bits(1024+8*r+4*(s/5),6*(s%5),v);
                else{z.bits(1024+8*r,30,v&3);z.bits(1028+8*r,12,v>>2);}
            }
            row(1030,8,x,2);
            break;
        case 12:case 13:{
            int base=type==12?1024:1280;
            for(int s=0;s<8;s++){
                z.six(base+16*r,s,k_scale(x+4,s,false));
                z.six(base+16*r,s+8,k_scale(x+4,s,true));
            }
            row(base+12,16,x,4);
            break;
        }
        case 14:row(1536,16,x+192,16);row(1664,2,x+208,2);break;
        case 8:for(int s=0;s<8;s++)row(2048+2*s,16,x+34*s,2);break;
    }
}
// Select the layout once per matrix. Keeping the type constant through
// the row loop also removes the switch inside each packed block.
template<int Type>
void pack(const uint8_t* src,size_t pitch,int rows,int blocks,const int* order,uint8_t* dst){
    constexpr size_t bytes=tile_bytes(Type);
    #pragma omp parallel for schedule(static)
    for(int n=0;n<rows/8;n++)for(int b=0;b<blocks;b++){
        Tile z{dst+(size_t(n/2)*blocks*2+2*b+n%2)*bytes};
        std::memset(z.p,0,bytes);
        for(int r=0;r<8;r++){
            size_t row=order?order[8*n+r]:8*n+r;
            block<Type>(r,src+row*pitch+b*bytes/8,z);
        }
    }
}
}
void pack_tiles(int type,const uint8_t* src,size_t pitch,int rows,int blocks,
                const int* order,uint8_t* dst){
    if(rows%16)throw std::invalid_argument("GGUF tile geometry");
    switch(type){
        case 8:return pack<8>(src,pitch,rows,blocks,order,dst);
        case 10:return pack<10>(src,pitch,rows,blocks,order,dst);
        case 11:return pack<11>(src,pitch,rows,blocks,order,dst);
        case 12:return pack<12>(src,pitch,rows,blocks,order,dst);
        case 13:return pack<13>(src,pitch,rows,blocks,order,dst);
        case 14:return pack<14>(src,pitch,rows,blocks,order,dst);
        case 16:return pack<16>(src,pitch,rows,blocks,order,dst);
        case 17:return pack<17>(src,pitch,rows,blocks,order,dst);
        case 18:return pack<18>(src,pitch,rows,blocks,order,dst);
        case 19:return pack<19>(src,pitch,rows,blocks,order,dst);
        case 21:return pack<21>(src,pitch,rows,blocks,order,dst);
        case 22:return pack<22>(src,pitch,rows,blocks,order,dst);
        case 23:return pack<23>(src,pitch,rows,blocks,order,dst);
        case 29:return pack<29>(src,pitch,rows,blocks,order,dst);
        case 42:return pack<42>(src,pitch,rows,blocks,order,dst);
        default:throw std::invalid_argument("GGUF tile geometry");
    }
}
}
