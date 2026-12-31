#include "glimmer/weights/gguf_tile.hpp"
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

// Deterministic output from the original scalar packer for every supported
// type. Exercise unaligned input pitches, alternating tiles and RoPE order.
int main(){
    struct Case {int type; uint64_t expected;};
    constexpr Case cases[] = {
        {8,0xa50b134b94075114ull},
        {10,0x7324b4e12b3a1f30ull},
        {11,0xda9127efcbdbc715ull},
        {12,0x61fac4cb8a860a26ull},
        {13,0xb47a78cb4c302778ull},
        {14,0x5caea5d614415d83ull},
        {16,0x4a7fa4f91ebb4a06ull},
        {17,0x3ebe7cf1a148a1adull},
        {18,0x905cf68d40046fb4ull},
        {19,0x310b46ff091e62d9ull},
        {21,0xf352bd70b8ac88daull},
        {22,0xf2b9cb2001773c11ull},
        {23,0x81ac6104c169d09dull},
        {29,0x866968fa67a90b29ull},
        {42,0x87430e999d9ebfe4ull},
    };
    // Every IQ3_S sign byte, every step and lane. Reconstruct the
    // individual bit planes independently of the lookup table.
    for(int q=0;q<256;q++){
        uint8_t src[16*210]{},dst[16*210];
        for(int i=0;i<192;i++)src[i]=uint8_t(q+37*i);
        for(int i=0;i<32;i++)src[74+i]=uint8_t(q+i);
        glimmer::gguf::pack_tiles(21,src,110,16,1,nullptr,dst);
        for(int s=0;s<8;s++)for(int t=0;t<4;t++)for(int j=0;j<2;j++){
            int low=dst[16*t+4*(s/2)+2*j+s%2];
            int high=(dst[768+2*t+j]>>s)&1;
            if(low!=src[2+8*s+2*t+j] || high!=((src[66+s]>>(2*t+j))&1)){
                std::fprintf(stderr,"IQ3_S index mismatch\n");
                return 1;
            }
        }
        for(int s=0;s<8;s++)for(int t=0;t<4;t++)for(int j=0;j<8;j++){
            int index=512+8*t+4*(s/4)+j%4;
            int bit=2*(s%4)+j/4;
            if(((dst[index]>>bit)&1)!=((src[74+4*s+t]>>j)&1)){
                std::fprintf(stderr,"IQ3_S sign plane mismatch\n");
                return 1;
            }
        }
        // Check the 7-bit IQ3_XXS selectors, including the two that
        // straddle the ends of the packed words.
        glimmer::gguf::pack_tiles(18,src,98,16,1,nullptr,dst);
        for(int t=0;t<4;t++){
            auto read=[&](int pos,int n){
                unsigned word=0;
                for(int i=0;i<n;i++)word|=unsigned(dst[pos+i])<<(8*i);
                return word;
            };
            unsigned a=read(512+4*t,4),b=read(640+2*t,2),c=read(704+t,1);
            unsigned selectors[]={a,a>>7,a>>14,a>>21,b,b>>7,(b>>14)|(c<<2),(a>>28)|((c>>5)<<4)};
            for(int s=0;s<8;s++)for(int j=0;j<7;j++){
                int bit=7*t+j;
                if(((selectors[s]>>j)&1)!=((src[66+4*s+bit/8]>>(bit%8))&1)){
                    std::fprintf(stderr,"IQ3_XXS selector mismatch\n");
                    return 1;
                }
            }
        }
        glimmer::gguf::pack_tiles(11,src,110,16,1,nullptr,dst);
        for(int s=0;s<8;s++)for(int t=0;t<4;t++)for(int j=0;j<8;j++){
            int low=dst[16*t+4*(s/2)+j/2]>>(4*(j%2)+2*(s%2));
            int high=dst[512+8*t+4*(s/4)+j/2]>>(4*(j%2)+s%4);
            int col=8*t+j;
            if((low&3)!=((src[32+32*(s/4)+col]>>(2*(s%4)))&3) || (high&1)!=((src[col]>>s)&1)){
                std::fprintf(stderr,"Q3_K code mismatch\n");
                return 1;
            }
        }
        glimmer::gguf::pack_tiles(14,src,210,16,1,nullptr,dst);
        for(int s=0;s<8;s++)for(int t=0;t<4;t++)for(int j=0;j<8;j++){
            int low=dst[32*t+4*s+j%4]>>(4*(j/4));
            int high=dst[1024+16*t+4*(s/2)+j%4]>>(4*(s%2)+2*(j/4));
            int col=8*t+j;
            if((low&15)!=((src[64*(s/4)+32*(s%2)+col]>>(4*((s/2)%2)))&15) ||
               (high&3)!=((src[128+32*(s/4)+col]>>(2*(s%4)))&3)){
                std::fprintf(stderr,"Q6_K code mismatch\n");
                return 1;
            }
        }
    }
    constexpr int rows=128,blocks=7;
    int order[rows];
    for(int r=0;r<rows;r++)order[r]=r%64*2+r/64;
    std::mt19937 rng(777);
    for(auto [type,expected]:cases){
        size_t bytes=glimmer::gguf::tile_bytes(type),pitch=blocks*bytes/8+17;
        std::vector<uint8_t> in(rows*pitch),out(rows*blocks*bytes/8);
        for(auto& c:in)c=uint8_t(rng());
        glimmer::gguf::pack_tiles(type,in.data(),pitch,rows,blocks,order,out.data());
        uint64_t hash=14695981039346656037ull;
        for(uint8_t c:out)hash=(hash^c)*1099511628211ull;
        if(hash!=expected){
            std::fprintf(stderr,"GGUF type %d changed its packed byte layout\n",type);
            return 1;
        }
    }
}
