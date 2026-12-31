// Neuron Workshop byte transformations for C++17 model hosts.
// Supply a SHA-256 implementation with update(const unsigned char*, size_t)
// and finish() returning std::array<unsigned char,32>. See delta.cpp.
// The output must be private until transform returns successfully.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nw {
using byte=unsigned char;
using id=std::array<byte,32>;
using u64=std::uint64_t;
constexpr std::size_t block=1<<20;
constexpr u64 maximum=(u64(1)<<53)-1;

inline void check(bool ok,const char* message){
    if(!ok)throw std::runtime_error(message);
}
inline std::string hex(const id& digest){
    std::string out;
    out.reserve(64);
    constexpr char digits[]="0123456789abcdef";
    for(byte b:digest){out+=digits[b>>4];out+=digits[b&15];}
    return out;
}
inline u64 value(const byte* p,int n){
    u64 result=0;
    for(int i=0;i<n;++i)result=(result<<8)|p[i];
    return result;
}
inline void read(std::istream& f,byte* dest,std::size_t n){
    if(n)f.read(reinterpret_cast<char*>(dest),static_cast<std::streamsize>(n));
    check(f.good(),"Truncated input");
}

struct Result { id revision; id hash; u64 bytes; };

template<class Sha256>
Result transform(std::istream& src,std::istream& patch,u64 patchBytes,std::ostream& dest,
                 const std::string& pin,bool reverse=false){
    check(pin.size()==64 && pin.find_first_not_of("0123456789abcdef")==std::string::npos,
          "Supply a lowercase SHA-256 pin");
    check(patchBytes>=160 && patchBytes<=maximum,"Invalid patch length");
    u64 remain=patchBytes-32;
    Sha256 body,whole,from,to;
    auto take=[&](byte* data,std::size_t n){
        check(n<=remain,"Truncated record");
        read(patch,data,n);
        body.update(data,n);
        whole.update(data,n);
        remain-=n;
    };
    byte header[128]{};
    take(header,sizeof(header));
    check(value(header,8)==0x4e57584645520100ULL&&value(header+120,8)==0,"Invalid header");
    auto first=value(header+(reverse?16:8),8),last=value(header+(reverse?8:16),8);
    const byte *before=header+(reverse?56:24),*after=header+(reverse?24:56);
    check(first<=maximum&&last<=maximum,"Unsupported stream size");
    std::vector<byte> buf(block),mask(block);
    u64 pos=0;
    auto emit=[&](std::size_t n,bool changed){
        auto have=static_cast<std::size_t>(std::min<u64>(n,first>pos?first-pos:0));
        auto keep=static_cast<std::size_t>(std::min<u64>(n,last>pos?last-pos:0));
        read(src,buf.data(),have);
        if(have)from.update(buf.data(),have);
        if(changed){
            for(std::size_t i=0;i<have;++i)buf[i]^=mask[i];
            std::copy(mask.begin()+have,mask.begin()+n,buf.begin()+have);
        }else check(have==n,"Unspecified extension");
        for(auto i=keep;i<n;++i)check(buf[i]==0,"Incorrect padding");
        if(keep){
            to.update(buf.data(),keep);
            dest.write(reinterpret_cast<const char*>(buf.data()),static_cast<std::streamsize>(keep));
            check(dest.good(),"Output write failed");
        }
        pos+=n;
    };
    auto gap=[&](u64 end){
        while(pos<end)emit(static_cast<std::size_t>(std::min<u64>(block,end-pos)),false);
    };
    auto maxSize=std::max(first,last);
    while(remain){
        byte record[12]{};
        take(record,sizeof(record));
        auto at=value(record,8);
        auto length=value(record+8,4);
        check(length>0&&length<=block&&length<=maxSize&&at>=pos&&at<=maxSize-length,"Invalid patch range");
        check(at<=std::min(first,last)||at==pos,"Missing extension data");
        gap(at);
        take(mask.data(),static_cast<std::size_t>(length));
        emit(static_cast<std::size_t>(length),true);
    }
    check(first==last||pos==maxSize,"Truncated resize");
    gap(first);
    id checksum{};
    read(patch,checksum.data(),checksum.size());
    whole.update(checksum.data(),checksum.size());
    check(src.peek()==std::char_traits<char>::eof()&&!src.bad()&&
          patch.peek()==std::char_traits<char>::eof()&&!patch.bad(),"Unexpected data at end of file");
    check(body.finish()==checksum&&hex(whole.finish())==pin,"Patch digest mismatch");
    auto original=from.finish(),output=to.finish();
    check(std::equal(original.begin(),original.end(),before),"Source model mismatch");
    check(std::equal(output.begin(),output.end(),after),"Output model mismatch");
    Result result{{},output,last};
    std::copy(header+88,header+120,result.revision.begin());
    return result;
}
} // namespace nw
