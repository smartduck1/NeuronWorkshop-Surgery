// cl /nologo /EHsc /std:c++17 /O2 delta.cpp bcrypt.lib
// c++ -std=c++17 -O2 delta.cpp -lcrypto -o delta
// delta apply|reverse SOURCE PATCH OUTPUT PATCH_SHA256
#include "delta.hpp"
#include <filesystem>
#include <fstream>
#include <random>
#include <iostream>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/evp.h>
#endif

namespace fs=std::filesystem;
using nw::check;
class Sha256 {
#ifdef _WIN32
    BCRYPT_ALG_HANDLE alg=nullptr;
    BCRYPT_HASH_HANDLE ctx=nullptr;
public:
    Sha256(){
        check(BCryptOpenAlgorithmProvider(&alg,BCRYPT_SHA256_ALGORITHM,nullptr,0)>=0,"No SHA-256 provider");
        if(BCryptCreateHash(alg,&ctx,nullptr,0,nullptr,0,0)<0){
            BCryptCloseAlgorithmProvider(alg,0);
            throw std::runtime_error("SHA-256 initialization failed");
        }
    }
    ~Sha256(){BCryptDestroyHash(ctx);BCryptCloseAlgorithmProvider(alg,0);}
    void update(const nw::byte* p,std::size_t n){
        check(n<=nw::block&&BCryptHashData(ctx,const_cast<PUCHAR>(p),static_cast<ULONG>(n),0)>=0,
              "SHA-256 update failed");
    }
    nw::id finish(){
        nw::id sum{};
        check(BCryptFinishHash(ctx,sum.data(),32,0)>=0,"SHA-256 failed");
        return sum;
    }
#else
    EVP_MD_CTX* ctx;
public:
    Sha256():ctx(EVP_MD_CTX_new()){
        if(!ctx||EVP_DigestInit_ex(ctx,EVP_sha256(),nullptr)!=1){
            EVP_MD_CTX_free(ctx);
            throw std::runtime_error("No SHA-256 provider");
        }
    }
    ~Sha256(){EVP_MD_CTX_free(ctx);}
    void update(const nw::byte* p,std::size_t n){
        check(EVP_DigestUpdate(ctx,p,n)==1,"SHA-256 update failed");
    }
    nw::id finish(){
        nw::id sum{};
        unsigned int n=0;
        check(EVP_DigestFinal_ex(ctx,sum.data(),&n)==1&&n==32,"SHA-256 failed");
        return sum;
    }
#endif
    Sha256(const Sha256&)=delete;
    Sha256& operator=(const Sha256&)=delete;
};

struct Temp {
    fs::path dir,file;
    explicit Temp(const fs::path& parent){
        std::random_device random;
        for(int i=0;i<30;++i){
            dir=parent/(".nw-"+std::to_string(random())+"-"+std::to_string(random()));
            if(fs::create_directory(dir)){
                file=dir/"work";
                return;
            }
        }
        throw std::runtime_error("Could not reserve output");
    }
    ~Temp(){
        std::error_code ec;
        fs::remove(file,ec);
        fs::remove(dir,ec);
    }
};

static nw::id stored(const fs::path& path){
    std::ifstream f(path,std::ios::binary);
    check(f.is_open(),"Cannot check output");
    Sha256 hash;
    std::vector<nw::byte> data(nw::block);
    while(f){
        f.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(data.size()));
        if(f.gcount()>0)hash.update(data.data(),static_cast<std::size_t>(f.gcount()));
    }
    check(f.eof()&&!f.bad(),"Disk verification failed");
    return hash.finish();
}

#ifdef _WIN32
int wmain(int argc,wchar_t** argv){
#else
int main(int argc,char** argv){
#endif
    try{
        check(argc==6,"Usage: delta apply|reverse SOURCE PATCH OUTPUT PATCH_SHA256");
        fs::path action=argv[1],source=argv[2],patch=argv[3],dest=argv[4];
        bool reverse=action=="reverse";
        check(reverse||action=="apply","Expected apply or reverse");
        check(fs::is_regular_file(fs::symlink_status(source))&&fs::is_regular_file(fs::symlink_status(patch)),
              "Choose regular files as inputs");
        check(!fs::exists(fs::symlink_status(dest)),"Existing destination");
        Temp temp(dest.parent_path());
        std::ifstream in(source,std::ios::binary),bytes(patch,std::ios::binary);
        std::ofstream work(temp.file,std::ios::binary);
        check(in&&bytes&&work,"Cannot open delivery files");
        auto result=nw::transform<Sha256>(in,bytes,fs::file_size(patch),work,fs::path(argv[5]).string(),reverse);
        work.close();
        check(!work.fail()&&stored(temp.file)==result.hash,"Stored model mismatch");
        std::error_code ec;
        fs::create_hard_link(temp.file,dest,ec);
        if(ec)check(fs::copy_file(temp.file,dest,fs::copy_options::none),"Cannot create new output file");
        std::cout<<nw::hex(result.hash)<<"\n";
        return 0;
    }catch(const std::exception& e){
        std::cerr<<e.what()<<"\n";
        return 2;
    }
}
