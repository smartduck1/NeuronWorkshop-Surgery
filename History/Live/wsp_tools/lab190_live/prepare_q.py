"""Extra instrumentation for a private Chain Trace source tree. No live launcher changes."""

from pathlib import Path
import shutil, sys, hashlib, difflib
from prepare_ink import sub

config = r"""
        std::ifstream spec("edit.cfg"); std::string fingerprint,spare;
        int collect=0;
        if (!(spec>>fingerprint>>collect) || (spec>>spare) || fingerprint.size()!=64 ||
             fingerprint.find_first_not_of("0123456789abcdef")!=std::string::npos || collect<0 || collect>1)
            fail("surgery fingerprint");
        static std::string prev;
        if(prev!=fingerprint) {
            std::ifstream input("edit.bin",std::ios::binary);
            auto readint=[&]() {
                int a;
                if (!input.read((char*)&a,sizeof(a)))fail("bad edit header");
                return a;
            };
            int num=readint();
            if(num<1||num>24)fail("bad block count");
            int last=-1;
            for(int block=0;block<num;++block) {
                int k=readint();
                if(k<0||k>=24||k<=last)fail("invalid index");
                auto& target=other.coda_[k];
                if(mask[3*(k/2)+k%2]!='1')fail("inactive block");
                last=k;
                auto copy=[&](float* dst,int n,float scale) {
                    std::vector<uint16_t> bf(n);
                    std::vector<float> data(n);
                    if(!input.read((char*)bf.data(),2*n))fail("bad payload");
                    for(int u=0;u<n;++u) {
                        uint32_t val=static_cast<uint32_t>(bf[u])<<16;
                        std::memcpy(&data[u],&val,sizeof(float));
                        data[u]*=scale;
                        if(!std::isfinite(data[u]))fail("nonfinite");
                    }
                    if(cudaMemcpy(dst,data.data(),data.size()*4,cudaMemcpyHostToDevice)!=cudaSuccess)fail("cuda edit");
                };
                copy(target.a,target.in*target.rank,1.0f);
                copy(target.b,target.out*target.rank,kLoraScale);
            }
            int expected=0;
            for(int k=0;k<24;k++)expected+=mask[3*(k/2)+k%2]=='1';
            if(num!=expected||input.peek()!=std::char_traits<char>::eof())fail("incomplete edit");
            prev=fingerprint;
            prior_mask=mask;
        }
        if(prior_mask!=mask)fail("edit mask drift");
        observe_live=collect==1;trace_batch=0;
        std::fprintf(stderr,"[SURGERY] %s %d\n",fingerprint.c_str(),collect);
"""
capture = r"""
    if(observe_live && coda && prior_mask[3*(il-core_end_)+kind]=='1'){
        const int index=(il-core_end_)*2+kind;
        int first=0;
        while(first<24 && prior_mask[3*(first/2)+first%2]!='1')++first;
        if(index==first)++trace_batch;
        std::ofstream out("inputs.bin",std::ios::binary|((index==first&&trace_batch==1)?std::ios::trunc:std::ios::app));
        const int header[]={index,trace_batch,N,l->in};
        std::vector<float> saved((size_t)N*l->in);
        if(cudaMemcpyAsync(saved.data(),x,saved.size()*4,cudaMemcpyDeviceToHost,s)!=cudaSuccess||cudaStreamSynchronize(s)!=cudaSuccess)std::exit(5);
        out.write((char*)header,sizeof(header));out.write((char*)saved.data(),saved.size()*4);
        if(!out)std::exit(6);
    }
"""


def run(src, dst):
    name = "src/q4lite/q4_loop.cu"
    p = src / name
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != "74bf02c2dbd42a815ab49ffbc549ab951fe7c927542a93fb9732d7dc571a9f09"
    ):
        raise ValueError("incompatible diagnostic tree")
    old = s = p.read_text(encoding="utf8")
    s = sub(
        s,
        "void LoopAdapter::set_flags(",
        """static bool observe_live=false;
static int trace_batch=0;
static std::string prior_mask;
void LoopAdapter::set_flags(""",
    )
    point = "        for (int j=0; j<12; ++j) {"
    s = sub(s, point, config + point)
    point = "    if (!l || !l->a) return;"
    s = sub(s, point, point + capture)
    shutil.copytree(src, dst)
    (dst / name).write_bytes(s.encode())
    changes = "".join(
        difflib.unified_diff(
            old.splitlines(True),
            s.splitlines(True),
            fromfile="a/" + name,
            tofile="b/" + name,
        )
    )
    (dst.parent / "q-probe.diff").write_bytes(changes.encode())
    (dst.parent / "probe.diff").write_bytes(
        (src.parent / "probe.diff").read_bytes() + changes.encode()
    )


if __name__ == "__main__":
    run(*(Path(s) for s in sys.argv[1:]))
