"""Prepare a private Inkling diagnostics build. The normal executable and C++ sources stay intact."""

from pathlib import Path
import shutil, hashlib, sys, difflib


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sub(a, x, b, count=1):
    if a.count(x) != count:
        raise ValueError("source drift " + x[:80])
    return a.replace(x, b)


ink = r"""
    // Re-materialize the four effective updates from the pristine FP32 trunk.
    // The request only changes the supported factors. Never add to an already edited weight.
    struct LiveController {float *target=nullptr;std::vector<float> trunk,left;};
    std::map<std::string,LiveController> live;
    std::string live_id;
    int live_tap=-1,live_restore=-1,live_step=-1;
    void new_trial(cudaStream_t st) {
        std::ifstream cfg("trial.cfg");
        if(!cfg)return;  // startup reset
        std::string id,extra;int learned;
        if(!(cfg>>id>>learned>>live_tap>>live_restore) || (cfg>>extra) || id.size()!=64 ||
           id.find_first_not_of("0123456789abcdef")!=std::string::npos || (learned!=0&&learned!=1)||
           !d_wm_Q || !d_Q_code || !d_Q_calc || !d_Q_port || live.size()!=4 || bench_mode!="fixed") {
           std::fprintf(stderr,"Bad live experiment setup\n");std::exit(2);
        }
        bench_reset(st);live_step=-1;
        if(id!=live_id) {
            std::ifstream input("factors.bin",std::ios::binary);
            auto read_values=[&](size_t n) {
                std::vector<float> v(n);
                if (!input.read((char*)v.data(),n*sizeof(float))) std::exit(4);
                for (float x:v) if(!std::isfinite(x))std::exit(5);
                return v;
            };
            for(auto& kv:live) {
                auto& c=kv.second;
                const int N=2304,K=64,r=32;
                std::vector<float> hW=c.trunk;
                const auto& hA=c.left;
                auto hB=read_values(N*r);
                for (int n = 0; n < N; ++n) {
                    for (int k = 0; k < K; ++k) {
                        float acc=0.0f;
                        for(int ri=0;ri<r;++ri)acc+=hB[(size_t)n*r+ri]*hA[(size_t)ri*K+k];
                        hW[(size_t)n*K+k]+=default_lora_scale*acc;
                    }
                }
                INK_CK(cudaMemcpy(c.target,hW.data(),hW.size()*sizeof(float),cudaMemcpyHostToDevice));
            }
            auto load=[&](float* p,int size) {
                auto v=read_values(kInkHidden*size);
                INK_CK(cudaMemcpy(p,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice));
            };
            load(d_Q_port,kWspPortDim);load(d_Q_calc,kWspCalcDim);load(d_Q_code,kWspCodeDim);
            if (input.peek()!=std::char_traits<char>::eof())std::exit(6);
            live_id=id;
        }
        whitematter_learned=(learned!=0);
        std::fprintf(stderr,"[SURGERY] %s %d\n",id.c_str(),learned);
    }
    void observe(int v,float* x,int n,cudaStream_t st) {
        if(v==0)++live_step;
        if(live_tap<0 || live_tap!=live_step)return;
        float* ptr=x+(size_t)(n-1)*kInkHidden;
        std::vector<float> saved(kInkHidden);
        if(v==live_restore) {
            std::ifstream f("restore.bin",std::ios::binary);
            if(!f.read((char*)saved.data(),saved.size()*4) || f.peek()!=std::char_traits<char>::eof())std::exit(7);
            for(float t:saved)if(!std::isfinite(t))std::exit(8);
            INK_CK(cudaMemcpyAsync(ptr,saved.data(),saved.size()*4,cudaMemcpyHostToDevice,st));
        }
        INK_CK(cudaMemcpyAsync(saved.data(),ptr,saved.size()*4,cudaMemcpyDeviceToHost,st));
        INK_CK(cudaStreamSynchronize(st));
        std::ofstream out("trace.bin",std::ios::binary|(v?std::ios::app:std::ios::trunc));
        int header[]={live_step,v,(int)(v==live_restore),kInkHidden};
        out.write((char*)header,sizeof(header));out.write((char*)saved.data(),saved.size()*4);
        if(!out)std::exit(9);
    }
"""
probe = r"""
            int wa=0,wb=1,force=-1,newid=0;std::string surplus;
            std::ifstream inp("fork.cfg");
            if(!(inp>>wa>>wb>>force>>newid) || (inp>>surplus) || wa<0 || wb<0 || wa>=V || wb>=V ||
               newid<0 || newid>=V || force < -1 || force>=rq.max_new) std::exit(10);
            int alt=tok==0?1:0;
            for(int c=0;c<V;++c)if(c!=tok && lg[c]>lg[alt])alt=c;
            int emitted=rq.generated==force?newid:tok;
            proto("F %d %d %d %.9g %.9g %d %.9g %d %.9g %d",rq.generated,tok,alt,lg[tok],lg[alt],wa,lg[wa],wb,lg[wb],emitted);
            tok=emitted;
"""


def prepare(src, bench, output):
    if sha(bench) != "9c6ffadb7f37c204964a1f703cbf6656a476439ca71ad2c7249bf1ce89c22da9":
        raise ValueError("unregistered reset instrumentation")
    files = {
        "cuda/ink_wsp_loop.cuh": "83abfe3361cdcddcae7575458df2973e7df3f1cd8a95bd24be8c6d7ef44af741",
        "cuda/ink_runner.cuh": "c3f97bd192af94852066770e0f9b70b01d3813b1d68d3938873ce3cb81c89f6f",
        "ink_serve.h": "ef3502671a4f476cb7eafdbba594530f89e65f4379849e567d4641a4a169fb1e",
    }
    changes = {}
    diff = []
    for f, h in files.items():
        p = src / "src/inkling2" / f
        if sha(p) != h:
            raise ValueError(f + " changed")
        old = z = p.read_text(encoding="utf8")
        if f.endswith("loop.cuh"):
            z = (
                "#include <map>\n#include <fstream>\n#include <cmath>\n"
                + bench.read_text(encoding="utf8")
            )
            marker = "    void bench_setup(int slots, bool split) {"
            z = sub(z, marker, ink + marker)
            marker = "                                for (int n = 0; n < N; ++n) {"
            z = sub(
                z,
                marker,
                """                                if(N!=2304||K!=64||r!=32)std::exit(12);
                                live[tname]=LiveController{dW,hW,hA};
"""
                + marker,
            )
        elif f.endswith("runner.cuh"):
            # The learned memory changes host-selected CUDA pointers. Cache separate graphs.
            # A host snapshot cannot occur while a graph is being captured.
            z = sub(
                z,
                "if (use_cuda_graph && !m.ls_active",
                "if (use_cuda_graph && wsp.live_tap < 0 && !m.ls_active",
                3,
            )
            z = sub(
                z,
                "want_taps ? 1 : 0, (int)kv_dtype",
                "(want_taps ? 1 : 0) | (wsp.whitematter_learned ? 2 : 0), (int)kv_dtype",
                3,
            )
            z = sub(
                z,
                "        wsp.init(m, max_batch, st);",
                "        wsp.init(m, max_batch, st);\n        wsp.bench_setup(max_slots,m.ls_active);",
            )
            z = sub(
                z,
                "    void reset_slot(int slot) {",
                "    void reset_slot(int slot) {\n        wsp.new_trial(st);",
            )
            z = sub(
                z,
                "maybe_tap(visit, d_cur);",
                "wsp.observe(visit,d_cur,M,st);\n            maybe_tap(visit, d_cur);",
                3,
            )
        else:
            z = "#include <fstream>\n" + z
            z = sub(
                z,
                "        (void)used_ckpt;",
                "        (void)used_ckpt;\n        reuse=0;",
            )
            z = sub(
                z,
                "rq.ckpt_pending = (pg.images.empty() && rq.prompt_len >= 16 && reuse < rq.prompt_len - 1);",
                "rq.ckpt_pending = false;",
            )
            tag = (
                "            int32_t tok = sample_logits(lg, V, rq.s, rq.hist, rq.rng);"
            )
            z = sub(z, tag, tag + probe)
        changes[f] = z
        diff += list(
            difflib.unified_diff(
                old.splitlines(True),
                z.splitlines(True),
                fromfile="a/src/inkling2/" + f,
                tofile="b/src/inkling2/" + f,
            )
        )
    shutil.copytree(src, output)
    for f, z in changes.items():
        (output / "src/inkling2" / f).write_bytes(z.encode())
    (output.parent / "ink-probe.diff").write_bytes("".join(diff).encode())
    print("Built private Inkling source", len(diff))


if __name__ == "__main__":
    prepare(*(Path(p) for p in sys.argv[1:]))
