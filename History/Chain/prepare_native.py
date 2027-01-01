"""Build a research-only Q4 probe in a fresh source copy. Original native files stay untouched."""

from pathlib import Path
import os, shutil, hashlib, difflib
import wsp_switch, wsp_fence


def require(ok, label):
    if not ok:
        raise ValueError(label)


def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patch(s, x, y):
    require(s.count(x) == 1, "unrecognized source near " + x[:40])
    return s.replace(x, y)


serve_setup = r"""
        // One immutable request. Never reuse a resident prefix across interventions.
        start=0;
        std::ifstream query("fork.cfg");
        int wa=-1, wb=-1, inject=-1, forced=-1;
        std::string surplus;
        if (!(query>>wa>>wb>>inject>>forced) || (query>>surplus) || wa<0 || wb<0 ||
            wa>=V || wb>=V || inject < -1 || inject>=limit || forced<0 || forced>=V || spec || mm_req) {
             proto("ERR diagnostic configuration"); return 1;
        }
"""
choose = r"""
            const int top = pick(lg.data(), V, q, rng);
            int second = (top==0)?1:0;
            for(int c=0;c<V;++c) if(c!=top && lg[c]>lg[second]) second=c;
            const int next = made==inject?forced:top;
            proto("F %d %d %d %.9g %.9g %d %.9g %d %.9g %d", made,top,second,
                  lg[top],lg[second],wa,lg[wa],wb,lg[wb],next);
"""

capture = r"""
    // Each trace row belongs to the last token of this forward call.
    static int tap_pos=-1, patch_pass=-1, patch_layer=-1, patch_stage=-1;
    if (pos_==0) {
        std::ifstream spec("residual.cfg"); std::string extra;
        if (!(spec >> tap_pos >> patch_pass >> patch_layer >> patch_stage) || (spec >> extra)) {
            err="invalid diagnostic request";return false;
        }
    }
    const bool traced=tap_pos>=0 && tap_pos==pos_+N-1;
    std::ofstream snapshot;
    if(traced) {
        snapshot.open("residual.bin",std::ios::binary|std::ios::trunc);
        if(!snapshot){err="cannot create snapshot";return false;}
    }
    auto probe_h = [&](int il,int stage)->bool {
        if (!traced) return true;
        float* p=I.h+static_cast<size_t>(N-1)*HD;
        std::vector<float> v(HD);
        int applied=0;
        if (loop_pass==patch_pass && il==patch_layer && stage==patch_stage) {
            std::ifstream input("restore.bin",std::ios::binary);
            if(!input.read(reinterpret_cast<char*>(v.data()),HD*sizeof(float)) ||
               input.peek()!=std::char_traits<char>::eof()) {err="bad activation shape";return false;}
            for (float f:v) if (!std::isfinite(f)) {err="non-finite intervention";return false;}
            if (cudaMemcpyAsync(p,v.data(),HD*sizeof(float),cudaMemcpyHostToDevice,s)!=cudaSuccess ||
                cudaStreamSynchronize(s)!=cudaSuccess) {err="restore failed";return false;}
            applied=1;
        }
        if (cudaMemcpyAsync(v.data(),p,HD*sizeof(float),cudaMemcpyDeviceToHost,s)!=cudaSuccess ||
            cudaStreamSynchronize(s)!=cudaSuccess) {err="snapshot failed";return false;}
        const int header[6]={tap_pos,loop_pass,il,stage,HD,applied};
        snapshot.write(reinterpret_cast<const char*>(header),sizeof(header));
        snapshot.write(reinterpret_cast<const char*>(v.data()),HD*sizeof(float));
        if(!snapshot){err="snapshot write";return false;}
        return true;
    };
"""


def configure(src, dst):
    pinned = {
        "q4_serve.hpp": "eaa256afdb38b7974bd699d88379a20fce1fa6a87cdedec65b8ca29c44371dcb",
        "q4_engine.cu": "b164fcab1ca6aa2088a2887b1792e773232f6c64cb864552137604e545c16cdc",
        "q4_wsp_loop.cuh": "7f1776cbfb9dfde81913a9f1d5179a16d34b11bf71a1fa5f161173845fba0f36",
        "q4_loop.cu": wsp_switch.BASE,
    }
    require(not dst.exists(), "choose a fresh source directory")
    require(
        all(h(src / name) == val for name, val in pinned.items()),
        "wrong source revision",
    )
    diff = []
    files = {}
    for name in pinned:
        old = (src / name).read_text(encoding="utf-8")
        data = old
        if name == "q4_serve.hpp":
            data = "#include <fstream>\n" + data
            data = patch(
                data,
                "        if (start > 0 && bypass != res_bypass) start = 0;",
                serve_setup,
            )
            data = patch(
                data, "            const int next = pick(lg.data(), V, q, rng);", choose
            )
        if name == "q4_engine.cu":
            data = (
                "#include <fstream>\n#include <cmath>\n#include <type_traits>\n" + data
            )
            data = patch(
                data,
                "    auto run_layer = [&](int il) -> bool {",
                capture + "    auto run_layer = [&](int il) -> bool {",
            )
            for stage, tag in enumerate(("h_attn", "h_out")):
                k = '        capture(il, "' + tag + '", I.h, HD);'
                data = patch(
                    data, k, k + f"\n        if(!probe_h(il,{stage})) return false;"
                )
            hook = wsp_fence.HOOK.replace("if (mask != last)", "if (true)").replace(
                "128*sizeof(float)", "kWspPortDim*sizeof(float)"
            )
            hook = hook.replace(
                "State follows a mask across its questions, never a change of weights.",
                "Restore pristine state for every question, even if weights match.",
            )
            marker = "    if (I.wsp.active && !I.batch && !I.seg) I.wsp.sync_pre_step"
            data = patch(data, marker, hook + marker)
        if name == "q4_loop.cu":
            data = patch(data, wsp_switch.HEADER, wsp_switch.HEADER + wsp_switch.HOOK)
            data = patch(
                data, "#include <cstdio>", "#include <cstdio>\n#include <cstdlib>"
            )
        if name == "q4_wsp_loop.cuh":
            marker = "        if (!port_file_path.empty()) {\n            FILE* f = std::fopen"
            fixed = """        if (!std::getenv("WSP_LAB_WALL")) {
            h_port->dt_wall_s=0.02f;
            h_port->elapsed_turn_s=(N>1)?0.0f:0.02f*static_cast<float>(h_port->total_tokens);
            h_port->thought_speed_pps=100.0f;
        }
"""
            data = patch(data, marker, fixed + marker)
        files[name] = data
        diff += list(
            difflib.unified_diff(
                old.splitlines(True),
                data.splitlines(True),
                fromfile="a/src/q4lite/" + name,
                tofile="b/src/q4lite/" + name,
            )
        )
    shutil.copytree(
        src.parent.parent,
        dst,
        ignore=shutil.ignore_patterns(
            ".git", "__pycache__", "*.exe", "*.obj", "*.pdb", "*.dll", "*.safetensors"
        ),
    )
    for name, data in files.items():
        (dst / "src/q4lite" / name).write_bytes(data.encode())
    (dst.parent / "probe.diff").write_bytes("".join(diff).encode())
    print("Prepared", list(files), h(dst.parent / "probe.diff"))


if __name__ == "__main__":
    configure(Path(os.environ["CHAIN_Q4"]), Path("engine"))
