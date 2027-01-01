"""Extra diagnostic for the learned Inkling controller inputs. Uses the same computation as live190."""

from pathlib import Path
from prepare_ink import sub
import sys, shutil, difflib


def make(source, dest):
    name = "src/inkling2/cuda/ink_runner.cuh"
    a = old = (source / name).read_text(encoding="utf8")
    a = sub(
        a,
        "wsp.live_tap < 0 && !m.ls_active",
        "wsp.live_tap < 0 && !wsp.save_gates && !m.ls_active",
        3,
    )
    marker = "                    mlp_nw, d_moe_in, M, /*cat_ready=*/true, exact_x);"
    a = sub(
        a,
        marker,
        marker
        + r"""
                if ((ip==11 || ip==17) && wsp.save_gates) {
                    static_assert(kInkGateRank==64);
                    std::vector<float> frame((size_t)M*64);
                    INK_CK(cudaMemcpyAsync(frame.data(),d_ctrl_gate,frame.size()*4,cudaMemcpyDeviceToHost,st));
                    INK_CK(cudaStreamSynchronize(st));
                    std::ofstream out("controller.bin",std::ios::binary|std::ios::app);
                    const int header[]={wsp.live_step,(int)ip,M};
                    out.write((char*)header,sizeof(header));
                    out.write((char*)frame.data(),frame.size()*4);
                    if (!out)std::exit(13);
                }""",
    )
    loop = "src/inkling2/cuda/ink_wsp_loop.cuh"
    b = prior = (source / loop).read_text(encoding="utf8")
    b = sub(
        b,
        "    std::string live_id;",
        "    std::string live_id;\n    bool save_gates=false;",
    )
    b = sub(
        b,
        "        bench_reset(st);live_step=-1;",
        '        bench_reset(st);live_step=-1;\n        save_gates=std::ifstream("gates.cfg").good();',
    )
    shutil.copytree(source, dest)
    diff = []
    for file, src, edited in [(name, old, a), (loop, prior, b)]:
        (dest / file).write_bytes(edited.encode())
        diff.extend(
            difflib.unified_diff(
                src.splitlines(True),
                edited.splitlines(True),
                fromfile="a/" + file,
                tofile="b/" + file,
            )
        )
    (dest.parent / "gate.diff").write_bytes("".join(diff).encode())


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
