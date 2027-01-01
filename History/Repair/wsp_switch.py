"""Build a search-only Qwen CUDA variant with a controlled, reversible coda switch at position zero."""

from pathlib import Path
import argparse, difflib
from wsp_deck import sha
from wsp_verdict import require

BASE = "26c1a1c89fac1cffacebc1e9a81f979f94e053cb15f597e5ae427743b569308c"
HEADER = "void LoopAdapter::set_flags(const int* ids, int N, int pos0, cudaStream_t s) {"
HOOK = r"""
    // Search build only. One engine and one request at a time, two immutable
    // sets of LoRA device allocations. No adapter data copy inside a layer.
    if (pos0 == 0) {
        auto fail = [](const char* msg) {
            std::fprintf(stderr, "[WSP-SWITCH] failure %s\n", msg);
            std::abort();
        };
        static LoopAdapter other;
        static const LoopAdapter* owner = this;
        static const auto donor_coda = coda_;
        static const auto donor_cd = cd_;
        if (owner != this || core_end_ != 28 || coda_n_ != 12 || passes_ != 2) fail("layout");
        if (cudaStreamSynchronize(s) != cudaSuccess) fail("stream");
        if (!other.passes_) {
            std::string err;
            const char* second = std::getenv("WSP_SEARCH_SECOND");
            if (!second || !other.load(second, "universal", passes_, D_, hc_, n_layers_, max_tokens_, device_, err))
                fail("missing alternate");
            if (other.coda_.size() != 24 || other.cd_.size() != 12 || other.core_end_ != core_end_) fail("alternate layout");
            for (size_t k = 0; k < 24; ++k) {
                const auto& a = donor_coda[k]; const auto& b = other.coda_[k];
                if (a.in != b.in || a.out != b.out || a.rank != b.rank) fail("factor shapes");
            }
        }
        std::ifstream in("switch.txt");
        std::string mask, extra;
        if (!(in >> mask) || (in >> extra) || mask.size()!=36 || mask.find_first_not_of("01")!=std::string::npos)
            fail("mask");
        for (int j=0; j<12; ++j) {
            for (int t=0; t<2; ++t) {
                const int k=j*2+t;
                coda_[k] = mask[3*j+t]=='1' ? other.coda_[k] : donor_coda[k];
            }
            cd_[j] = mask[3*j+2]=='1' ? other.cd_[j] : donor_cd[j];
        }
        std::fprintf(stderr, "[WSP-SWITCH] %s\n", mask.c_str());
    }
"""


def patch(source, out, delta=None):
    require(sha(source) == BASE, "unknown q4 source")
    text = source.read_bytes().decode()
    require(text.count(HEADER) == 1, "unexpected signature")
    updated = text.replace(HEADER, HEADER + HOOK).replace(
        "#include <cstdio>", "#include <cstdio>\n#include <cstdlib>"
    )
    with out.open("xb") as f:
        f.write(updated.encode())
    if delta:
        with delta.open("x", encoding="utf8", newline="\n") as f:
            f.writelines(
                difflib.unified_diff(
                    text.splitlines(True),
                    updated.splitlines(True),
                    "a/src/q4lite/q4_loop.cu",
                    "b/src/q4lite/q4_loop.cu",
                )
            )
    print(sha(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--diff", type=Path)
    a = p.parse_args()
    patch(a.src, a.output, a.diff)
