"""Prepare an isolated copy of the Inkling CUDA engine for a single-slot carryover experiment."""

import argparse
import difflib
import shutil
from pathlib import Path

from wsp_deck import sha, write

HELPER = r"""
    // Opt-in controlled evaluation only. Never reuse a prompt checkpoint in this mode.
    std::string bench_mode;
    unsigned long long bench_resets = 0;
    double bench_clock = 0.0;
    void bench_setup(int slots, bool split) {
        const char* value = std::getenv("INK_WSP_BENCH");
        if (!value || !value[0]) return;
        bench_mode = value;
        if ((bench_mode != "shared" && bench_mode != "wm" && bench_mode != "fresh" &&
             bench_mode != "fixed") || slots != 1 || split || !midloop_active || !d_state || !h_port) {
            std::fprintf(stderr, "[WSP-BENCH] invalid mode or backend\n");
            std::abort();
        }
        std::fprintf(stderr, "[WSP-BENCH] mode=%s slots=1\n", bench_mode.c_str());
    }

    void bench_reset(cudaStream_t st) {
        if (bench_mode.empty()) return;
        std::fprintf(stderr, "[WSP-BENCH] reset=%llu\n", ++bench_resets);
        if (bench_mode == "shared") return;
        if (bench_mode == "wm") {
            INK_CK(cudaMemsetAsync(d_state->wm_ring, 0, sizeof(d_state->wm_ring), st));
            INK_CK(cudaMemsetAsync(d_state->wm_val_ring, 0, sizeof(d_state->wm_val_ring), st));
            INK_CK(cudaMemsetAsync(d_state->wm_salience, 0, sizeof(d_state->wm_salience), st));
            INK_CK(cudaMemsetAsync(&d_state->wm_head, 0, sizeof(int32_t), st));
            INK_CK(cudaMemsetAsync(&d_state->wm_count, 0, sizeof(int32_t), st));
            INK_CK(cudaMemsetAsync(&d_state->wm_lm_count, 0, sizeof(int32_t), st));
            return;
        }
        // Stream barrier also protects mapped host fields before restoring their defaults.
        INK_CK(cudaStreamSynchronize(st));
        WspPlasticState initial{};
        for (int b = 0; b < 8; ++b) initial.pulse_phase[2*b] = 1.0f;
        INK_CK(cudaMemcpyAsync(d_state, &initial, sizeof(initial), cudaMemcpyHostToDevice, st));
        INK_CK(cudaMemsetAsync(d_v_in, 0, kWspPortDim * sizeof(float), st));
        INK_CK(cudaStreamSynchronize(st));
        init_port_defaults();
        last_seen_file_seq = last_seen_calc_seq = last_published_ack = last_published_calc_ack = 0;
        last_published_tok = 0;
        bench_clock = 0.0;
        last_step_s = turn_start_s = (bench_mode == "fixed" ? 0.0 : now_s());
    }
"""


def prepare(src, root, split_prefill=False):
    if root.exists() or src.resolve() in root.resolve().parents:
        raise ValueError("use a new, separate build folder")
    root.mkdir(parents=True)
    dest = root / "src"
    shutil.copytree(
        src,
        dest,
        ignore=shutil.ignore_patterns(
            ".git", "build-*", "__pycache__", "*.pyc", "*.log", ".env*"
        ),
    )
    patch = []
    hashes = {}

    def change(rel, ops):
        p = dest / "src/inkling2" / rel
        before = p.read_text(encoding="utf8")
        h = sha(p)
        after = before
        for key, val in ops:
            if after.count(key) != 1:
                raise ValueError("wrong source revision " + key)
            after = after.replace(key, val)
        name = "src/inkling2/" + rel
        patch.extend(
            difflib.unified_diff(
                before.splitlines(True), after.splitlines(True), "a/" + name, "b/" + name
            )
        )
        p.write_text(after, encoding="utf8", newline="\n")
        hashes[rel] = dict(before=h, after=sha(p))

    change(
        "cuda/ink_wsp_loop.cuh",
        [
            ("    void sync_pre_step(int M) {", HELPER + "\n    void sync_pre_step(int M) {"),
            (
                "        const double t_now = now_s();",
                '        const double t_now = bench_mode == "fixed" ? (bench_clock += 0.05) : now_s();',
            ),
            (
                '        if (!port_file_path.empty()) {\n            FILE* f = std::fopen(port_file_path.c_str(), "rb");',
                '        if (bench_mode.empty() && !port_file_path.empty()) {\n            FILE* f = std::fopen(port_file_path.c_str(), "rb");',
            ),
        ],
    )
    change(
        "cuda/ink_runner.cuh",
        [
            (
                "        wsp.init(m, max_batch, st);",
                "        wsp.init(m, max_batch, st);\n        wsp.bench_setup(max_slots, m.ls_active);",
            ),
            (
                "    void reset_slot(int slot) {",
                "    void reset_slot(int slot) {\n        wsp.bench_reset(st);",
            ),
        ],
    )
    change(
        "ink_serve.h",
        [
            (
                "        if (pg.images.empty()) {",
                '        const char* bench_env = std::getenv("INK_WSP_BENCH");\n        const bool bench = bench_env && bench_env[0];\n        if (!bench && pg.images.empty()) {',
            ),
            (
                "rq.ckpt_pending = (pg.images.empty()",
                "rq.ckpt_pending = (pg.images.empty()"
                if split_prefill
                else "rq.ckpt_pending = (!bench && pg.images.empty()",
            ),
        ],
    )
    (root / "isolation.patch").write_text("".join(patch), encoding="utf8", newline="\n")
    write(root / "revision.json", hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", type=Path)
    p.add_argument("new_build_folder", type=Path)
    p.add_argument(
        "--split-prefill",
        action="store_true",
        help="Keep the deployed one-token prompt tail and checkpoint save. Restoration stays disabled.",
    )
    a = p.parse_args()
    prepare(a.engine, a.new_build_folder, a.split_prefill)
