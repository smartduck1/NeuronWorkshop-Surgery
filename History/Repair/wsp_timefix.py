"""Decouple model time from genuine host telemetry. Apply to a copy of an audited source tree."""

import argparse
import difflib
import hashlib
from pathlib import Path

PRODUCTION = "cd8e23cdff56d7aaa629e913b720b03b909051b2fd3fa24e1cc8f6c1495c4077"
INSTRUMENTED = "e50073b5431d1b76916ebc20d547a8e4e554577d5474e118e0c6896407a137b6"


def transform(raw, step=20):
    if step not in (20, 50, 100):
        raise ValueError("unsupported logical step")
    if hashlib.sha256(raw).hexdigest() not in (PRODUCTION, INSTRUMENTED):
        raise ValueError("unexpected Inkling WSP source revision")
    txt = raw.decode("utf8")

    def sub(x, y):
        nonlocal txt
        if txt.count(x) != 1:
            raise ValueError("missing or ambiguous " + x)
        txt = txt.replace(x, y)

    sub(
        "    float* __restrict__ v_in_out,\n    int M,\n    int pass_idx) {",
        "    float* __restrict__ v_in_out,\n    int M,\n    int pass_idx,\n    bool use_wall_clock) {",
    )
    sub(
        "            const float dt_w = fmaxf(0.0f, port->dt_wall_s);\n            const float spd  = fmaxf(0.0f, port->thought_speed_pps);",
        """            // Host latency belongs to telemetry. In the default mode, use one
            // logical 50 ms step per controller invocation (3 internal passes).
            const float dt_w = use_wall_clock ? fmaxf(0.0f, port->dt_wall_s) : kWspModelStep;
            const float spd = use_wall_clock ? fmaxf(0.0f, port->thought_speed_pps) : (3.0f / kWspModelStep);""",
    )
    sub(
        "            const float dt_w = (pass_idx == 0) ? fmaxf(0.0f, port->dt_wall_s) : 0.0f;",
        """            // Decay once per logical step, never once per inner pass.
            const float dt_w = pass_idx != 0 ? 0.0f :
                (use_wall_clock ? fmaxf(0.0f, port->dt_wall_s) : kWspModelStep);""",
    )
    mark = "__global__ void __launch_bounds__(256) k_wsp_midloop_step("
    sub(mark, "static constexpr float kWspModelStep = 0.050f;\n\n" + mark)
    sub(
        "    double last_step_s = 0.0;",
        "    bool use_wall_clock = false;\n    double last_step_s = 0.0;",
    )
    sub(
        "            last_step_s = now_s();",
        r"""            const char* clock_setting = std::getenv("INK_WSP_CLOCK");
            use_wall_clock = clock_setting && std::string(clock_setting) == "wall";
            if (clock_setting && clock_setting[0] && !use_wall_clock && std::string(clock_setting) != "logical") {
                std::fprintf(stderr, "[WSP-CLOCK] unknown clock mode, using logical\n");
            }
            std::fprintf(stderr, "[WSP-CLOCK] model=%s telemetry=wall\n",
                         use_wall_clock ? "wall" : "logical-50ms");
            last_step_s = now_s();""",
    )
    sub(
        "d_Q_port, d_state, d_port, d_v_in, M, pass_idx);",
        "d_Q_port, d_state, d_port, d_v_in, M, pass_idx, use_wall_clock);",
    )
    sub("logical 50 ms", f"logical {step} ms")
    sub("logical-50ms", f"logical-{step}ms")
    sub("float kWspModelStep = 0.050f;", f"float kWspModelStep = 0.{step:03d}f;")
    return txt.encode("utf8")


def patch(source, dest, delta=None, step=20):
    old = source.read_bytes()
    new = transform(old, step)
    with dest.open("xb") as f:
        f.write(new)
    if delta:
        header = "src/inkling2/cuda/ink_wsp_loop.cuh"
        with delta.open("x", encoding="utf8", newline="\n") as f:
            f.writelines(
                difflib.unified_diff(
                    old.decode().splitlines(True),
                    new.decode().splitlines(True),
                    "a/" + header,
                    "b/" + header,
                )
            )
    print(hashlib.sha256(new).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--diff", type=Path)
    p.add_argument("--step", type=int, choices=(20, 50, 100), default=20)
    args = p.parse_args()
    patch(args.source, args.dest, args.diff, args.step)
