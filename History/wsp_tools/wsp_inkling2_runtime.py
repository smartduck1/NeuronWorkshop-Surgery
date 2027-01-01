"""Portable Unified Inkling-2-Mini Cognitive Runtime Loader (wsp_inkling2_runtime.py).

One clean plug-and-play entry point that unites EVERY Weight-Space Programming engine we built
for `thinkingmachines/Inkling-2-Mini` (or any compatible local LLM for testing):
  1. Mid-loop `WSPMotherboard` at `layers[11]` with 5 mutually orthogonal `lm_head` nullspace
     channels (`Q_bus`, `Q_pulse`, `Q_time`, `Q_note`, `Q_sim`) and `0.0e+00` dormant mode.
  2. Reversible `WeightVersionTree` ("Git for Weights") that loads saved surgical `.safetensors`
     implants (`vision_transplant`, `attn_implant`, `time_and_goal_lora`, `tool_use_lora`, or an
     entire `weight_lab_ledger.json` directory) with exact `0.0e+00` rollback / checkout!
  3. Live autonomous 13-tag co-processor loop (`<calc>`, `<solve>`, `<sim>`, `<3d>`, `<swap>`,
     `<date>`, `<bool>`, `<modexp>`, `<gcd>`, `<frac>`, `<linalg>`, `<sat>`, `<bayes>`) with
     exact `ToolTagStoppingCriteria`, innermost-tag parsing, and adjustable `RollingScratchpadWeights`.
  4. Full-duplex `ContinuousCognitiveLoop` (`USER_IN` + `USER_OUT` speech + dual-layer computer-use safety).

Usage:
    # Local RTX 5000 verification (loads dry-run ledger, runs ask + physics sim + 0.0 rollback):
    python wsp_tools/wsp_inkling2_runtime.py --verify

    # Interactive session on Inkling-2-Mini (80 GB GPU):
    python wsp_tools/wsp_inkling2_runtime.py --model thinkingmachines/Inkling-2-Mini --ledger wsp_tools/inkling2_weight_lab_out/weight_ledger --prompt "A projectile launches at v0=20, angle=45. Find range."
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from wsp_tools.cloud_inkling_run import _find_layers, _find_lm_head
from wsp_tools.wsp_frontier_eval import run_autonomous_problem
from wsp_tools.wsp_motherboard import WSPMotherboard
from wsp_tools.wsp_weight_lab import ModuleDelta, WeightVersionTree

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)


class Inkling2CognitiveRuntime:
    """Unified, reversible cognitive runtime wrapping `Inkling-2-Mini` (or any local LLM)."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        calibrate_nullspace: bool = True,
    ):
        self.model = model.eval()
        self.tok = tokenizer
        self.layers, self.layers_path = _find_layers(model)
        self.lm_head = _find_lm_head(model)
        self.dev = next(p for p in model.parameters() if p.device.type != "meta").device
        cfg = getattr(model.config, "text_config", model.config)
        self.hidden_size = int(getattr(cfg, "hidden_size", 2304))

        self.mb = WSPMotherboard(hidden_size=self.hidden_size).to(self.dev)
        self.nullspace_stats: Dict[str, float] = {}
        if calibrate_nullspace and self.lm_head is not None and hasattr(self.lm_head, "weight") and self.lm_head.weight.is_floating_point():
            self.nullspace_stats = self.mb.calibrate_nullspace_bus(self.lm_head.weight)
        self.mb.attach_mid_loop(self.layers[min(11, len(self.layers) - 1)])

        self.tree = WeightVersionTree(self.model)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "thinkingmachines/Inkling-2-Mini",
        dtype: torch.dtype = torch.bfloat16,
        device_map: Optional[str] = "auto",
    ) -> "Inkling2CognitiveRuntime":
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        is_inkling = "inkling" in model_id.lower()
        loader_cls = (
            getattr(transformers, "Inkling2LoopForConditionalGeneration", None)
            or getattr(transformers, "AutoModelForMultimodalLM", AutoModelForCausalLM)
        ) if is_inkling else AutoModelForCausalLM

        kwargs: Dict[str, Any] = {"trust_remote_code": False, "dtype": dtype}
        if device_map is not None:
            kwargs["device_map"] = device_map
        try:
            model = loader_cls.from_pretrained(model_id, use_kernels=False, **kwargs)
        except TypeError:
            model = loader_cls.from_pretrained(model_id, **kwargs)
        if device_map is None and torch.cuda.is_available():
            model = model.to("cuda")
        return cls(model.eval(), tok)

    def _resolve_module_name(self, raw_name: str) -> Optional[str]:
        """Match saved LoRA key against current model module names (handles `layers.N` vs `model.language_model.layers.N`)."""
        candidates = [raw_name]
        if raw_name.startswith("layers.") and not self.layers_path.startswith("layers"):
            candidates.append(f"{self.layers_path}.{raw_name[len('layers.'):]}")
        for cand in candidates:
            try:
                m = self.model.get_submodule(cand)
                if isinstance(m, nn.Linear):
                    return cand
            except Exception:
                continue
        return None

    @torch.no_grad()
    def apply_safetensors_implant(self, path: str, label: Optional[str] = None, scale: float = 1.0) -> Dict[str, Any]:
        """Load any `.safetensors` surgical implant (`lora_B`/`lora_A` or `.weight` suffix) as a
        reversible commit on `self.tree`!
        """
        sd = load_file(path)
        pairs: Dict[str, Dict[str, torch.Tensor]] = {}
        for k, v in sd.items():
            if k.endswith(".lora_B.weight"):
                pairs.setdefault(k[: -len(".lora_B.weight")], {})["B"] = v.float().cpu()
            elif k.endswith(".lora_A.weight"):
                pairs.setdefault(k[: -len(".lora_A.weight")], {})["A"] = v.float().cpu()
            elif k.endswith(".lora_B"):
                pairs.setdefault(k[: -len(".lora_B")], {})["B"] = v.float().cpu()
            elif k.endswith(".lora_A"):
                pairs.setdefault(k[: -len(".lora_A")], {})["A"] = v.float().cpu()

        deltas: List[ModuleDelta] = []
        for raw_m, ba in pairs.items():
            if "B" not in ba or "A" not in ba:
                continue
            resolved = self._resolve_module_name(raw_m)
            if resolved is None:
                continue
            d = ModuleDelta(resolved, ba["B"], ba["A"])
            if scale != 1.0:
                d = d.scaled(scale)
            deltas.append(d)

        if not deltas:
            return {"loaded": False, "path": path, "matched_modules": 0}
        c = self.tree.commit_deltas(
            label=label or os.path.splitext(os.path.basename(path))[0],
            deltas=deltas,
            metrics={"source": os.path.basename(path), "scale": scale},
            already_applied=False,
        )
        return {"loaded": True, "commit_id": c.commit_id, "matched_modules": len(deltas)}

    @torch.no_grad()
    def load_ledger_dir(self, ledger_dir: str) -> List[Dict[str, Any]]:
        """Replay the active commit lineage from a saved `weight_lab_ledger.json` directory!"""
        lpath = os.path.join(ledger_dir, "weight_lab_ledger.json")
        if not os.path.isfile(lpath):
            raise FileNotFoundError(f"No weight_lab_ledger.json in {ledger_dir}")
        meta = json.load(open(lpath, encoding="utf-8"))
        commits = meta["commits"]
        # Walk active lineage from c0_base -> head_id
        chain = []
        cur = meta["head_id"]
        while cur is not None and cur in commits:
            chain.append(commits[cur])
            cur = commits[cur].get("parent_id")
        chain.reverse()

        loaded = []
        for entry in chain:
            df = entry.get("delta_file")
            if df:
                fp = os.path.join(ledger_dir, df)
                if os.path.isfile(fp):
                    loaded.append(self.apply_safetensors_implant(fp, label=entry["label"]))
        return loaded

    def rollback(self, steps: int = 1) -> Dict[str, Any]:
        """Bit-for-bit rollback `steps` commits backwards along `WeightVersionTree`."""
        return self.tree.rollback(steps=steps)

    def checkout(self, commit_id: str) -> Dict[str, Any]:
        """Bit-for-bit time-travel to ANY commit (`c0_base` or any prior surgery commit!)."""
        return self.tree.checkout(commit_id)

    def tune_scratchpad(self, **knobs: float) -> Dict[str, float]:
        """Live-adjust Rolling Thought-Note Scratchpad weights (`decay_rate`, `write_strength`, etc.)."""
        return self.mb.rolling_pad.configure(**knobs)

    def start_continuous_session(self, on_user_out: Optional[Callable] = None):
        """Spawn full-duplex `ContinuousCognitiveLoop` (live USER_IN + USER_OUT speech + dual safety)."""
        return self.mb.create_continuous_runtime(tokenizer=self.tok, on_user_out=on_user_out)

    @torch.no_grad()
    def ask(
        self,
        prompt: str,
        use_tools: bool = True,
        max_new_tokens: int = 256,
        max_tool_rounds: int = 3,
        keep_notes: bool = True,
    ) -> Dict[str, Any]:
        """Run one autonomous reasoning + rolling `<note>` + 14-tool co-processor query."""
        item = {
            "id": "interactive",
            "bench": "interactive",
            "prompt": prompt,
            "expected": "",
            "eval_type": "math_str",
        }
        return run_autonomous_problem(
            self.model, self.tok, self.mb, item,
            use_tools=use_tools, max_new_tokens=max_new_tokens, max_tool_rounds=max_tool_rounds,
            keep_notes=keep_notes,
        )

    def run_chat_repl(self, max_new_tokens: int = 256, max_tool_rounds: int = 4) -> None:
        """Interactive console for live tool use, rolling scratchpad inspection/tuning,
        physics micro-sims, and bit-for-bit weight rollback!
        """
        from wsp_tools.wsp_frontier_eval import execute_motherboard_tag

        print("\n=== Inkling-2-Mini Cognitive Runtime Interactive Console ===")
        print("Commands: /notes | /note k: v | /pin k: v | /tune decay_rate=0.95 | /sim ... | /py ... | /history | /rollback | /quit\n")
        py_hist: List[str] = []
        while True:
            try:
                line = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("/quit", "/exit", "quit", "exit"):
                break
            if line == "/notes":
                print("  Knobs :", self.mb.rolling_pad.get_knobs())
                notes = self.mb.rolling_pad.active_notes(top_k=16, include_latent=True)
                print(f"  Active rolling notes ({len(notes)}):")
                for n in notes:
                    print(f"    slot={n['slot']:2d} pin={str(n['pinned']):5s} sal={n['salience']:.3f} | {n['key']}: {n['text']}")
                continue
            if line.startswith("/note ") or line.startswith("/pin "):
                pinned = line.startswith("/pin ")
                body = line.split(" ", 1)[1].strip()
                k, v = (body.split(":", 1) if ":" in body else (f"user_{self.mb.rolling_pad.write_count+1}", body))
                rec = self.mb.rolling_pad.write_note(k.strip(), v.strip(), salience=1.2 if pinned else 1.0, pinned=pinned, decay_existing=False)
                print("  Saved note:", rec)
                continue
            if line.startswith("/tune "):
                kv = {}
                for tok_kv in line[6:].split():
                    if "=" in tok_kv:
                        k, v = tok_kv.split("=", 1)
                        kv[k.strip()] = float(v.strip())
                print("  Updated scratchpad knobs:", self.tune_scratchpad(**kv))
                continue
            if line.startswith("/sim "):
                ok, res = self.mb.micro_sim.run_sim_command(line[5:].strip())
                print(f"  <sim> ok={ok}: {res}")
                continue
            if line.startswith("/py "):
                ok, res = execute_motherboard_tag(self.mb, "py", line[4:].strip(), py_history=py_hist)
                print(f"  <py> ok={ok}: {res}")
                continue
            if line == "/history":
                for h in self.tree.history():
                    print(" ", h)
                continue
            if line.startswith("/rollback"):
                parts = line.split()
                steps = int(parts[1]) if len(parts) > 1 else 1
                print("  Rolled back:", self.rollback(steps=steps))
                continue
            if line.startswith("/checkout "):
                cid = line.split(" ", 1)[1].strip()
                print("  Checked out:", self.checkout(cid))
                continue

            out = self.ask(line, use_tools=True, max_new_tokens=max_new_tokens, max_tool_rounds=max_tool_rounds, keep_notes=True)
            print(f"\nModel> {out['output_tail']}")
            if out["tool_calls"]:
                print(f"  [Tools executed: {len(out['tool_calls'])}] " + " | ".join(f"<{c['tag']}> -> {c['result'][:60]}" for c in out["tool_calls"]))
            active_hdr = self.mb.rolling_pad.format_rolling_notes_block(top_k=4)
            if active_hdr:
                print(f"  {active_hdr}")
            print()

    def close(self) -> None:
        self.mb.detach()


def verify(model_id: str = "./local-model") -> bool:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=== Portable Inkling2CognitiveRuntime Verification ({model_id}, {device}) ===")
    rt = Inkling2CognitiveRuntime.from_pretrained(model_id, dtype=torch.bfloat16, device_map=None)

    # Snapshot pristine base logits before loading any surgical implants
    probe_ids = rt.tok("The capital of France is", return_tensors="pt").input_ids.to(rt.dev)
    rt.mb.arm_in_loop_chain(None)
    with torch.no_grad():
        base_logits = rt.model(input_ids=probe_ids).logits.detach().cpu().clone()

    # Load real saved WeightSurgeryLab ledger from our local dry run!
    dry_ledger = os.path.join(ROOT, "wsp_tools", "inkling2_weight_lab_dryrun", "weight_ledger")
    loaded = rt.load_ledger_dir(dry_ledger) if os.path.isdir(dry_ledger) else []

    # Test rolling scratchpad live knob tuning + physics micro-sim direct check + ask()
    knobs = rt.tune_scratchpad(decay_rate=0.92, write_strength=1.1)
    ok_sim, sim_out = rt.mb.micro_sim.run_sim_command("projectile v0=20, angle=45, g=9.81")
    ans = rt.ask("Compute 12 * 13. End with FINAL: <integer>", use_tools=True, max_new_tokens=48, max_tool_rounds=2)

    # Bit-for-bit rollback to c0_base -> MUST restore exact 0.0e+00 logits!
    rt.checkout("c0_base")
    rt.mb.arm_in_loop_chain(None)
    with torch.no_grad():
        rb_logits = rt.model(input_ids=probe_ids).logits.detach().cpu()
    rb_diff = float((rb_logits - base_logits).abs().max().item())

    ok = (
        len(rt.nullspace_stats) >= 5
        and ok_sim
        and ("40.77" in sim_out)
        and abs(knobs["decay_rate"] - 0.92) < 1e-4
        and rb_diff == 0.0
        and len(loaded) >= 1
    )
    print(f"  5-Ch Nullspace : { {k: round(v, 4) for k, v in rt.nullspace_stats.items()} }")
    print(f"  Loaded ledger  : {loaded}")
    print(f"  Physics sim    : {sim_out} {'OK' if ok_sim else 'FAIL'}")
    print(f"  ask() tail     : {ans['output_tail'][:90]!r} (calls={ans['n_tool_calls']})")
    print(f"  Rollback c0    : max logit diff = {rb_diff:.1e} (must be 0.0!) {'OK' if rb_diff == 0.0 else 'FAIL'}")

    rt.close()
    del rt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def main():
    ap = argparse.ArgumentParser(description="Portable Inkling-2-Mini Cognitive Runtime")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--chat", action="store_true", help="Launch interactive REPL with live tools, rolling notes, micro-sim & rollback!")
    ap.add_argument("--model", default="./local-model")
    ap.add_argument("--ledger", default="", help="Path to saved weight_ledger directory")
    ap.add_argument("--implant", action="append", default=[], help="Optional .safetensors implant(s) to mount on top")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()
    if args.verify:
        sys.exit(0 if verify(args.model) else 1)
    rt = Inkling2CognitiveRuntime.from_pretrained(args.model, device_map="auto" if "inkling" in args.model.lower() else None)
    if args.ledger:
        print("Loaded ledger:", rt.load_ledger_dir(args.ledger))
    for imp in args.implant:
        print("Mounted implant:", rt.apply_safetensors_implant(imp))
    if args.chat:
        rt.run_chat_repl(max_new_tokens=args.max_tokens)
    elif args.prompt:
        print(json.dumps(rt.ask(args.prompt, max_new_tokens=args.max_tokens), indent=2))
    rt.close()


if __name__ == "__main__":
    main()
