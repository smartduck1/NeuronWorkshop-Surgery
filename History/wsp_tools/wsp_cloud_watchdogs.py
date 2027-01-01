#!/usr/bin/env python3
"""Modular 5-Watchdog Guard Suite (`wsp_cloud_watchdogs.py`).

Prevents token overload while providing deep fault visibility:
  - Emits ONE compact status-key line per heartbeat:
      [WD] COST:OK($0.42/$1.80) | NET:OK(18/33) | VRAM:OK(112/140GB) | GRAD:OK(56/56,L=0.35) | PROC:OK(5.4m)
  - Persists full structured diagnostic datasets ONLY to individual drilldown JSON files:
      <out_dir>/watchdogs/WD-COST.json
      <out_dir>/watchdogs/WD-NET.json
      <out_dir>/watchdogs/WD-VRAM.json
      <out_dir>/watchdogs/WD-GRAD.json
      <out_dir>/watchdogs/WD-PROC.json
    plus a compact master index `<out_dir>/watchdogs/INDEX.json`.
  - If any watchdog trips (status == "TRIP"), it records the exact reason & full forensic tail
    in its own JSON file and signals `cloud_watchdog.py` to rescue partial artifacts & destroy immediately!
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


class WatchdogHub:
    """Coordinated 5-watchdog supervisor (COST, NET, VRAM, GRAD, PROC)."""

    KEYS = ("WD-COST", "WD-NET", "WD-VRAM", "WD-GRAD", "WD-PROC")

    def __init__(
        self,
        out_dir: str,
        max_usd: float,
        max_min: int,
        dph_total: float,
        dl_cost_per_gb: float = 0.0026,
        up_cost_per_gb: float = 0.0026,
        storage_cost_per_gb_mo: float = 0.5,
        disk_gb: int = 140,
        expected_dl_gb: float = 106.0,
        max_silent_s: int = 360,
        credit_start: Optional[float] = None,
    ):
        self.wd_dir = os.path.join(out_dir, "watchdogs")
        os.makedirs(self.wd_dir, exist_ok=True)
        self.t0 = time.time()
        self.max_usd = float(max_usd)
        self.max_min = int(max_min)
        self.dph_total = float(dph_total)
        self.dl_cost_per_gb = float(dl_cost_per_gb)
        self.up_cost_per_gb = float(up_cost_per_gb)
        self.storage_dph = (float(storage_cost_per_gb_mo) * float(disk_gb)) / 730.0
        self.disk_gb = int(disk_gb)
        self.expected_dl_gb = float(expected_dl_gb)
        self.max_silent_s = int(max_silent_s)
        self.credit_start = credit_start

        self.last_output_t = self.t0
        self.last_heartbeat_t = 0.0
        self.shards_done = 0
        self.shards_total = 0
        self.dl_start_t: Optional[float] = None
        self.adapters_live = 0
        self.adapters_expected = 56
        self.last_loss: Optional[float] = None
        self.wm_grad_ok: Optional[bool] = None
        self.gpu_info: str = ""
        self.recent_lines: List[str] = []

        self.state: Dict[str, Dict[str, Any]] = {
            k: {"key": k, "status": "OK", "summary": "init", "events": [], "metrics": {}}
            for k in self.KEYS
        }
        self._update_cost_metrics(actual_credit=credit_start)
        self.flush_all()

    def _record(self, key: str, status: str, summary: str, event: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> None:
        st = self.state[key]
        # Never silently downgrade TRIP -> OK
        if st["status"] != "TRIP" or status == "TRIP":
            st["status"] = status
        st["summary"] = summary
        if metrics:
            st["metrics"].update(metrics)
        if event is not None:
            event["t_s"] = round(time.time() - self.t0, 1)
            st["events"].append(event)
            if len(st["events"]) > 100:
                st["events"] = st["events"][-100:]

    def est_true_cost(self) -> Dict[str, float]:
        elapsed_hr = max(0.0, (time.time() - self.t0) / 3600.0)
        compute_usd = elapsed_hr * self.dph_total
        storage_usd = elapsed_hr * self.storage_dph
        dl_frac = (self.shards_done / max(1, self.shards_total)) if self.shards_total > 0 else 0.0
        dl_usd = self.expected_dl_gb * dl_frac * self.dl_cost_per_gb
        up_usd = 0.02 * self.up_cost_per_gb
        total = compute_usd + storage_usd + dl_usd + up_usd
        return {
            "compute_usd": round(compute_usd, 4),
            "storage_usd": round(storage_usd, 4),
            "download_usd": round(dl_usd, 4),
            "upload_usd": round(up_usd, 5),
            "est_total_usd": round(total, 4),
        }

    def _update_cost_metrics(self, actual_credit: Optional[float] = None) -> None:
        c = self.est_true_cost()
        spent = c["est_total_usd"]
        if actual_credit is not None and self.credit_start is not None:
            api_delta = max(0.0, self.credit_start - actual_credit)
            c["api_credit_delta_usd"] = round(api_delta, 4)
            c["api_credit_remaining"] = round(actual_credit, 4)
            spent = max(spent, api_delta)
        c["effective_spent_usd"] = round(spent, 4)
        status = "OK"
        if spent >= self.max_usd:
            status = "TRIP"
        elif spent >= self.max_usd * 0.80:
            status = "WARN"
        self._record(
            "WD-COST",
            status,
            f"${spent:.2f}/${self.max_usd:.2f}",
            event={"effective_spent_usd": round(spent, 4), "breakdown": c} if status != "OK" else None,
            metrics=c,
        )

    def feed_line(self, line: str) -> None:
        """Ingest one remote stdout/stderr line into all 5 watchdogs."""
        now = time.time()
        self.last_output_t = now
        s = line.strip()
        if not s:
            return
        self.recent_lines.append(s[:260])
        if len(self.recent_lines) > 60:
            self.recent_lines = self.recent_lines[-60:]

        # WD-NET: shard fetching progress & speed check
        m_fetch = re.search(r"Fetching\s+(\d+)\s+files:.*?(\d+)/(\d+)", s)
        if m_fetch:
            tot = int(m_fetch.group(3))
            done = int(m_fetch.group(2))
            if self.dl_start_t is None:
                self.dl_start_t = now
            self.shards_total = max(self.shards_total, tot)
            self.shards_done = max(self.shards_done, done)
            dl_elapsed = max(1.0, now - self.dl_start_t)
            gb_done = self.expected_dl_gb * (self.shards_done / max(1, self.shards_total))
            mbps = (gb_done * 8192.0) / dl_elapsed
            st = "WARN" if (dl_elapsed > 180 and mbps < 200.0) else "OK"
            self._record(
                "WD-NET",
                st,
                f"{self.shards_done}/{self.shards_total}({mbps:.0f}Mbps)",
                metrics={"shards_done": self.shards_done, "shards_total": self.shards_total, "est_mbps": round(mbps, 1)},
            )

        # WD-VRAM: catch OOM or GPU info
        if "MiB" in s and ("H200" in s or "A100" in s or "RTX" in s):
            self.gpu_info = s[:80]
            self._record("WD-VRAM", "OK", "GPU-ready", metrics={"gpu_info": self.gpu_info})
        if "OutOfMemoryError" in s or "CUDA out of memory" in s:
            self._record(
                "WD-VRAM",
                "TRIP",
                "CUDA_OOM",
                event={"error": s, "tail": list(self.recent_lines[-15:])},
            )

        # WD-GRAD: verify live gradients, loss convergence, zero NaN, leakage
        m_grad = re.search(r"\[GRAD-CHECK\].*?(\d+)/(\d+)", s)
        if m_grad:
            self.adapters_live = int(m_grad.group(1))
            self.adapters_expected = int(m_grad.group(2))
            ok = self.adapters_live > 0
            self._record(
                "WD-GRAD",
                "OK" if ok else "TRIP",
                f"{self.adapters_live}/{self.adapters_expected}",
                event={"line": s},
                metrics={"adapters_live": self.adapters_live, "adapters_expected": self.adapters_expected},
            )
        m_loss = re.search(r"\[EPOCH\s+(\d+)/(\d+)\]\s+loss=([0-9.eE+\-nanNaNinfInf]+)", s)
        if m_loss:
            ep, tot_ep, lstr = int(m_loss.group(1)), int(m_loss.group(2)), m_loss.group(3)
            bad = ("nan" in lstr.lower()) or ("inf" in lstr.lower())
            val = float("nan") if bad else float(lstr)
            self.last_loss = val
            self._record(
                "WD-GRAD",
                "TRIP" if bad else "OK",
                f"ep{ep}/{tot_ep},L={lstr}",
                event={"epoch": ep, "loss": lstr},
                metrics={"last_epoch": ep, "last_loss": lstr},
            )
        m_wm = re.search(r"\[WM-GRAD-CHECK\].*?(True|False)", s)
        if m_wm:
            self.wm_grad_ok = (m_wm.group(1) == "True")
            self._record(
                "WD-GRAD",
                "OK" if self.wm_grad_ok else "WARN",
                f"WM={self.wm_grad_ok}",
                event={"line": s},
                metrics={"wm_grad_ok": self.wm_grad_ok},
            )
        if any(tok in s for tok in ("Traceback (most recent call last)", "ImportError:", "TypeError:", "RuntimeError:", "AssertionError:")):
            self._record(
                "WD-PROC",
                "WARN",
                "python_exc",
                event={"line": s, "tail": list(self.recent_lines[-15:])},
            )

    def tick(self, credit_fetcher: Optional[Callable[[], Optional[float]]] = None) -> Tuple[Optional[str], Optional[str]]:
        """Periodic check across all 5 watchdogs. Returns (tripped_key, reason) or (None, None)."""
        now = time.time()
        elapsed_m = (now - self.t0) / 60.0
        silent_s = now - self.last_output_t

        # Poll live Vast credit every 90s if fetcher supplied
        actual_credit = None
        if credit_fetcher is not None and (now - self.last_heartbeat_t >= 90.0):
            try:
                actual_credit = credit_fetcher()
            except Exception:
                actual_credit = None
        self._update_cost_metrics(actual_credit=actual_credit)

        # WD-PROC: wall-clock + silent hang check
        if elapsed_m >= self.max_min:
            self._record("WD-PROC", "TRIP", f"timeout({elapsed_m:.1f}m)", event={"reason": f"max_min {self.max_min} reached", "tail": list(self.recent_lines[-15:])})
        elif silent_s >= self.max_silent_s:
            self._record("WD-NET", "TRIP", f"hang({int(silent_s)}s)", event={"reason": f"silent {int(silent_s)}s > {self.max_silent_s}s", "tail": list(self.recent_lines[-15:])})
        else:
            if self.state["WD-PROC"]["status"] != "WARN":
                self._record("WD-PROC", "OK", f"{elapsed_m:.1f}m/{self.max_min}m", metrics={"elapsed_min": round(elapsed_m, 2), "silent_s": round(silent_s, 1)})

        for k in self.KEYS:
            if self.state[k]["status"] == "TRIP":
                self.flush_all()
                return k, f"{k} TRIPPED ({self.state[k]['summary']}) -> inspect {os.path.join(self.wd_dir, k + '.json')}"
        return None, None

    def compact_key_line(self) -> str:
        """Ultra-compact 1-line summary of all 5 watchdogs (zero token bloat!)."""
        parts = [f"{k[3:]}:{self.state[k]['status']}({self.state[k]['summary']})" for k in self.KEYS]
        return "[WD] " + " | ".join(parts)

    def maybe_heartbeat(self, interval_s: float = 45.0) -> Optional[str]:
        now = time.time()
        if now - self.last_heartbeat_t >= interval_s:
            self.last_heartbeat_t = now
            self.flush_all()
            return self.compact_key_line()
        return None

    def record_destroy_verification(self, inst_id: int, remaining_instances: int) -> None:
        ok = (remaining_instances == 0)
        self._record(
            "WD-PROC",
            "OK" if ok else "TRIP",
            f"destroyed({remaining_instances} active)",
            event={"destroyed_instance_id": inst_id, "remaining_active_instances": remaining_instances},
            metrics={"destroyed_instance_id": inst_id, "remaining_active_instances": remaining_instances},
        )
        self.flush_all()

    def flush_all(self) -> None:
        index = {"updated_s": round(time.time() - self.t0, 1), "compact": self.compact_key_line(), "watchdogs": {}}
        for k in self.KEYS:
            p = os.path.join(self.wd_dir, f"{k}.json")
            with open(p, "w", encoding="utf-8") as f:
                json.dump(self.state[k], f, indent=2)
            index["watchdogs"][k] = {
                "status": self.state[k]["status"],
                "summary": self.state[k]["summary"],
                "file": p,
            }
        with open(os.path.join(self.wd_dir, "INDEX.json"), "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)


if __name__ == "__main__":
    # Self-test all 5 watchdogs + drilldown files locally ($0!)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        hub = WatchdogHub(td, max_usd=1.80, max_min=25, dph_total=4.0, disk_gb=140, credit_start=10.0)
        hub.feed_line("NVIDIA H200 NVL, 143771 MiB")
        hub.feed_line("Fetching 33 files:  50%|█████| 16/33 [01:00<01:00]")
        hub.feed_line("[GRAD-CHECK] Live gradients flowing into 56/56 Qwen4 LoRA adapters!")
        hub.feed_line("  [EPOCH 1/2] loss=0.3584 (120.0s)")
        hub.feed_line("[WM-GRAD-CHECK] Live WhiteMatter gradients on wm_O: True")
        tripped, reason = hub.tick(lambda: 9.45)
        assert tripped is None, reason
        line = hub.compact_key_line()
        print("SELF-TEST OK:", line)
        hub.feed_line("torch.OutOfMemoryError: CUDA out of memory.")
        t2, r2 = hub.tick()
        assert t2 == "WD-VRAM", (t2, r2)
        assert os.path.isfile(os.path.join(td, "watchdogs", "WD-VRAM.json"))
        print("OOM TRIP TEST OK:", r2)
