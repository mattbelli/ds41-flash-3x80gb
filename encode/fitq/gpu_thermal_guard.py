#!/usr/bin/env python3
"""gpu_thermal_guard.py - Continuous 5-GPU thermal watchdog for serv (3x CMP 170HX) + v100 (2x V100).

Monitors BOTH GPU core temperature and HBM memory temperature (where reported) every 15s across
all 5 cards at all times (H_in capture, H_out Fisher, 5-card encoding, rank-check, and vLLM serving).

Two-tier protection (non-destructive first!):
  - Soft pause (>= SOFT_C, default 80 C): `docker pause` any fitq-* container using that hot GPU
    so compute stops instantly without losing progress; `docker unpause` once that GPU <= RESUME_C (72 C).
  - Hard stop  (>= HARD_C, default 85 C): `docker stop -t 10` any fitq-* / ds41-fitq* container on that
    host and touch `/home/mbelli/cmp-llm-lab/fitq-pilot/STOP` so no new layers start.

Telemetry logged to:
  /home/mbelli/cmp-llm-lab/fitq-pilot/logs/thermal-guard.csv
  /home/mbelli/cmp-llm-lab/fitq-pilot/logs/thermal-guard.log
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/home/mbelli/cmp-llm-lab/fitq-pilot")
LOGS = ROOT / "logs"
CONTAINER_PREFIXES = ("fitq-", "ds41-fitq")


def run_cmd(cmd: list[str], timeout: int = 20) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""


def query_gpus(host: str) -> list[dict]:
    q = "index,temperature.gpu,temperature.memory,power.draw,utilization.gpu,memory.used"
    smi = ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"]
    cmd = smi if host == "serv" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, " ".join(smi)]
    out = run_cmd(cmd, timeout=20)
    rows = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        def fval(s: str) -> float | None:
            try:
                return float(s)
            except ValueError:
                return None
        rows.append({
            "host": host,
            "idx": int(parts[0]) if parts[0].isdigit() else -1,
            "gpu_c": fval(parts[1]),
            "mem_c": fval(parts[2]),
            "watts": parts[3],
            "util": parts[4],
            "mib": parts[5],
        })
    return rows


def list_fitq_containers(host: str) -> list[tuple[str, str]]:
    """Return [(name, status)] for running/paused fitq-* / ds41-fitq* containers on `host`."""
    ps_cmd = "docker ps --format '{{.Names}}\t{{.Status}}'"
    cmd = ["bash", "-c", ps_cmd] if host == "serv" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, ps_cmd]
    out = run_cmd(cmd, timeout=15)
    res = []
    for line in out.splitlines():
        if "\t" not in line:
            continue
        name, status = line.split("\t", 1)
        if any(name.startswith(p) for p in CONTAINER_PREFIXES):
            res.append((name, status))
    return res


def container_matches_gpu(name: str, gpu_idx: int) -> bool:
    """Match per-GPU containers (e.g. fitq-hout-gpu0, fitq-enc-cmp1, fitq-gpu0-L22), or multi-GPU containers."""
    for tok in (f"gpu{gpu_idx}", f"cmp{gpu_idx}"):
        if tok in name:
            return True
    # Multi-GPU serving / rankchk containers without a specific other GPU index
    if not any(f"gpu{j}" in name or f"cmp{j}" in name for j in range(8)):
        return True
    return False


def docker_action(host: str, action: str, name: str) -> None:
    dcmd = ["docker", action, name] if action in ("pause", "unpause") else ["docker", "stop", "-t", "10", name]
    cmd = dcmd if host == "serv" else ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, " ".join(dcmd)]
    run_cmd(cmd, timeout=30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soft-c", type=float, default=80.0, help="pause fitq containers on hot GPU at >= C (default 80)")
    ap.add_argument("--resume-c", type=float, default=72.0, help="unpause once hot GPU cools to <= C (default 72)")
    ap.add_argument("--hard-c", type=float, default=85.0, help="hard-stop containers & touch STOP at >= C (default 85)")
    ap.add_argument("--interval", type=float, default=15.0, help="poll interval seconds (default 15)")
    ap.add_argument("--hosts", default="serv,v100", help="comma-separated hosts to watch")
    A = ap.parse_args()

    LOGS.mkdir(parents=True, exist_ok=True)
    csv_path = LOGS / "thermal-guard.csv"
    log_path = LOGS / "thermal-guard.log"
    if not csv_path.exists():
        csv_path.write_text("ts,host,gpu,gpu_c,mem_c,watts,util,mib,state\n")

    paused: dict[tuple[str, int], set[str]] = {}
    stop_flag = {"stop": False}

    def on_sig(_s, _f):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, on_sig)
    signal.signal(signal.SIGINT, on_sig)

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as lf:
            lf.write(line + "\n")

    hosts = [h.strip() for h in A.hosts.split(",") if h.strip()]
    log(f"THERMAL GUARD ACTIVE hosts={hosts} soft={A.soft_c}C resume={A.resume_c}C hard={A.hard_c}C interval={A.interval}s")

    while not stop_flag["stop"]:
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        csv_lines = []
        for host in hosts:
            gpus = query_gpus(host)
            containers = None
            for g in gpus:
                idx = g["idx"]
                temps = [t for t in (g["gpu_c"], g["mem_c"]) if t is not None]
                peak_t = max(temps) if temps else 0.0
                key = (host, idx)
                state = "ok"

                if peak_t >= A.hard_c:
                    state = "HARD_STOP"
                    if containers is None:
                        containers = list_fitq_containers(host)
                    log(f"HARD THERMAL STOP: {host} GPU {idx} peak={peak_t}C (gpu={g['gpu_c']}C mem={g['mem_c']}C) >= {A.hard_c}C!")
                    (ROOT / "STOP").write_text(f"THERMAL HARD STOP {ts} {host} GPU {idx} {peak_t}C\n")
                    for cname, _st in containers:
                        if container_matches_gpu(cname, idx):
                            docker_action(host, "stop", cname)
                            log(f"  stopped {host}:{cname}")
                    paused.pop(key, None)

                elif peak_t >= A.soft_c:
                    state = "PAUSED"
                    if containers is None:
                        containers = list_fitq_containers(host)
                    for cname, st in containers:
                        if "Paused" not in st and container_matches_gpu(cname, idx):
                            docker_action(host, "pause", cname)
                            paused.setdefault(key, set()).add(cname)
                            log(f"SOFT PAUSE: {host} GPU {idx} peak={peak_t}C (gpu={g['gpu_c']}C mem={g['mem_c']}C) -> paused {cname}")

                elif key in paused and peak_t <= A.resume_c:
                    state = "RESUMED"
                    for cname in sorted(paused.pop(key)):
                        docker_action(host, "unpause", cname)
                        log(f"THERMAL RESUME: {host} GPU {idx} cooled to {peak_t}C <= {A.resume_c}C -> unpaused {cname}")

                elif key in paused:
                    state = "COOLING"

                gc_s = "" if g["gpu_c"] is None else f"{g['gpu_c']:.0f}"
                mc_s = "" if g["mem_c"] is None else f"{g['mem_c']:.0f}"
                csv_lines.append(f"{ts},{host},{idx},{gc_s},{mc_s},{g['watts']},{g['util']},{g['mib']},{state}\n")

        if csv_lines:
            with open(csv_path, "a") as cf:
                cf.writelines(csv_lines)

        for _ in range(int(A.interval)):
            if stop_flag["stop"]:
                break
            time.sleep(1)

    # On clean shutdown, unpause anything we paused so nothing stays wedged
    for (host, idx), names in list(paused.items()):
        for cname in names:
            docker_action(host, "unpause", cname)
            log(f"shutdown: unpaused {host}:{cname}")
    log("THERMAL GUARD STOPPED")


if __name__ == "__main__":
    main()
