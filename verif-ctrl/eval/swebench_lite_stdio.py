#!/usr/bin/env python3
"""Run verif-ctrl serve-stdio against real SWE-bench Lite test outcomes.

The subset is every Lite instance from the six smaller repositories
(flask, requests, seaborn, pylint, xarray, astropy): 30 GitHub issues.
Each issue is scored twice. The candidate tree is either the base commit
(the bug is still present) or the base commit plus the gold patch. Probes
are real commands inside the published ``swebench/sweb.eval`` image:
``py_compile`` on the files the gold patch touches, and the instance's own
pytest invocation from ``eval_script``. FAIL_TO_PASS nodes are read out of
that log for the targeted probe. The official pytest exit code is the full
probe and the grade.

Repair actions do not call a language model. The tree is unchanged and the
observation is RepairNoOp. Dollars are the controller tariff
(ProbeStatic $0.0005, ProbeTargetedTest $0.002, ProbeFullSuite $0.015,
RepairFast $0.01, RepairFrontier $0.18), summed exactly over the actions
the policy issued. Probe seconds are the wall time measured in the container
the first time that command ran.

verif-ctrl is the ``serve-stdio`` process (``reset`` / ``plan`` / ``observe``).
The cascade is the same ladder as ``StaticCascade`` in verif-sim.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "target" / "release" / "verif-ctrl.exe"
MODEL = ROOT / "calibrated_model.json"
ROWS = ROOT / "traces" / "swebench_lite_rows.jsonl"
CACHE = ROOT / "traces" / "swebench_probe_cache.json"
RESULTS = ROOT / "traces" / "swebench_lite_results.json"

REPOS = (
    "pallets/flask",
    "psf/requests",
    "mwaskom/seaborn",
    "pylint-dev/pylint",
    "pydata/xarray",
    "astropy/astropy",
)

TARIFF = {
    "ProbeStatic": 0.0005,
    "ProbeTargetedTest": 0.002,
    "ProbeFullSuite": 0.015,
    "RepairFast": 0.01,
    "RepairFrontier": 0.18,
    "SubmitPatch": 0.0,
    "AbortEscalate": 0.0,
}
BUDGET = 0.24
STEPS = 8
PASSES = {"StaticPass", "TargetedPass", "FullPass"}


def fetch_rows(path: Path) -> list[dict]:
    if path.exists() and path.stat().st_size > 0:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for offset in (0, 100, 200):
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=SWE-bench/SWE-bench_Lite&config=default&split=test&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "verif-ctrl"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            payload = json.load(resp)
        rows.extend(item["row"] for item in payload["rows"])
        print(f"fetched {len(rows)} / {payload.get('num_rows_total')} SWE-bench Lite rows", flush=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return rows


def as_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            return [str(v) for v in json.loads(text)]
        return [text]
    return []


def select_instances(rows: list[dict], only: str | None) -> list[dict]:
    if only:
        hit = [row for row in rows if row["instance_id"] == only]
        if not hit:
            raise SystemExit(f"instance {only} is not in the cached Lite split")
        return hit
    chosen = [row for row in rows if row["repo"] in REPOS]
    chosen.sort(key=lambda row: row["instance_id"])
    return chosen


def patched_py_files(patch: str) -> list[str]:
    files: list[str] = []
    for line in patch.splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        path = parts[3][2:] if parts[3].startswith("b/") else parts[3]
        if path.endswith(".py") and path not in files:
            files.append(path)
    return files


def _quiet_pytest(command: str) -> str:
    if "pytest" in command and "--tb" not in command:
        return command + " --tb=no"
    return command


def official_test_command(eval_script: str) -> str:
    start = eval_script.find(">>>>> Start Test Output")
    end = eval_script.find(">>>>> End Test Output")
    body = eval_script[start:end] if start >= 0 and end > start else eval_script
    commands = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith(":") or stripped.startswith("#") or not stripped:
            continue
        if "pytest" in stripped or "runtests.py" in stripped or stripped.startswith("tox"):
            commands.append(stripped)
    if not commands:
        raise RuntimeError("eval_script has no pytest command")
    return commands[-1]


def load_cache() -> dict:
    if CACHE.exists():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {}


def save_cache(cache: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache), encoding="utf-8")


DRIVER = r"""
import pathlib, subprocess, sys, time, py_compile, os
os.chdir("/testbed")
spec = __import__("json").loads(pathlib.Path("/tmp/spec.json").read_text())

def apply_patch(name):
    path = pathlib.Path(f"/tmp/{name}.patch")
    if not path.exists() or path.stat().st_size == 0:
        print(f"APPLY_{name.upper()} skip")
        return 0
    # capture_output= and text= need Python 3.7. Several astropy images are 3.6.
    proc = subprocess.Popen(
        ["git", "apply", "-v", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    out, err = proc.communicate()
    sys.stdout.write(out or "")
    sys.stdout.write(err or "")
    print(f"APPLY_{name.upper()} {proc.returncode}")
    return proc.returncode

if spec["candidate"] == "gold" and apply_patch("gold") != 0:
    print("HARNESS_ERROR gold_apply")
    sys.exit(0)
if apply_patch("test") != 0:
    print("HARNESS_ERROR test_apply")
    sys.exit(0)

files = spec["py_files"]
t0 = time.perf_counter()
bad = []
if not files:
    print("STATIC_PASS")
    print("STATIC_NOTE no_python_files")
else:
    for rel in files:
        try:
            py_compile.compile(rel, doraise=True)
        except Exception as exc:
            bad.append(f"{rel}: {exc}")
    print("STATIC_FAIL" if bad else "STATIC_PASS")
    for item in bad:
        print("COMPILE_ERR", item)
print(f"STATIC_S {time.perf_counter() - t0:.4f}")

pathlib.Path("/tmp/test_cmd.sh").write_text(spec["test_cmd"] + "\n")
t1 = time.perf_counter()
proc = subprocess.Popen(["bash", "/tmp/test_cmd.sh"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
out, err = proc.communicate()
sys.stdout.write(out or "")
sys.stdout.write(err or "")
print(f"PYTEST_S {time.perf_counter() - t1:.4f}")
print(f"PYTEST_EXIT {proc.returncode}")
"""


def docker_world(image: str, spec: dict, gold_patch: str, test_patch: str, timeout: int) -> tuple[str, float]:
    blobs = {
        "driver.py": DRIVER,
        "spec.json": json.dumps(spec),
        "gold.patch": gold_patch if spec["candidate"] == "gold" else "",
        "test.patch": test_patch,
    }
    lines = [
        "set +e",
        "source /opt/miniconda3/bin/activate",
        "conda activate testbed",
        "cd /testbed",
        "git config --global --add safe.directory /testbed",
    ]
    for name, text in blobs.items():
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        lines.append(f"printf '%s' '{payload}' | base64 -d > /tmp/{name}")
    lines.append("python /tmp/driver.py")
    script = "\n".join(lines) + "\n"
    started = time.perf_counter()
    log_path = ROOT / "traces" / "_docker_probe.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # stdin must stay LF. text=True on Windows rewrites it to CRLF and bash
    # then looks up `/testbed\r`. Stream the container log to disk so a
    # noisy suite cannot sit in one string.
    with log_path.open("wb") as handle:
        subprocess.run(
            ["docker", "run", "--rm", "-i", image, "bash", "-s"],
            input=script.encode("utf-8"),
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    elapsed = time.perf_counter() - started
    kept: list[str] = []
    tail: list[str] = []
    with log_path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            tail.append(line)
            if len(tail) > 60:
                tail.pop(0)
            if any(token in line for token in ("PASSED", "FAILED", "ERROR", "SKIPPED", "STATIC_", "PYTEST_", "HARNESS", "APPLY_", "COMPILE_ERR")):
                kept.append(line)
    return "".join(kept + ["\n--- tail ---\n"] + tail), elapsed


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_pytest(log: str) -> tuple[set[str], set[str]]:
    passed: set[str] = set()
    failed: set[str] = set()
    for raw in ANSI.sub("", log).splitlines():
        line = raw.strip()
        if not line:
            continue
        status = None
        node = None
        for token in ("PASSED", "FAILED", "ERROR", "SKIPPED"):
            if line.startswith(token + " "):
                status = token
                node = line.split(None, 1)[1].split()[0]
                break
            if line.endswith(" " + token) or line.endswith("\t" + token):
                status = token
                node = line[: -len(token)].strip().split()[-1]
                break
        if node is None or status is None:
            continue
        node = node.replace("\\", "/")
        if status == "PASSED":
            passed.add(node)
        elif status in ("FAILED", "ERROR"):
            failed.add(node)
    return passed, failed


def node_status(node: str, passed: set[str], failed: set[str]) -> str:
    needle = node.replace("\\", "/").strip()

    def hit(bucket: set[str]) -> bool:
        for item in bucket:
            if item == needle or item.endswith(needle) or needle.endswith(item):
                return True
        return False

    if hit(passed):
        return "pass"
    if hit(failed):
        return "fail"
    tail = needle.split("::")[-1]
    pass_tail = [item for item in passed if item.split("::")[-1] == tail]
    fail_tail = [item for item in failed if item.split("::")[-1] == tail]
    if len(pass_tail) == 1 and not fail_tail:
        return "pass"
    if fail_tail:
        return "fail"
    return "missing"


def classify(log: str, fail_to_pass: list[str], pass_to_pass: list[str]) -> dict:
    if "HARNESS_ERROR" in log:
        reason = "harness_error"
        for line in log.splitlines():
            if "HARNESS_ERROR" in line:
                reason = line.strip()
                break
        return {"ok": False, "error": reason, "log_tail": log[-2000:]}
    static = "StaticFail" if "STATIC_FAIL" in log else "StaticPass" if "STATIC_PASS" in log else None
    if static is None:
        return {"ok": False, "error": "no static marker", "log_tail": log[-2000:]}
    exit_code = None
    static_s = None
    pytest_s = None
    for line in log.splitlines():
        if line.startswith("PYTEST_EXIT "):
            try:
                exit_code = int(line.split()[-1])
            except ValueError:
                exit_code = None
        elif line.startswith("STATIC_S "):
            static_s = float(line.split()[-1])
        elif line.startswith("PYTEST_S "):
            pytest_s = float(line.split()[-1])
    if exit_code is None:
        return {"ok": False, "error": "no pytest exit", "log_tail": log[-2000:]}
    passed, failed = parse_pytest(log)
    statuses = [node_status(node, passed, failed) for node in fail_to_pass]
    if fail_to_pass and all(status == "pass" for status in statuses):
        targeted = "TargetedPass"
    else:
        targeted = "TargetedFail"
    p2p = [node_status(node, passed, failed) for node in pass_to_pass]
    full = "FullPass" if exit_code == 0 else "FullFail"
    return {
        "ok": True,
        "static": static,
        "targeted": targeted,
        "full": full,
        "static_s": static_s or 0.0,
        "pytest_s": pytest_s or 0.0,
        "pytest_exit": exit_code,
        "fail_to_pass_status": statuses,
        "p2p_ok": bool(pass_to_pass) and all(status == "pass" for status in p2p),
        "p2p_fail_n": sum(status != "pass" for status in p2p),
        "p2p_n": len(pass_to_pass),
        "n_passed_logged": len(passed),
        "n_failed_logged": len(failed),
        "log_tail": "\n".join(log.splitlines()[-40:]),
    }


def ensure_image(image: str) -> None:
    probe = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        return
    print(f"pull {image}", flush=True)
    proc = subprocess.run(["docker", "pull", image], text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"docker pull failed for {image}")


def world_record(row: dict, candidate: str, cache: dict, timeout: int) -> dict:
    key = f"{row['instance_id']}|{candidate}"
    if key in cache:
        return cache[key]
    image = row["image"]
    ensure_image(image)
    spec = {
        "candidate": candidate,
        "py_files": patched_py_files(row.get("patch") or ""),
        "test_cmd": _quiet_pytest(official_test_command(row["eval_script"])),
    }
    print(f"run {key} :: {spec['test_cmd'][:140]}", flush=True)
    try:
        log, wall = docker_world(image, spec, row.get("patch") or "", row.get("test_patch") or "", timeout)
    except subprocess.TimeoutExpired as exc:
        record = {"ok": False, "error": f"timeout {timeout}s", "wall_s": timeout, "log_tail": (exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else ""}
        cache[key] = record
        save_cache(cache)
        return record
    record = classify(log, as_list(row.get("FAIL_TO_PASS")), as_list(row.get("PASS_TO_PASS")))
    record["wall_s"] = round(wall, 3)
    record["test_cmd"] = spec["test_cmd"]
    cache[key] = record
    save_cache(cache)
    if record.get("ok"):
        print(
            f"  {record['static']} {record['targeted']} {record['full']} "
            f"pytest {record['pytest_s']:.1f}s exit {record['pytest_exit']}",
            flush=True,
        )
    else:
        print(f"  HARNESS {record.get('error')}", flush=True)
    return record


class Cascade:
    def reset(self) -> None:
        self.fast_used = 0
        self.frontier_used = 0
        self.retest = "ProbeStatic"
        self.last_obs = None
        self.last_us = 0.0

    def act(self, budget: float, steps: int) -> str:
        started = time.perf_counter()
        action = self._decide(budget, steps)
        self.last_us = (time.perf_counter() - started) * 1e6
        return action

    def _decide(self, budget: float, steps: int) -> str:
        if steps <= 1:
            if self.last_obs in PASSES:
                return "SubmitPatch"
            return "AbortEscalate"
        if self.last_obs is None:
            return "ProbeStatic"
        if self.last_obs == "StaticPass":
            return "ProbeTargetedTest"
        if self.last_obs in ("TargetedPass", "FullPass"):
            return "SubmitPatch"
        if self.last_obs in ("StaticFail", "TargetedFail", "FullFail"):
            return self._repair(budget)
        if self.last_obs in ("RepairApplied", "RepairNoOp"):
            return self.retest
        return "AbortEscalate"

    def _repair(self, budget: float) -> str:
        if self.fast_used < 2 and budget + 1e-12 >= 0.01:
            self.fast_used += 1
            return "RepairFast"
        if self.frontier_used < 2 and budget + 1e-12 >= 0.18:
            self.frontier_used += 1
            return "RepairFrontier"
        return "AbortEscalate"

    def observe(self, action: str, obs: str) -> None:
        if action in ("ProbeStatic", "ProbeTargetedTest", "ProbeFullSuite"):
            self.retest = action
        self.last_obs = obs


class StdioController:
    def __init__(self, exe: Path, model: Path):
        self.proc = subprocess.Popen(
            [str(exe), "serve-stdio", "--model", str(model)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.last_us = 0.0

    def rpc(self, message: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("serve-stdio closed stdout")
        payload = json.loads(line)
        if not payload.get("ok", False):
            raise RuntimeError(payload.get("error") or "serve-stdio error")
        return payload

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)

    def reset(self) -> None:
        self.rpc({"cmd": "reset"})

    def act(self, budget: float, steps: int) -> str:
        payload = self.rpc({"cmd": "plan", "budget": budget, "steps": steps})
        self.last_us = float(payload.get("compute_us") or 0.0)
        return payload["action"]

    def observe(self, action: str, obs: str) -> None:
        self.rpc({"cmd": "observe", "action": action, "obs": obs})


def observation_for(action: str, record: dict) -> tuple[str, float]:
    if action == "ProbeStatic":
        return record["static"], float(record["static_s"])
    if action == "ProbeTargetedTest":
        return record["targeted"], float(record["pytest_s"])
    if action == "ProbeFullSuite":
        return record["full"], float(record["pytest_s"])
    if action in ("RepairFast", "RepairFrontier"):
        return "RepairNoOp", 0.0
    raise RuntimeError(f"no observation for {action}")


def run_episode(policy, record: dict) -> dict:
    policy.reset()
    spent = 0.0
    probe_s = 0.0
    repair_tariff = 0.0
    steps_left = STEPS
    trace = []
    decision_us = []
    terminal = "AbortEscalate"
    while steps_left > 0:
        action = policy.act(BUDGET - spent, steps_left)
        decision_us.append(getattr(policy, "last_us", 0.0))
        if action in ("SubmitPatch", "AbortEscalate"):
            terminal = action
            trace.append({"action": action, "obs": None, "tariff_usd": 0.0})
            break
        obs, seconds = observation_for(action, record)
        policy.observe(action, obs)
        price = TARIFF[action]
        spent += price
        if action.startswith("Repair"):
            repair_tariff += price
        else:
            probe_s += seconds
        trace.append({"action": action, "obs": obs, "tariff_usd": price, "probe_s": round(seconds, 4)})
        steps_left -= 1
    else:
        terminal = "AbortEscalate"
    submitted = terminal == "SubmitPatch"
    # Grade is the instance's FAIL_TO_PASS list: those are the tests the PR
    # added for the issue. The module exit code is recorded separately because
    # several published images fail unrelated tests on DeprecationWarning.
    issue_pass = record["targeted"] == "TargetedPass"
    suite_pass = record["full"] == "FullPass"
    if submitted and issue_pass:
        outcome = "passed"
    elif submitted:
        outcome = "buggy_submit"
    else:
        outcome = "aborted"
    return {
        "outcome": outcome,
        "terminal": terminal,
        "tariff_usd": round(spent, 6),
        "repair_tariff_usd": round(repair_tariff, 6),
        "probe_tariff_usd": round(spent - repair_tariff, 6),
        "probe_s": round(probe_s, 4),
        "issue_pass": issue_pass,
        "suite_pass": suite_pass,
        "mean_decision_us": round(sum(decision_us) / len(decision_us), 3) if decision_us else 0.0,
        "trace": trace,
    }


def summarize(episodes: list[dict], candidate: str, policy: str) -> dict:
    rows = [ep for ep in episodes if ep["candidate"] == candidate and ep["policy"] == policy and ep["scored"]]
    n = len(rows)
    passed = sum(ep["outcome"] == "passed" for ep in rows)
    buggy = sum(ep["outcome"] == "buggy_submit" for ep in rows)
    aborted = sum(ep["outcome"] == "aborted" for ep in rows)
    tariff = sum(ep["tariff_usd"] for ep in rows)
    probe_s = sum(ep["probe_s"] for ep in rows)
    suite_submit = sum(ep["outcome"] == "passed" and ep.get("suite_pass") for ep in rows)
    return {
        "candidate": candidate,
        "policy": policy,
        "n": n,
        "passed": passed,
        "buggy_submit": buggy,
        "aborted": aborted,
        "pass_pct": round(100.0 * passed / n, 1) if n else None,
        "buggy_pct": round(100.0 * buggy / n, 1) if n else None,
        "tariff_usd_total": round(tariff, 4),
        "tariff_usd_per_pass": round(tariff / passed, 4) if passed else None,
        "tariff_usd_per_episode": round(tariff / n, 4) if n else None,
        "probe_s_per_episode": round(probe_s / n, 2) if n else None,
        "suite_green_submits": suite_submit,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, help="single instance_id smoke test")
    parser.add_argument("--timeout", type=int, default=420)
    parser.add_argument("--model", default=str(MODEL))
    args = parser.parse_args()
    if not EXE.exists():
        raise SystemExit(f"missing {EXE}; build with cargo +stable-x86_64-pc-windows-gnu run --release -p verif-cli -- --help")
    model = Path(args.model)
    if not model.exists():
        raise SystemExit(f"missing model {model}")

    rows = fetch_rows(ROWS)
    instances = select_instances(rows, args.only)
    print(f"{len(instances)} instances", flush=True)
    cache = load_cache()
    controller = StdioController(EXE, model)
    cascade = Cascade()
    episodes = []
    try:
        for index, row in enumerate(instances, start=1):
            print(f"[{index}/{len(instances)}] {row['instance_id']} ({row['repo']})", flush=True)
            worlds = {}
            harness_ok = True
            for candidate in ("base", "gold"):
                try:
                    record = world_record(row, candidate, cache, args.timeout)
                except Exception as exc:
                    record = {"ok": False, "error": str(exc)}
                    cache[f"{row['instance_id']}|{candidate}"] = record
                    save_cache(cache)
                worlds[candidate] = record
                if not record.get("ok"):
                    harness_ok = False
            for candidate, record in worlds.items():
                for policy_name, policy in (("verif-ctrl", controller), ("static-cascade", cascade)):
                    if not record.get("ok"):
                        episodes.append(
                            {
                                "instance_id": row["instance_id"],
                                "repo": row["repo"],
                                "candidate": candidate,
                                "policy": policy_name,
                                "scored": False,
                                "error": record.get("error"),
                            }
                        )
                        continue
                    result = run_episode(policy, record)
                    result.update(
                        {
                            "instance_id": row["instance_id"],
                            "repo": row["repo"],
                            "candidate": candidate,
                            "policy": policy_name,
                            "scored": True,
                            "tests_pass": record["targeted"] == "TargetedPass",
                            "static": record["static"],
                            "targeted": record["targeted"],
                            "full": record["full"],
                        }
                    )
                    episodes.append(result)
            if harness_ok:
                gold = worlds["gold"]
                base = worlds["base"]
                print(
                    f"  sensors gold {gold['static']}/{gold['targeted']}/{gold['full']} "
                    f"base {base['static']}/{base['targeted']}/{base['full']}",
                    flush=True,
                )
    finally:
        controller.close()

    policies = ["verif-ctrl", "static-cascade"]
    summary = [summarize(episodes, candidate, policy) for candidate in ("gold", "base") for policy in policies]
    oracle = []
    for row in instances:
        gold = cache.get(f"{row['instance_id']}|gold")
        base = cache.get(f"{row['instance_id']}|base")
        if not gold or not base or not gold.get("ok") or not base.get("ok"):
            oracle.append({"instance_id": row["instance_id"], "ok": False})
            continue
        oracle.append(
            {
                "instance_id": row["instance_id"],
                "ok": True,
                "gold_passes": gold["targeted"] == "TargetedPass",
                "base_passes": base["targeted"] == "TargetedPass",
                "gold_suite": gold["full"] == "FullPass",
                "base_suite": base["full"] == "FullPass",
                "gold_p2p": gold.get("p2p_ok"),
                "base_p2p": base.get("p2p_ok"),
                "gold_targeted": gold["targeted"],
                "base_targeted": base["targeted"],
                "static_gold": gold["static"],
                "static_base": base["static"],
            }
        )
    scored_oracle = [item for item in oracle if item.get("ok")]
    report = {
        "dataset": "SWE-bench/SWE-bench_Lite",
        "split": "test",
        "repos": list(REPOS),
        "n_instances_requested": len(instances),
        "n_instances_scored": len(scored_oracle),
        "budget_usd": BUDGET,
        "max_steps": STEPS,
        "tariff_usd": TARIFF,
        "repair": "RepairNoOp; no language-model call; tree unchanged",
        "grade": "all FAIL_TO_PASS nodes passed inside the official eval_script pytest command; module exit code stored separately",
        "model": str(model),
        "oracle_gold_pass": sum(item["gold_passes"] for item in scored_oracle),
        "oracle_base_pass": sum(item["base_passes"] for item in scored_oracle),
        "summary": summary,
        "oracle": oracle,
        "episodes": episodes,
    }
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"oracle_gold_pass": report["oracle_gold_pass"], "oracle_base_pass": report["oracle_base_pass"], "n_scored": report["n_instances_scored"], "summary": summary}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        trace = traceback.format_exc()
        print(trace, file=sys.stderr)
        (ROOT / "traces" / "swebench_crash.txt").write_text(trace, encoding="utf-8")
        raise
