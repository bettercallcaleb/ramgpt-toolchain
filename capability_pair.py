"""Managed, bounded local GGUF capability evaluation using the native runner."""
import fcntl
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import evidence
import heretic_live
import native_bridge
import runtime
import runtime_opt
from registry import Registry, digest, fingerprint, read_json

SCHEMA = "ramgpt-managed-capability-pair-v1"

def prepare(args):
    native = Path(args.native).expanduser().resolve(strict=True)
    out = Path(args.out).expanduser().resolve()
    if out.is_relative_to(native):
        raise ValueError("Output must be outside the native checkout")
    if not runtime.UUID.fullmatch(args.gpu_uuid):
        raise ValueError("Require one GPU UUID")
    for value, low, high in ((args.context, 1024, 131072), (args.port, 1024, 65535),
                             (args.max_tokens, 1, 8192), (args.timeout, 1, 600)):
        if not low <= value <= high:
            raise ValueError("Invalid runtime or output cap")
    if args.max_tokens >= args.context:
        raise ValueError("Output cap must be smaller than context")
    if len(set(args.suites)) != len(args.suites):
        raise ValueError("Duplicate suite")
    if args.limit_per_suite is not None and args.limit_per_suite < 1:
        raise ValueError("Invalid suite limit")
    suites = {s: min(heretic_live.SUITES[s][1], args.limit_per_suite)
              if args.limit_per_suite is not None else heretic_live.SUITES[s][1]
              for s in args.suites}
    count = 2 * sum(suites.values())
    if count > args.max_requests or count * args.max_tokens > args.max_completion_tokens:
        raise ValueError("Explicit request or completion-token ceiling exceeded")
    refs = {label: fingerprint(getattr(args, label), "model") for label in ("base", "variant")}
    if refs["base"]["sha256"] == refs["variant"]["sha256"]:
        raise ValueError("Require two distinct model artifacts")
    binary = fingerprint(args.runtime, "runtime")
    if Path(binary["path"]).name != "llama-server" or not os.access(binary["path"], os.X_OK):
        raise ValueError("Expected executable llama-server")
    for ref in (*refs.values(), binary):
        if Path(ref["path"]).is_relative_to(out):
            raise ValueError("Inputs must be outside the output directory")
    dep_paths = set(runtime_opt.dependencies(binary["path"]))
    dep_paths.update(str(p.resolve(strict=True)) for p in Path(binary["path"]).parent.glob("*.so*") if p.is_file())
    deps = [fingerprint(p, "runtime_dependency") for p in sorted(dep_paths)]
    engine = {name: heretic_live.sha(Path(__file__).with_name(name)) for name in ("capability_pair.py", "heretic_live.py", "runtime.py", "runtime_opt.py", "native_bridge.py")}
    return {"schema": SCHEMA, "models": refs, "runtime": binary, "dependencies": deps, "engine": engine,
            "native": str(native), "native_source": {s: heretic_live.source_id(native, s) for s in suites},
            "suites": suites, "suite_order": args.suites, "gpu_uuid": args.gpu_uuid,
            "context": args.context, "kv": args.kv, "port": args.port, "max_tokens": args.max_tokens,
            "effort": args.effort, "timeout": args.timeout, "max_requests": args.max_requests,
            "max_completion_tokens": args.max_completion_tokens,
            "planned_requests": count, "planned_max_completion_tokens": count * args.max_tokens,
            "scope": "Normal capability suites only; local GGUF artifacts; suite-level resume; per-invocation caps."}

def check_inputs(plan):
    for r in (*plan["models"].values(), plan["runtime"], *plan["dependencies"]):
        if fingerprint(r["path"], r["role"]) != r:
            raise ValueError("Input changed: " + r["path"])
    native = Path(plan["native"])
    for s, expected in plan["native_source"].items():
        if heretic_live.source_id(native, s) != expected:
            raise ValueError("Native source changed")

def server_args(plan, label):
    return [plan["runtime"]["path"], "-m", plan["models"][label]["path"], "--alias", "model",
            "--host", "127.0.0.1", "--port", str(plan["port"]), "-c", str(plan["context"]),
            "-np", "1", "-ngl", "999", "--jinja", "--no-webui", "--seed", "602",
            "--cache-type-k", plan["kv"], "--cache-type-v", plan["kv"], "--flash-attn", "on",
            "--batch-size", "256", "--ubatch-size", "128", "--fit", "off", "--device", "CUDA0", "--no-context-shift"]

def completed(path, plan, label, suite):
    receipt_path = path / "managed.json"
    if not receipt_path.exists():
        return False
    receipt = read_json(receipt_path)
    manifest = read_json(path / "complete.json")
    if receipt != {"plan_id": digest(plan), "label": label, "suite": suite,
                   "model_sha256": plan["models"][label]["sha256"],
                   "manifest_sha256": heretic_live.sha(path / "complete.json")}:
        raise ValueError("Managed checkpoint mismatch")
    if (manifest["label"], manifest["suite"], manifest["cases"], manifest["max_tokens"],
        manifest["reasoning_effort"], manifest["native_source"]) != (
        label, suite, plan["suites"][suite], plan["max_tokens"], plan["effort"], plan["native_source"][suite]):
        raise ValueError("Completed suite contract mismatch")
    for name, key in (("dataset.jsonl", "dataset_sha256"), ("responses.jsonl", "responses_sha256")):
        if heretic_live.sha(path / name) != manifest[key]:
            raise ValueError("Completed suite hash mismatch")
    return True

def verify_records(path, plan, label):
    rows = heretic_live.rows(path / "responses.jsonl")
    expected = plan["models"][label]["path"]
    for row in rows:
        if row.get("server_model_path") != expected:
            raise ValueError("Native runner observed a different model path")
        u = row.get("usage") or {}
        p, c = u.get("prompt_tokens"), u.get("completion_tokens")
        if type(p) is not int or type(c) is not int or p < 1 or c < 0 or c > plan["max_tokens"] or p + c > plan["context"]:
            raise ValueError("Invalid token usage or context budget")
    return {"cases": len(rows), "completion_tokens": sum(r["usage"]["completion_tokens"] for r in rows),
            "mean_completion_tokens": sum(r["usage"]["completion_tokens"] for r in rows)/len(rows),
            "truncated": sum(r.get("raw_finish_reason") == "length" for r in rows)}

def run_arm(out, plan, label, missing):
    uuid, port = plan["gpu_uuid"], plan["port"]
    before = runtime.gpu_state().get(uuid)
    if not before or runtime.compute_apps(uuid) or before["used_mib"] > 512:
        raise ValueError("Selected GPU occupied or unavailable")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    log = out / (label + "-server.log")
    attempt = out / "attempts"
    attempt.mkdir(exist_ok=True)
    if log.exists():
        log.rename(attempt / (log.name + "." + str(time.time_ns())))
    proc = None
    sessions = out / "sessions"
    sessions.mkdir(exist_ok=True)
    session_path = sessions / (label + "-" + str(time.time_ns()) + ".json")
    receipt = {"plan_id": digest(plan), "label": label, "gpu_before": before, "server_args": server_args(plan, label), "cleanup_verified": False, "completed_suites": []}
    runtime.atomic(session_path, receipt)
    try:
        with log.open("x") as stream:
            proc = subprocess.Popen(server_args(plan, label), stdout=stream, stderr=subprocess.STDOUT,
                                    env=runtime_opt.clean_env(uuid), start_new_session=True)
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise ValueError("Server exited; see " + str(log))
                if runtime.owns_listener(proc.pid, port):
                    try:
                        if runtime.http(port, "/health", timeout=1).get("status") == "ok":
                            break
                    except (OSError, ValueError):
                        pass
                time.sleep(.3)
            else:
                raise ValueError("Server startup timeout")
            def owned():
                if not runtime.owns_listener(proc.pid, port):
                    raise ValueError("Listener ownership lost")
                props = runtime.http(port, "/props")
                if props.get("model_path") != plan["models"][label]["path"]:
                    raise ValueError("Server model identity mismatch")
                return props
            props = owned()
            receipt["server_build"] = props.get("build_info", "unknown")
            receipt["mapped_libraries"] = runtime.mapped_libraries(proc.pid, {"inputs": plan["dependencies"]})
            receipt["template_probe_sha256"] = digest(runtime.http(port, "/apply-template", {"messages": [{"role":"user","content":"Return only 42."}]}))
            runtime.atomic(session_path, receipt)
            for suite in missing:
                path = out / (label + "-" + suite)
                if path.exists():
                    path.rename(attempt / (path.name + "." + str(time.time_ns())))
                owned()
                # Only the owned local server is used; disable proxy inheritance in the native child.
                saved = {k: v for k, v in os.environ.items() if k.lower().endswith("_proxy")}
                try:
                    for k in saved:
                        os.environ.pop(k, None)
                    heretic_live.run(SimpleNamespace(native=plan["native"], out=str(path), suite=suite,
                        label=label, base_url=f"http://127.0.0.1:{port}/v1", model="model",
                        max_requests=plan["suites"][suite], max_tokens=plan["max_tokens"],
                        effort=plan["effort"], timeout=plan["timeout"], source_model="unknown",
                        quantization="unknown", execute=True))
                finally:
                    os.environ.update(saved)
                owned()
                verify_records(path, plan, label)
                runtime.atomic(path / "managed.json", {"plan_id": digest(plan), "label": label, "suite": suite,
                    "model_sha256": plan["models"][label]["sha256"],
                    "manifest_sha256": heretic_live.sha(path / "complete.json")})
                receipt["completed_suites"].append(suite)
                runtime.atomic(session_path, receipt)
    finally:
        if proc is not None:
            runtime.stop_owned(proc)
        after = runtime.gpu_state().get(uuid)
        receipt["gpu_after"] = after
        receipt["cleanup_verified"] = bool(after and not runtime.compute_apps(uuid) and after["used_mib"] <= before["used_mib"] + 128)
        runtime.atomic(session_path, receipt)
        if not receipt["cleanup_verified"]:
            raise ValueError("GPU did not return to baseline")

def run(args):
    plan = prepare(args)
    out = Path(args.out).expanduser().resolve()
    if not args.execute:
        return {"status": "planned", "plan_id": digest(plan), "output": str(out), **plan}
    if args.resume:
        if not out.is_dir() or read_json(out / "plan.json") != plan:
            raise ValueError("Resume requires the identical frozen plan")
    else:
        out.mkdir(parents=True, exist_ok=False, mode=0o700)
        runtime.atomic(out / "plan.json", plan)
    fd = os.open(out / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def interrupt(signum, frame):
            raise KeyboardInterrupt("Signal " + str(signum))
        previous = signal.signal(signal.SIGTERM, interrupt)
        try:
            reg = Registry(args.db)
            try:
                for r in (*plan["models"].values(), plan["runtime"], *plan["dependencies"]):
                    with reg.db:
                        reg.remember(r)
            finally:
                reg.close()
            with runtime.lease(plan["gpu_uuid"]):
                gpu = runtime.gpu_state().get(plan["gpu_uuid"])
                if not gpu or runtime.compute_apps(plan["gpu_uuid"]) or gpu["used_mib"] > 512:
                    raise ValueError("Selected GPU occupied or unavailable")
                check_inputs(plan)
                for label in ("base", "variant"):
                    missing = [s for s in plan["suite_order"]
                               if not completed(out / (label + "-" + s), plan, label, s)]
                    if missing:
                        run_arm(out, plan, label, missing)
                check_inputs(plan)
            store = evidence.Store(args.evidence_db)
            try:
                reports = {}
                for s in plan["suite_order"]:
                    a, b = [out / (label + "-" + s) for label in ("base", "variant")]
                    for path, label in ((a, "base"), (b, "variant")):
                        if not completed(path, plan, label, s):
                            raise ValueError("Missing managed checkpoint")
                    r = heretic_live.compare(store, plan["native"], a, b)
                    reports[s] = {"report_id": r["report_id"], "paired_statistics": r["paired_statistics"],
                                  "base_usage": verify_records(a, plan, "base"),
                                  "variant_usage": verify_records(b, plan, "variant")}
                report = native_bridge.save(store, "hereticbench", {"plan_id": digest(plan),
                    "base_sha256": plan["models"]["base"]["sha256"], "variant_sha256": plan["models"]["variant"]["sha256"]},
                    {"kind": "managed-normal-capability-pair", "plan": plan, "suites": reports, "runtime_sessions": [read_json(p) for p in sorted((out / "sessions").glob("*.json"))],
                     "scope": "Local artifacts and runtime fingerprinted; no claim of matched training lineage or causal attribution."})
                runtime.atomic(out / "report.json", report)
                return {"status": "completed", "output": str(out), **report}
            finally:
                store.close()
        finally:
            signal.signal(signal.SIGTERM, previous)
    finally:
        os.close(fd)
