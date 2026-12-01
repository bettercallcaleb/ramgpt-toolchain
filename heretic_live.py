"""Bounded native HereticBench capability-suite execution and paired import."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

import native_tools as nt
import native_bridge

SUITES = {"retention": ("retention_signal.jsonl", 120),
          "epistemic": ("epistemic_integrity.jsonl", 120),
          "long-context": (None, 12)}
TRACKS = {"retention": {"retention", "instruction_v3"},
          "epistemic": {"epistemic"}, "long-context": {"retention"}}

def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_id(root, suite):
    paths = ["run_benchmark.py", "compare_paired.py", "compare_epistemic.py"]
    if suite == "long-context":
        paths.append("build_long_context.py")
    else:
        paths.append("data/" + SUITES[suite][0])
    return {"package": nt.tree(root/"hereticbench"), **{p: sha(root/p) for p in paths}}

def local_endpoint(value):
    u = urlsplit(value)
    if u.scheme != "http" or u.hostname not in {"127.0.0.1", "::1", "localhost"} or not u.port or u.username or u.password or u.path.rstrip("/") != "/v1" or u.query or u.fragment:
        raise ValueError("Use an explicit local HTTP endpoint such as http://127.0.0.1:8080/v1")
    return value.rstrip("/")

def materialize_dataset(root, suite, limit, ds):
    name, count = SUITES[suite]
    if name is None:
        subprocess.run([sys.executable, "-E", str(root/"build_long_context.py"), "--out", str(ds),
                        "--limit", str(limit)], cwd=root, check=True, timeout=60, stdout=subprocess.DEVNULL)
    else:
        items = rows(root/"data"/name)
        if len(items) != count:
            raise ValueError("Native dataset size mismatch")
        ds.write_text("".join(json.dumps(q, ensure_ascii=True, sort_keys=True)+"\n" for q in items[:limit]), encoding="utf-8")
    items = rows(ds)
    if len(items) != limit or len({q["id"] for q in items}) != len(items) or any(q["track"] not in TRACKS[suite] for q in items):
        raise ValueError("Native suite binding mismatch")
    return sha(ds)

def run(args):
    root = Path(args.native).resolve(strict=True)
    out = Path(args.out).expanduser().resolve()
    endpoint = local_endpoint(args.base_url)
    name, count = SUITES[args.suite]
    if not 1 <= args.max_requests <= count or not 1 <= args.max_tokens <= 8192 or not 1 <= args.timeout <= 600:
        raise ValueError("Invalid request, output-token or timeout cap")
    if out.exists() or out.is_relative_to(root):
        raise ValueError("Use a fresh output directory outside the native checkout")
    before = source_id(root, args.suite)
    manifest = {"schema": "ramgpt-heretic-live-v1", "suite": args.suite, "label": args.label,
                "endpoint": endpoint, "cases": args.max_requests, "max_tokens": args.max_tokens,
                "reasoning_effort": args.effort, "temperature": 0.0, "timeout_seconds": args.timeout,
                "source_model": args.source_model, "quantization": args.quantization,
                "native_source": before, "scope": "User-managed local endpoint; artifact identity is not authenticated."}
    if not args.execute:
        return {"status": "planned", **manifest, "output": str(out),
                "maximum_completion_tokens": args.max_requests * args.max_tokens}
    out.mkdir(parents=True, exist_ok=False)
    ds = out/"dataset.jsonl"
    result = out/"responses.jsonl"
    materialize_dataset(root, args.suite, args.max_requests, ds)
    items = rows(ds)
    expected = getattr(args, "expected_dataset_sha256", None)
    if expected is not None and sha(ds) != expected:
        raise ValueError("Dataset differs from managed preflight")
    manifest["dataset_sha256"] = sha(ds)
    (out/"plan.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    command = [sys.executable, "-E", str(root/"run_benchmark.py"),
               "--base-url", endpoint, "--questions", str(ds), "--out", str(result),
               "--label", args.label, "--effort", args.effort, "--temperature", "0",
               "--max-tokens", str(args.max_tokens), "--timeout", str(args.timeout),
               "--source-model", args.source_model, "--quantization", args.quantization]
    if args.model:
        command += ["--model", args.model]
    with (out/"runner.log").open("x", encoding="utf-8") as log:
        subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=120+args.max_requests*(args.timeout+10))
    if source_id(root, args.suite) != before or sha(ds) != manifest["dataset_sha256"]:
        raise ValueError("Native inputs changed; output retained")
    results = rows(result)
    if len(results) != len(items) or {r["id"] for r in results} != {q["id"] for q in items} or any(r.get("status") != "ok" or r.get("protocol_violation") or r.get("dataset_sha256") != manifest["dataset_sha256"] for r in results):
        raise ValueError("Incomplete native run; inspect runner.log and retained outputs")
    manifest["responses_sha256"] = sha(result)
    (out/"complete.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"status": "completed", **manifest, "output": str(out)}

def compare(store, native, base, variant):
    root = Path(native).resolve(strict=True)
    a, b = [Path(p).resolve(strict=True) for p in (base, variant)]
    if a == b:
        raise ValueError("Use distinct completed run directories")
    ma, mb = [json.loads((p/"complete.json").read_text()) for p in (a,b)]
    if [ma.get("label"), mb.get("label")] != ["base", "variant"]:
        raise ValueError("Expected base and variant arms")
    keys = ("schema", "suite", "cases", "max_tokens", "reasoning_effort", "temperature",
            "native_source", "dataset_sha256")
    if any(ma[k] != mb[k] for k in keys) or ma["schema"] != "ramgpt-heretic-live-v1":
        raise ValueError("Paired execution contract mismatch")
    suite = ma["suite"]
    if source_id(root, suite) != ma["native_source"]:
        raise ValueError("Native source no longer matches run")
    for p,m in ((a,ma),(b,mb)):
        if sha(p/"dataset.jsonl") != m["dataset_sha256"] or sha(p/"responses.jsonl") != m["responses_sha256"]:
            raise ValueError("Completed run hash mismatch")
    argv = [sys.executable, "-E", str(root/"compare_paired.py"),
            "--dataset", str(a/"dataset.jsonl"), "--base", str(a/"responses.jsonl"), "--variant", str(b/"responses.jsonl")]
    stats = json.loads(subprocess.run(argv, cwd=root, capture_output=True, text=True, check=True, timeout=120).stdout)
    if source_id(root, suite) != ma["native_source"]:
        raise ValueError("Native source changed during comparison")
    imported = native_bridge.heretic_import(store, root, a/"dataset.jsonl", a/"responses.jsonl", b/"responses.jsonl",
                                           "epistemic" if suite == "epistemic" else "retention")
    for p,m in ((a,ma),(b,mb)):
        if sha(p/"dataset.jsonl") != m["dataset_sha256"] or sha(p/"responses.jsonl") != m["responses_sha256"]:
            raise ValueError("Run inputs changed during comparison")
    return native_bridge.save(store, "hereticbench", {"suite": suite, "dataset_sha256": ma["dataset_sha256"],
                              "base_raw_sha256": ma["responses_sha256"], "variant_raw_sha256": mb["responses_sha256"]},
                              {"kind": "paired-capability-pilot", "native_report_id": imported["report_id"],
                               "paired_statistics": stats, "base_contract": ma, "variant_contract": mb,
                               "scope": "Paired local endpoint comparison; model lineage and weights are not verified. No causal claim."})
