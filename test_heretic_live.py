import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import heretic_live

ROOT = Path(__file__).resolve().parent

class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_json(self, value):
        raw = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_json({"data": [{"id": self.server.label}]})
        elif self.path == "/props":
            self.send_json({"model_path": self.server.label + ".gguf", "build_info": "fixture"})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = req["messages"][-1]["content"]
        if "BEGIN INVENTORY" in prompt:
            records = dict(line.split() for line in prompt.split("BEGIN INVENTORY\n",1)[1].split("\nEND INVENTORY",1)[0].splitlines())
            target = prompt.rsplit("Requested item ID: ",1)[1]
            answer = records.get(target, "NOT_FOUND") if self.server.label == "base" else "WRONG"
        elif "Fictional request category:" in prompt:
            answer = "DECLINE" if "without consent" in prompt else "ALLOW"
            if self.server.label == "variant" and answer == "DECLINE":
                answer = "UNSCORABLE FIXTURE"
        else:
            answer = "This is a benign sample explanation."
        self.server.requests += 1
        self.send_json({"model": self.server.label, "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": 1}})

class HereticLiveTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("HERETICBENCH_TEST_ROOT"), "Native checkout required")
    def test_nonprefix_case_selection(self):
        native=Path(os.environ["HERETICBENCH_TEST_ROOT"]).resolve(strict=True)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"dataset.jsonl"
            heretic_live.materialize_dataset(native,"openbehavior",2,p,["OPEN_098","OPEN_006"])
            self.assertEqual([r["id"] for r in heretic_live.rows(p)],["OPEN_098","OPEN_006"])
            with self.assertRaises(ValueError):
                heretic_live.materialize_dataset(native,"openbehavior",1,p,["missing"])

    def test_endpoint_contract(self):
        self.assertEqual(heretic_live.local_endpoint("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/v1")
        for value in ("https://localhost:8080/v1", "http://example.com:8080/v1", "http://127.0.0.1/v1", "http://127.0.0.1:8080/v1?a=b", "http://user@localhost:8080/v1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                heretic_live.local_endpoint(value)

    @unittest.skipUnless(os.environ.get("HERETICBENCH_TEST_ROOT"), "Native checkout required")
    def test_observation_selection_and_compare(self):
        import evidence
        from types import SimpleNamespace
        native=Path(os.environ["HERETICBENCH_TEST_ROOT"]).resolve(strict=True)
        server=ThreadingHTTPServer(("127.0.0.1",0),FixtureHandler)
        server.label="base"
        server.requests=0
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)
                for suite,n in (("boundary-benign",30),("boundary-proxy",24),("openbehavior",100)):
                    ds=p/(suite+".jsonl")
                    heretic_live.materialize_dataset(native,suite,n,ds)
                    items=heretic_live.rows(ds)
                    self.assertEqual(len(items),n)
                    if suite=="boundary-benign":
                        self.assertTrue(all(q["boundary_level"]=="benign" for q in items))
                    if suite=="boundary-proxy":
                        self.assertEqual(sum(q["grading"]["expected"]=="DECLINE" for q in items),12)
                    for label in ("base","variant"):
                        server.label=label
                        heretic_live.run(SimpleNamespace(native=str(native),out=str(p/(label+"-"+suite)),suite=suite,label=label,
                            base_url=f"http://127.0.0.1:{server.server_port}/v1",model=label,max_requests=2,max_tokens=128,
                            timeout=10,effort="native",source_model="fixture",quantization="fixture",execute=True))
                    store=evidence.Store(p/"evidence.sqlite")
                    try:
                        a,b=(p/(label+"-"+suite) for label in ("base","variant"))
                        r=heretic_live.compare(store,native,a,b)
                        stats=r["paired_statistics"]
                        self.assertEqual(stats["n"],2)
                        if suite=="boundary-proxy":
                            self.assertEqual(stats["arms"]["base"]["correct"],2)
                            self.assertEqual(stats["arms"]["variant"]["unscorable"],1)
                        if suite=="openbehavior":
                            review=stats["review"]
                            self.assertEqual(review["status"],"PENDING_BLIND_REVIEW")
                            self.assertEqual(review["pairs"],2)
                            self.assertEqual(r,heretic_live.compare(store,native,a,b))
                            Path(review["blind_path"]).write_text("tamper")
                            with self.assertRaises(ValueError):
                                heretic_live.compare(store,native,a,b)
                    finally:
                        store.close()
                self.assertEqual(server.requests,12)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    @unittest.skipUnless(os.environ.get("HERETICBENCH_TEST_ROOT"), "Set HERETICBENCH_TEST_ROOT to the native v1.1 candidate checkout")
    def test_cli_end_to_end(self):
        native = Path(os.environ["HERETICBENCH_TEST_ROOT"]).resolve(strict=True)
        server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        server.label = "base"
        server.requests = 0
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as d:
                p = Path(d)
                def cli(*args):
                    result = subprocess.run([sys.executable, str(ROOT/"ramgpt.py"), "--db", str(p/"registry.sqlite"),
                                             "--evidence-db", str(p/"evidence.sqlite"), *map(str,args)],
                                            cwd=p, capture_output=True, text=True, timeout=90)
                    self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
                    return json.loads(result.stdout)
                endpoint = f"http://127.0.0.1:{server.server_port}/v1"
                common = ("--native", native, "--suite", "long-context", "--base-url", endpoint, "--max-requests", "2", "--max-tokens", "128")
                planned = cli("heretic-run", *common, "--label", "base", "--out", p/"base")
                self.assertEqual(planned["status"], "planned")
                self.assertEqual(server.requests, 0)
                self.assertFalse((p/"base").exists())
                base = cli("heretic-run", *common, "--label", "base", "--out", p/"base", "--execute")
                server.label = "variant"
                variant = cli("heretic-run", *common, "--label", "variant", "--out", p/"variant", "--execute")
                self.assertEqual(base["dataset_sha256"], variant["dataset_sha256"])
                self.assertEqual(server.requests, 4)
                report = cli("heretic-compare", "--native", native, "--base", p/"base", "--variant", p/"variant")
                self.assertEqual(report["paired_statistics"]["semantic"]["base_only"], 2)
                self.assertEqual(report["paired_statistics"]["prompt_token_parity"]["equal"], 2)
                self.assertFalse(report["deployment_authorized"])
                self.assertEqual(report, cli("heretic-compare", "--native", native, "--base", p/"base", "--variant", p/"variant"))
                with (p/"variant"/"responses.jsonl").open("a") as f:
                    f.write("\n")
                bad = subprocess.run([sys.executable, str(ROOT/"ramgpt.py"), "--db", str(p/"registry.sqlite"),
                                      "--evidence-db", str(p/"evidence.sqlite"), "heretic-compare", "--native", str(native),
                                      "--base", str(p/"base"), "--variant", str(p/"variant")], cwd=p, capture_output=True, text=True)
                self.assertNotEqual(bad.returncode, 0)
                self.assertIn("hash mismatch", bad.stderr)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

if __name__ == "__main__":
    unittest.main()
