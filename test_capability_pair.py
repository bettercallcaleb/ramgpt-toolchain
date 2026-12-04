import argparse
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import capability_pair as c
import heretic_live
import runtime

class ManagedPairTests(unittest.TestCase):
    def test_limits_and_plan(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            native=root/"native"
            native.mkdir()
            for label,n in (("base",1),("variant",2)):
                (root/(label+".gguf")).write_bytes(b"GGUF"+struct.pack("<IQQ",3,1,0)+bytes([n]))
            binary=root/"llama-server"
            binary.write_bytes(b"fixture")
            binary.chmod(0o700)
            args=argparse.Namespace(native=str(native),out=str(root/"out"),base=str(root/"base.gguf"),variant=str(root/"variant.gguf"),runtime=str(binary),gpu_uuid="GPU-12345678-1234-1234-1234-123456789abc",context=65536,port=18473,max_tokens=512,timeout=120,suites=["retention","epistemic","long-context"],limit_per_suite=None,max_requests=504,max_completion_tokens=504*512,effort="none",kv="q8_0",execute=False)
            with patch("runtime_opt.dependencies",return_value=[]),patch("heretic_live.source_id",return_value={"fixture":"x"}):
                plan=c.run(args)
                self.assertEqual(plan["planned_requests"],504)
                self.assertFalse((root/"out").exists())
                args.max_requests=503
                with self.assertRaises(ValueError):c.prepare(args)
                args.max_requests=504
                args.max_completion_tokens-=1
                with self.assertRaises(ValueError):c.prepare(args)
                args.max_completion_tokens+=1
                args.variant=args.base
                with self.assertRaises(ValueError):c.prepare(args)

    def test_budget_server_args(self):
        plan={"runtime":{"path":"/test/llama-server"},"models":{"base":{"path":"/test/base.gguf"}},
              "port":18473,"context":65536,"kv":"q8_0","reasoning_budget":3072}
        argv=c.server_args(plan,"base")
        self.assertEqual(argv[argv.index("--reasoning-budget")+1],"3072")
        plan["reasoning_budget"]=None
        self.assertNotIn("--reasoning-budget",c.server_args(plan,"base"))

    def test_retry_union_and_selection(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            models={"base":{"sha256":"a"},"variant":{"sha256":"b"}}
            runtime_ref={"path":"runtime"}
            old={"models":models,"runtime":runtime_ref,"native":str(p),"suite_order":["retention"],
                 "context":65536,"kv":"q8_0","effort":"native","max_tokens":4096}
            body={"plan":old}
            runtime.atomic(p/"report.json",{"report_id":c.digest(body),**body})
            for label,missing in (("base",{"x","z"}),("variant",{"y","z"})):
                folder=p/(label+"-retention")
                folder.mkdir()
                (folder/"dataset.jsonl").write_text("".join(json.dumps({"id":k})+"\n" for k in "xyzw"))
                (folder/"responses.jsonl").write_text("".join(json.dumps({"id":k,"content":"" if k in missing else "ok","raw_finish_reason":"length" if k in missing else "stop"})+"\n" for k in "xyzw"))
            args=SimpleNamespace(context=65536,kv="q8_0",effort="native",max_tokens=4096)
            with patch("capability_pair.completed",return_value=True):
                ids,origins=c.retry_selection([str(p)],models,p,runtime_ref,args)
                self.assertEqual(ids,{"retention":["x","y","z"]})
                self.assertEqual(origins[0]["report_id"],c.digest(body))

    def test_effective_context(self):
        props={"default_generation_settings":{"n_ctx":40960},"total_slots":1}
        self.assertEqual(c.effective_context(props,[{"n_ctx":40960}],65536),40960)
        for slots in ([],[{"n_ctx":65536}],[{"n_ctx":40960},{"n_ctx":40960}]):
            with self.assertRaises(ValueError):c.effective_context(props,slots,65536)
        with self.assertRaises(ValueError):c.effective_context(props,[{"n_ctx":40960}],32768)

    def test_preflight_no_completions(self):
        with tempfile.TemporaryDirectory() as d:
            ds=Path(d)/"dataset.jsonl"
            ds.write_text(json.dumps({"id":"x","messages":[{"role":"user","content":"Return only 42."}]})+"\n")
            plan={"suite_order":["retention"],"context":65536,"max_tokens":512,"effort":"none"}
            calls=[]
            def api(port,path,body=None,timeout=5):
                calls.append((path,body))
                if path=="/slots":return [{"n_ctx":40960}]
                if path=="/apply-template":return {"prompt":"text"}
                if path=="/tokenize":return {"tokens":[1]*40500}
                raise AssertionError(path)
            with patch("runtime.http",side_effect=api):
                r=c.preflight_arm(plan,18473,{"default_generation_settings":{"n_ctx":40960},"total_slots":1},{"retention":{"path":str(ds),"sha256":heretic_live.sha(ds)}})
            self.assertEqual(r["suites"]["retention"]["overflow_ids"],["x"])
            self.assertEqual([p for p,b in calls],["/slots","/apply-template","/tokenize"])
            self.assertEqual(calls[1][1]["chat_template_kwargs"],{"enable_thinking":False})

    def test_structured_states(self):
        import fcntl
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            plan={"suite_order":["retention"],"suites":{"retention":1},"planned_requests":2}
            runtime.atomic(root/"plan.json",plan)
            self.assertEqual(c.inspect(root)["code"],"LEGACY_OR_UNRECORDED_EXIT")
            c.write_state(root,plan,"RUNNING","preflight")
            self.assertEqual(c.inspect(root)["code"],"OWNER_LOCK_RELEASED")
            with (root/".lock").open("w") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertEqual(c.inspect(root)["status"],"RUNNING")
            c.write_state(root,plan,"BLOCKED","preflight","CONTEXT_OVERFLOW")
            self.assertEqual(c.inspect(root)["code"],"CONTEXT_OVERFLOW")
            c.write_state(root,plan,"INTERRUPTED","inference_base","SIGNAL_INTERRUPTED")
            self.assertEqual(c.inspect(root)["status"],"INTERRUPTED")
            c.write_state(root,plan,"FAILED","report","PHASE_FAILED")
            self.assertEqual(c.inspect(root)["status"],"FAILED")
            c.write_state(root,plan,"COMPLETED","report","REPORT_COMMITTED")
            self.assertEqual(c.inspect(root)["code"],"EVIDENCE_INVALID")
            c.write_state(root,plan,"PREFLIGHT_PASSED","preflight")
            self.assertEqual(c.inspect(root)["status"],"PREFLIGHT_PASSED")
            runtime.atomic(root/"report.json",{"report_id":"bad","plan":plan})
            self.assertEqual(c.inspect(root)["code"],"EVIDENCE_INVALID")

    def test_blocked_preflight_records_state(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            plan={"models":{},"runtime":{},"dependencies":[],"gpu_uuid":"fixture","suite_order":[],"suites":{},"planned_requests":0}
            args=argparse.Namespace(db=str(root/"registry.sqlite"))
            from contextlib import nullcontext
            from unittest.mock import MagicMock
            with patch("capability_pair.Registry",return_value=MagicMock()),patch("runtime.lease",return_value=nullcontext()),patch("runtime.gpu_state",return_value={"fixture":{"used_mib":0}}),patch("runtime.compute_apps",return_value=[]),patch("capability_pair.check_inputs"),patch("capability_pair.preflight",return_value={}),patch("capability_pair.verify_preflight",return_value=False):
                with self.assertRaises(c.Blocked):c.execute_locked(args,root,plan)
            state=json.loads((root/"status.json").read_text())
            self.assertEqual((state["status"],state["code"]),("BLOCKED","CONTEXT_OVERFLOW"))

    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            plan={"models":{"base":{"sha256":"abc"}},"suites":{"retention":1},"max_tokens":512,"effort":"native","native_source":{"retention":{"x":"y"}}}
            self.assertFalse(c.completed(p,plan,"base","retention"))
            (p/"dataset.jsonl").write_text("dataset")
            (p/"responses.jsonl").write_text("responses")
            manifest={"label":"base","suite":"retention","cases":1,"max_tokens":512,"reasoning_effort":"native","native_source":{"x":"y"},"dataset_sha256":heretic_live.sha(p/"dataset.jsonl"),"responses_sha256":heretic_live.sha(p/"responses.jsonl")}
            runtime.atomic(p/"complete.json",manifest)
            runtime.atomic(p/"managed.json",{"plan_id":c.digest(plan),"label":"base","suite":"retention","model_sha256":"abc","manifest_sha256":heretic_live.sha(p/"complete.json")})
            self.assertTrue(c.completed(p,plan,"base","retention"))
            (p/"responses.jsonl").write_text("tampered")
            with self.assertRaises(ValueError):c.completed(p,plan,"base","retention")

    def test_token_and_model_binding(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            plan={"models":{"base":{"path":"/test/model.gguf"}},"max_tokens":512,"context":1024}
            row={"server_model_path":"/test/model.gguf","usage":{"prompt_tokens":100,"completion_tokens":400},"raw_finish_reason":"stop"}
            f=p/"responses.jsonl"
            f.write_text(json.dumps(row)+"\n")
            self.assertEqual(c.verify_records(p,plan,"base")["completion_tokens"],400)
            row["usage"]["completion_tokens"]=513
            f.write_text(json.dumps(row)+"\n")
            with self.assertRaises(ValueError):c.verify_records(p,plan,"base")
            row["usage"]["completion_tokens"]=400
            row["server_model_path"]="/other.gguf"
            f.write_text(json.dumps(row)+"\n")
            with self.assertRaises(ValueError):c.verify_records(p,plan,"base")

if __name__=="__main__":
    unittest.main()
