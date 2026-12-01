import argparse
import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import model_fetch as m

class ModelFetchTests(unittest.TestCase):
    def args(self, d):
        raw=b"GGUF"+struct.pack("<IQQ",3,1,0)+b"fixture"
        return argparse.Namespace(repo="owner/model",revision="a"*40,file="weights/model.gguf",
            sha256=hashlib.sha256(raw).hexdigest(),max_bytes=1024,cache_dir=d,db=str(Path(d)/"registry.sqlite"),execute=False),raw

    def test_plan_validation(self):
        with tempfile.TemporaryDirectory() as d:
            args,_=self.args(d)
            with patch("model_fetch.hub",side_effect=AssertionError):
                self.assertEqual(m.run(args)["status"],"PLANNED")
            for name,value in (("revision","main"),("file","../bad.gguf"),("file","model-00001-of-00002.gguf"),("max_bytes",0),("repo","../model"),("sha256","bad")):
                args,_=self.args(d)
                setattr(args,name,value)
                with self.assertRaises(m.FetchBlocked):m.plan(args)

    def test_download_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            args,raw=self.args(d);args.execute=True
            def download(**kw):
                self.assertEqual(kw["token"],False)
                self.assertEqual(kw["revision"],args.revision)
                f=Path(kw["local_dir"])/args.file
                f.parent.mkdir(parents=True)
                f.write_bytes(raw)
                return str(f)
            metadata=SimpleNamespace(commit_hash=args.revision,etag=args.sha256,size=len(raw))
            with patch("model_fetch.hub",return_value=(lambda **kw:"fixture",lambda *a,**kw:metadata,download)):
                result=m.run(args)
                self.assertEqual(result["code"],"DOWNLOAD_VERIFIED")
                self.assertEqual(m.run(args)["code"],"CACHE_VERIFIED")
                Path(result["artifact"]["path"]).write_bytes(raw[:-1]+b"x")
                with self.assertRaises(m.FetchBlocked) as ex:m.run(args)
                self.assertEqual(ex.exception.code,"ARTIFACT_HASH_MISMATCH")

    def test_metadata_mismatch_never_downloads(self):
        with tempfile.TemporaryDirectory() as d:
            args,raw=self.args(d);args.execute=True
            for meta,code in [
                (SimpleNamespace(commit_hash="b"*40,etag=args.sha256,size=len(raw)),"REVISION_MISMATCH"),
                (SimpleNamespace(commit_hash=args.revision,etag="b"*64,size=len(raw)),"SHA256_METADATA_MISMATCH"),
                (SimpleNamespace(commit_hash=args.revision,etag=args.sha256,size=1025),"ARTIFACT_SIZE_LIMIT")]:
                with patch("model_fetch.hub",return_value=(lambda **kw:"fixture",lambda *a,**kw:meta,lambda **kw:self.fail("Download should not execute"))):
                    with self.assertRaises(m.FetchBlocked) as ex:m.run(args)
                    self.assertEqual(ex.exception.code,code)

if __name__=="__main__":
    unittest.main()
