"""Pinned public Hugging Face GGUF acquisition through the official Hub client."""
import fcntl
import os
import re
from pathlib import Path, PurePosixPath

import runtime
from registry import Registry, digest, fingerprint, read_json

class FetchBlocked(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

def plan(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", args.repo):
        raise FetchBlocked("INVALID_REPOSITORY", "Expected namespace/repository")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise FetchBlocked("UNPINNED_REVISION", "Require a full lowercase commit SHA")
    if not re.fullmatch(r"[0-9a-f]{64}", args.sha256):
        raise FetchBlocked("INVALID_SHA256", "Require expected artifact SHA-256")
    path = PurePosixPath(args.file)
    if (not args.file or path.is_absolute() or str(path) != args.file
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", p) for p in path.parts)
        or path.suffix.lower() != ".gguf"
        or re.search(r"-\d{5}-of-\d{5}\.gguf$", path.name, re.I)):
        raise FetchBlocked("INVALID_FILENAME", "Require a safe relative single-file GGUF path")
    if not 0 < args.max_bytes <= 2**40:
        raise FetchBlocked("INVALID_BYTE_LIMIT", "Require a positive byte ceiling of at most 1 TiB")
    root = Path(args.cache_dir).expanduser().resolve()
    dest = root / args.repo / args.revision / path
    if dest.resolve() != dest:
        raise FetchBlocked("UNSAFE_CACHE_PATH", "Symlink in managed cache path")
    return {"schema":"ramgpt-model-fetch-v1","repo":args.repo,"revision":args.revision,
            "filename":args.file,"sha256":args.sha256,"max_bytes":args.max_bytes,
            "path":str(dest),"cache_root":str(root),"endpoint":"https://huggingface.co"}

def hub():
    try:
        from huggingface_hub import hf_hub_url, get_hf_file_metadata, hf_hub_download
    except ImportError as exc:
        raise FetchBlocked("HUB_DEPENDENCY_MISSING", "Install RAMGPT with the [hub] extra") from exc
    return hf_hub_url, get_hf_file_metadata, hf_hub_download

def validate_metadata(p, m):
    if m.commit_hash != p["revision"]:
        raise FetchBlocked("REVISION_MISMATCH", "Hub metadata revision does not match the pinned commit")
    if m.etag != p["sha256"]:
        raise FetchBlocked("SHA256_METADATA_MISMATCH", "Hub LFS ETag does not match expected SHA-256")
    if type(m.size) is not int or not 0 < m.size <= p["max_bytes"]:
        raise FetchBlocked("ARTIFACT_SIZE_LIMIT", "Hub artifact size missing or above declared ceiling")
    return m.size

def verify_artifact(p, dest, size):
    if dest.is_symlink() or not dest.is_file() or dest.resolve() != dest:
        raise FetchBlocked("CACHE_ARTIFACT_INVALID", "Expected a regular materialized cache artifact")
    if dest.stat().st_size != size:
        raise FetchBlocked("ARTIFACT_SIZE_MISMATCH", "Local artifact size differs from verified metadata")
    r = fingerprint(dest,"model")
    if r["sha256"] != p["sha256"] or r["bytes"] != size:
        raise FetchBlocked("ARTIFACT_HASH_MISMATCH", "Local artifact SHA-256 or size differs")
    return r

def run(args):
    p = plan(args)
    if not args.execute:
        return {"status":"PLANNED","plan_id":digest(p),**p}
    url, metadata, download = hub()
    dest = Path(p["path"])
    local = Path(p["cache_root"]) / p["repo"] / p["revision"]
    local.mkdir(parents=True, exist_ok=True, mode=0o700)
    if local.resolve() != local or dest.resolve() != dest:
        raise FetchBlocked("UNSAFE_CACHE_PATH", "Symlink in managed cache path")
    fd = os.open(local / ".ramgpt-fetch.lock", os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FetchBlocked("CACHE_BUSY", "Another download owns this revision cache") from exc
        m = metadata(url(repo_id=p["repo"],filename=p["filename"],revision=p["revision"],endpoint=p["endpoint"]),
                     token=False,timeout=30)
        size = validate_metadata(p,m)
        reused = dest.exists()
        if not reused:
            fetched = Path(download(repo_id=p["repo"],filename=p["filename"],revision=p["revision"],
                                    endpoint=p["endpoint"],token=False,local_dir=local)).absolute()
            if fetched != dest:
                raise FetchBlocked("DOWNLOAD_PATH_MISMATCH", "Hub returned an unexpected artifact path")
        artifact = verify_artifact(p,dest,size)
        reg = Registry(args.db)
        try:
            with reg.db:
                reg.remember(artifact)
        finally:
            reg.close()
        receipt={"schema":"ramgpt-model-fetch-receipt-v1","source":p,"artifact":artifact,
                 "hub_metadata":{"revision":m.commit_hash,"etag":m.etag,"bytes":size},
                 "scope":"Public single-file GGUF; metadata byte ceiling, post-download content hash; no model execution."}
        receipts=local/".ramgpt-receipts"
        receipts.mkdir(exist_ok=True)
        if receipts.resolve()!=receipts:
            raise FetchBlocked("UNSAFE_CACHE_PATH","Symlink in receipts directory")
        rp=receipts/(digest(p)+".json")
        if rp.exists():
            if read_json(rp)!=receipt:
                raise FetchBlocked("RECEIPT_MISMATCH","Existing receipt differs")
        else:
            runtime.atomic(rp,receipt)
        return {"status":"COMPLETED","code":"CACHE_VERIFIED" if reused else "DOWNLOAD_VERIFIED",
                "artifact":artifact,"receipt":str(rp),"receipt_id":digest(receipt)}
    finally:
        os.close(fd)
