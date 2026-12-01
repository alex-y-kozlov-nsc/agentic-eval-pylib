"""Smoke test of the S3 backend against a real bucket. Run it by hand, never in CI: it needs AWS credentials.

A mock proves our code, not AWS. This checks, against the real service, what the store relies on: the retention tag and
server-side encryption on every write, write-once with a conditional write, listing and deleting. It writes only under a
unique prefix and removes it at the end. The objects hold the text ``smoke``, no HR data.

    AGENTIC_EVAL_SMOKE_BUCKET=<a dev bucket> python scripts/s3_smoke.py
    # optional: AGENTIC_EVAL_SMOKE_ENDPOINT=http://localhost:8333 AGENTIC_EVAL_SMOKE_SSE=none   (a local S3 server)
"""

import os
import sys
import uuid

from agentic_eval_pylib.store import AlreadyExists, NotFound, S3Backend

PASS: str = "PASS"
FAIL: str = "FAIL"


def main() -> int:
    bucket: str | None = os.environ.get("AGENTIC_EVAL_SMOKE_BUCKET")
    if not bucket:
        sys.stderr.write("set AGENTIC_EVAL_SMOKE_BUCKET to a dev bucket\n")
        return 2
    sse: str | None = os.environ.get("AGENTIC_EVAL_SMOKE_SSE", "AES256")
    backend: S3Backend = S3Backend(
        bucket,
        prefix=f"smoke/{uuid.uuid4().hex[:12]}/",
        endpoint_url=os.environ.get("AGENTIC_EVAL_SMOKE_ENDPOINT"),
        sse=None if sse == "none" else sse,
    )
    results: list[tuple[str, str, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((PASS if ok else FAIL, name, detail))

    try:
        backend.put("runs/r1/manifest.json", b"smoke")
        check("put and get", backend.get("runs/r1/manifest.json") == b"smoke")
        check("retention tag on the object", backend.tags("runs/r1/manifest.json") == {"hr-eval-retention": "90d"})
        want: str | None = None if sse == "none" else sse
        got: str | None = backend.encryption("runs/r1/manifest.json")
        check("server-side encryption", got == want, f"expected {want}, server says {got}")
        backend.put("runs/r1/trajectories/1.json", b"first", overwrite=False)
        try:
            backend.put("runs/r1/trajectories/1.json", b"second", overwrite=False)
            check("write-once refuses a second write", False, "the second write was accepted")
        except AlreadyExists:
            check("write-once refuses a second write", backend.get("runs/r1/trajectories/1.json") == b"first")
        check("list keys", backend.list_keys("runs/r1/") == ["runs/r1/manifest.json", "runs/r1/trajectories/1.json"])
        check("list prefixes", backend.list_prefixes("runs/") == ["runs/r1/"])
        try:
            backend.get("runs/r1/nothing.json")
            check("a missing key raises NotFound", False)
        except NotFound:
            check("a missing key raises NotFound", True)
    finally:
        backend.delete_many(backend.list_keys(""))
    check("cleanup removed everything", backend.list_keys("") == [])

    width: int = max(len(name) for _, name, _ in results)
    for status, name, detail in results:
        sys.stdout.write(f"{status}  {name:{width}}  {detail}\n")
    failed: int = sum(1 for status, _, _ in results if status == FAIL)
    sys.stdout.write(f"\n{len(results) - failed} passed, {failed} failed\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
