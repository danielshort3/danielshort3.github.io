"""Publish an allowlisted conversation snapshot and a CPU Lambda package to private S3."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path


DATA = {"catalog.json.gz", "conversations.sqlite.gz", "passages.npy", "vectors.npy",
        "scales.npy", "weights.npz", "tokenizer.json"}
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "wheels"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--storage-stack", default="website-conversation-archive-storage")
    parser.add_argument("--runtime-only", action="store_true", help="Publish only updated Lambda software.")
    args = parser.parse_args()

    def aws(*cmd):
        result = subprocess.run(["aws", "--profile", args.profile, "--region", args.region,
                                 "--no-cli-pager", *cmd], check=True, capture_output=True, text=True)
        return json.loads(result.stdout) if result.stdout.strip() else None

    stack = aws("cloudformation", "describe-stacks", "--stack-name", args.storage_stack)["Stacks"][0]
    bucket = next(o["OutputValue"] for o in stack["Outputs"] if o["OutputKey"] == "Bucket")
    flags = aws("s3api", "get-public-access-block", "--bucket", bucket)["PublicAccessBlockConfiguration"]
    private = aws("s3api", "get-bucket-policy-status", "--bucket", bucket)["PolicyStatus"]
    if len(flags) != 4 or not all(flags.values()) or private["IsPublic"]:
        raise ValueError("Private S3 configuration is required.")

    manifest = json.loads((args.snapshot / "manifest.json").read_text())
    objects = manifest["objects"]
    release = hashlib.sha256(json.dumps(objects, sort_keys=True).encode()).hexdigest()[:24]
    if release != manifest["version"] or manifest["files"] != 0 or set(objects) != DATA:
        raise ValueError("Invalid conversation-only manifest.")
    with gzip.open(args.snapshot / "catalog.json.gz", "rt", encoding="utf8") as stream:
        catalog = json.load(stream)
    if len(catalog) != manifest["conversations"] or any(
        item["kind"] not in ("ChatGPT", "Codex", "Group chat") or item["links"] for item in catalog
    ):
        raise ValueError("Unexpected catalog entry.")
    if not args.runtime_only:
        file_hashes = {name: digest(args.snapshot / name) for name in DATA}
        if file_hashes != objects:
            raise ValueError("Snapshot checksum mismatch.")

    def upload(key, path, sha):
        aws("s3", "cp", str(path), "s3://" + bucket + "/" + key, "--only-show-errors",
            "--sse", "AES256", "--metadata", "sha256=" + sha)
        stored = aws("s3api", "head-object", "--bucket", bucket, "--key", key)
        if (stored["ServerSideEncryption"] != "AES256" or stored["Metadata"]["sha256"] != sha
                or stored["ContentLength"] != path.stat().st_size):
            raise RuntimeError("S3 verification failed for " + path.name)
        print("Verified", path.name, path.stat().st_size, flush=True)

    with tempfile.TemporaryDirectory() as staging:
        package = Path(staging) / "runtime.zip"
        modules = {"numpy", "numpy.libs", "tokenizers", "pysqlite3", "pysqlite3_binary.libs"}
        roots = [p for p in args.wheels.iterdir() if p.name in modules or p.name.endswith(".dist-info")]
        if not modules.issubset({p.name for p in roots}):
            raise ValueError("Missing Linux CPU wheels.")
        with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as bundle:
            for name in ("app.py", "encoder.py"):
                bundle.write(HERE / name, name)
            for root in sorted(roots):
                for source in sorted(root.rglob("*")):
                    if source.is_file() and not {"__pycache__", "tests"}.intersection(source.parts):
                        bundle.write(source, source.relative_to(args.wheels).as_posix())
        code_sha = digest(package)
        code_key = "runtime/" + code_sha + ".zip"
        upload(code_key, package, code_sha)
    if not args.runtime_only:
        prefix = "snapshots/" + release + "/"
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(upload, prefix + name, args.snapshot / name, sha)
                       for name, sha in file_hashes.items()]
            for future in concurrent.futures.as_completed(futures):
                future.result()
        upload(prefix + "manifest.json", args.snapshot / "manifest.json", digest(args.snapshot / "manifest.json"))
    print(json.dumps(dict(ArchiveBucket=bucket, Release=release, CodeKey=code_key)), flush=True)


if __name__ == "__main__":
    main()
