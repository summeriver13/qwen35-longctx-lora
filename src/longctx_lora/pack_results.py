"""Pack a finished run into one small result archive and one adapter archive.

The small archive is size-capped so it can be mailed; the adapter archive holds
the epoch that dev selection picked. Both are covered by SHA256SUMS.txt, and
--verify re-checks an existing pair without touching the network.
"""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path

LITE_PATTERNS = ("run_config.json", "train_history.json", "train_manifest.jsonl",
                 "la2_report*.json", "la2_run_config*.json", "la_scores_*.jsonl",
                 "metrics_*.json", "preds_*.jsonl")
LITE_SUFFIXES = (".log",)
LITE_LIMIT_MB = 2.0


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def lite_members(run_dir):
    seen = {}
    for pattern in LITE_PATTERNS:
        for path in sorted(run_dir.glob(pattern)):
            if path.is_file():
                seen[path.name] = path
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.suffix in LITE_SUFFIXES:
            seen[path.name] = path
    return [seen[name] for name in sorted(seen)]


def pick_adapter(run_dir, explicit):
    if explicit:
        path = Path(explicit).expanduser()
        path = path if path.is_absolute() else run_dir / path
        if not (path / "adapter_config.json").exists():
            raise SystemExit("no adapter_config.json in %s" % path)
        return path.resolve()
    reports = sorted(run_dir.glob("la2_report*.json"))
    if reports:
        report = json.loads(reports[-1].read_text(encoding="utf-8"))
        epoch = report.get("pick")
        tag = report.get("tag") or ""
        if epoch:
            for name in ("adapter_%s%s" % (epoch, tag), "adapter_%s" % epoch):
                candidate = run_dir / name
                if (candidate / "adapter_config.json").exists():
                    return candidate
    candidates = [p for p in run_dir.glob("adapter_*")
                  if p.is_dir() and (p / "adapter_config.json").exists()]
    if not candidates:
        raise SystemExit("no adapter directory found in %s" % run_dir)
    newest = max(candidates, key=lambda p: (p / "adapter_config.json").stat().st_mtime)
    print("WARN no la2_report pick; falling back to %s" % newest.name, file=sys.stderr)
    return newest


def add_path(tar, path, arcname):
    tar.add(str(path), arcname=arcname, recursive=path.is_dir())


def build(run_dir, out_dir, exp, adapter, limit_mb):
    out_dir.mkdir(parents=True, exist_ok=True)
    members = lite_members(run_dir)
    if not members:
        raise SystemExit("nothing to pack in %s" % run_dir)
    lite = out_dir / ("result_%s_lite.tar.gz" % exp)
    with tarfile.open(lite, "w:gz", compresslevel=9) as tar:
        for path in members:
            add_path(tar, path, "%s/%s" % (exp, path.name))
    size_mb = lite.stat().st_size / 2 ** 20
    if size_mb > limit_mb:
        raise SystemExit("lite archive is %.2f MiB > %.2f MiB; drop large logs or scores"
                         % (size_mb, limit_mb))
    adapter_tar = out_dir / ("result_%s_adapter.tar.gz" % exp)
    with tarfile.open(adapter_tar, "w:gz", compresslevel=6) as tar:
        add_path(tar, adapter, "%s/%s" % (exp, adapter.name))
    lines = ["%s  %s" % (sha256_file(p), p.name) for p in (lite, adapter_tar)]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "exp": exp,
        "lite": {"file": lite.name, "bytes": lite.stat().st_size,
                 "mib": round(size_mb, 2), "members": [p.name for p in members]},
        "adapter": {"file": adapter_tar.name, "bytes": adapter_tar.stat().st_size,
                    "mib": round(adapter_tar.stat().st_size / 2 ** 20, 2),
                    "source": adapter.name,
                    "files": sorted(p.name for p in adapter.iterdir() if p.is_file())},
        "sha256sums": str(out_dir / "SHA256SUMS.txt"),
    }


def verify(out_dir):
    sums = out_dir / "SHA256SUMS.txt"
    if not sums.exists():
        raise SystemExit("missing %s" % sums)
    results, ok = [], True
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        path = out_dir / name.strip()
        if not path.exists():
            results.append({"file": name, "ok": False, "error": "missing"})
            ok = False
            continue
        actual = sha256_file(path)
        match = actual == digest
        ok = ok and match
        results.append({"file": name, "ok": match, "bytes": path.stat().st_size,
                        "expected": digest[:16], "actual": actual[:16]})
    return {"ok": ok, "checked": results}


def main():
    ap = argparse.ArgumentParser(description="Bundle a run into result archives with checksums.")
    ap.add_argument("--run_dir", "--run-dir", dest="run_dir", default=".")
    ap.add_argument("--out_dir", "--out-dir", dest="out_dir", default=None)
    ap.add_argument("--exp", default=None, help="Archive name; defaults to the run dir name.")
    ap.add_argument("--adapter", default=None,
                    help="Adapter directory name under run_dir, or an absolute path.")
    ap.add_argument("--lite_max_mb", "--lite-max-mb", dest="lite_max_mb", type=float,
                    default=LITE_LIMIT_MB)
    ap.add_argument("--verify", action="store_true",
                    help="Only re-check SHA256SUMS.txt in --out_dir.")
    args = ap.parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    out_dir = (Path(args.out_dir).expanduser().resolve() if args.out_dir else run_dir)
    if args.verify:
        payload = verify(out_dir)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload["ok"] else 1
    if not run_dir.is_dir():
        raise SystemExit("run dir not found: %s" % run_dir)
    exp = args.exp or run_dir.name
    adapter = pick_adapter(run_dir, args.adapter)
    payload = build(run_dir, out_dir, exp, adapter, args.lite_max_mb)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print("\n".join((out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
