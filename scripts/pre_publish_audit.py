#!/usr/bin/env python3
"""Pre-publish gate for this directory.

Fails with a non-zero exit code when the tree contains a term that must never
leave a private working copy, a machine-specific absolute path, a credential
shaped token, or any file above the size budget.

The term list is stored base64-encoded on purpose: this file lives inside the
tree it scans, so a literal list would flag itself.

Usage:
  python scripts/pre_publish_audit.py            # scan the repo root
  python scripts/pre_publish_audit.py --json     # machine readable
"""
import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path

# (encoded term, human label shown in findings)
TERMS_B64 = [
    ("TG9uZ1R1dG9y", "upstream-project-name"),
    ("UmVndWxhVHV0b3I=", "upstream-project-name"),
    ("T21uaS1FZHU=", "backbone-name"),
    ("T21uaUVkdQ==", "backbone-name"),
    ("WEVTM0c1TQ==", "dataset-name"),
    ("RGVlcFNlZWs=", "baseline-name"),
    ("UHJvY2VkdXJhbCBFcnJvcg==", "class-name"),
    ("UmVjYWxsIEZhaWx1cmU=", "class-name"),
    ("Q29uY2VwdHVhbCBHYXA=", "class-name"),
    ("VHJhbnNmZXIgRGVmaWNpdA==", "class-name"),
    ("Rjov", "absolute-path"),
    ("Rjpc", "absolute-path"),
    ("QVBJX0tFWQ==", "credential-name"),
    ("b3BlbmNvZGUuYWk=", "internal-endpoint"),
    ("eWxzYWdpLmNvbQ==", "internal-endpoint"),
    ("aGYtbWlycm9y", "registry-mirror"),
    ("dHNpbmdodWE=", "registry-mirror"),
    ("YWxpeXVu", "registry-mirror"),
    ("NTUuMTI=", "result-number"),
    ("NTYuMDM=", "result-number"),
    ("NjEuNDk=", "result-number"),
    ("NDIuNzE=", "result-number"),
]

SECRET_RE = re.compile(r"(?<![A-Za-z0-9])(?:sk[-_]|ghp_|gho_|hf_|xox[bp]-)[A-Za-z0-9]{16,}")
WINDOWS_PATH_RE = re.compile(r"(?<![\w/])[A-Za-z]:[\\/][^\s\"']{0,40}")
ENV_FILE_RE = re.compile(r"^\.env(\.|$)")

SKIP_DIRS = {".git", "__pycache__", ".venv", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".so", ".pyd", ".pdf", ".png", ".jpg", ".jpeg",
                 ".safetensors", ".bin", ".gguf", ".tar", ".gz", ".zip"}
MAX_BYTES = 1 << 20


def decoded_terms():
    return [(base64.b64decode(blob).decode("utf-8"), label) for blob, label in TERMS_B64]


def iter_files(root, ignore_dirs):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in SKIP_DIRS and d not in ignore_dirs
                             and not d.startswith(".git"))
        for name in sorted(filenames):
            yield Path(dirpath) / name


def redact(line, start, end):
    return line[:start] + "[redacted]" + line[end:]


def scan_file(path, terms):
    findings = []
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return [{"kind": "unreadable", "file": str(path), "detail": repr(exc)}]
    if len(raw) > MAX_BYTES:
        findings.append({"kind": "large-file", "file": str(path),
                         "detail": "%.2f MiB" % (len(raw) / 2 ** 20)})
        return findings
    if b"\x00" in raw[:4096]:
        return findings
    text = raw.decode("utf-8", errors="replace")
    for lineno, line in enumerate(text.splitlines(), 1):
        for term, label in terms:
            idx = line.lower().find(term.lower())
            if idx >= 0:
                findings.append({"kind": "term", "file": str(path), "line": lineno,
                                 "label": label, "term": term,
                                 "excerpt": redact(line.strip(), idx,
                                                   idx + len(term))[:160]})
        for match in SECRET_RE.finditer(line):
            findings.append({"kind": "secret", "file": str(path), "line": lineno,
                             "label": "credential-token",
                             "excerpt": redact(line.strip(), match.start(),
                                               match.end())[:160]})
        for match in WINDOWS_PATH_RE.finditer(line):
            findings.append({"kind": "absolute-path", "file": str(path), "line": lineno,
                             "label": "absolute-path",
                             "excerpt": redact(line.strip(), match.start(),
                                               match.end())[:160]})
    return findings


def check_structure(root, ignore_dirs):
    findings = []
    for path in iter_files(root, ignore_dirs):
        if ENV_FILE_RE.match(path.name):
            findings.append({"kind": "env-file", "file": str(path),
                             "label": "local-secrets-file"})
    gitignore = root / ".gitignore"
    if not gitignore.exists():
        findings.append({"kind": "structure", "file": str(gitignore),
                         "detail": "missing .gitignore"})
    else:
        rules = [ln.strip() for ln in gitignore.read_text(encoding="utf-8").splitlines()]
        if not any(r.rstrip("/") == "data" for r in rules if r and not r.startswith("#")):
            findings.append({"kind": "structure", "file": str(gitignore),
                             "detail": "data/ must stay ignored"})
    return findings


def main():
    ap = argparse.ArgumentParser(description="Fail if anything private is about to be published.")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--ignore-dir", action="append", default=None,
                    help="Directory name to skip (default: data, packs, runs, .venv-gpu).")
    ap.add_argument("--max-file-mb", type=float, default=1.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    global MAX_BYTES
    MAX_BYTES = int(args.max_file_mb * 2 ** 20)
    root = Path(args.root).resolve()
    ignore_dirs = set(args.ignore_dir or ["data", "packs", "runs", ".venv-gpu", "outputs"])
    terms = decoded_terms()

    findings = []
    scanned = 0
    for path in iter_files(root, ignore_dirs):
        scanned += 1
        findings.extend(scan_file(path, terms))
    findings.extend(check_structure(root, ignore_dirs))

    payload = {"root": str(root), "scanned_files": scanned,
               "ignored_dirs": sorted(ignore_dirs), "findings": len(findings),
               "ok": not findings, "details": findings}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("root: %s" % root)
        print("scanned: %d files (ignored dirs: %s)" % (scanned, ", ".join(sorted(ignore_dirs))))
        if findings:
            print("FAIL: %d finding(s)" % len(findings))
            for item in findings:
                if item["kind"] in ("term", "secret", "absolute-path"):
                    print("  [%s] %s:%s  %s" % (item["label"], item["file"],
                                                item.get("line", "-"), item["excerpt"]))
                else:
                    print("  [%s] %s  %s" % (item["kind"], item["file"],
                                             item.get("detail", "")))
        else:
            print("PASS: 0 findings")
    return 0 if not findings else 1


if __name__ == "__main__":
    sys.exit(main())
