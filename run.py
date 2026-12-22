"""Reproduce the estimates in a new directory or check the supplied artifacts."""
from __future__ import annotations

import argparse
import gzip
import hashlib
from pathlib import Path
import subprocess
import tempfile
import sys

ROOT=Path(__file__).resolve().parent


def execute(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable,"-u",*args],cwd=ROOT,check=True)


def digest(path):
    with open(path,"rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def content_digest(path):
    """Compare gzip files by their decompressed bytes. Compressed bytes depend on the zlib build."""
    if path.suffix==".gz":
        with gzip.open(path,"rb") as stream:
            return hashlib.file_digest(stream,"sha256").hexdigest()
    return digest(path)


def manifest_check():
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        expected,name=line.split("  ",1)
        if name.startswith("data/") and not (ROOT/name).exists():
            # The frozen input can be fetched and verified separately by the caller.
            continue
        if digest(ROOT/name)!=expected:
            raise SystemExit(f"Checksum mismatch: {name}. Check the reference package.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"rerun",help="New or empty destination")
    parser.add_argument("--data",type=Path,default=ROOT/"data",help="Input directory, downloaded if absent")
    parser.add_argument("--verify-only",action="store_true",help="Verify the included results without training")
    args=parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep verification checks enabled.")
    frozen=ROOT/"results"
    dest=args.out.resolve()
    data=args.data.resolve()
    manifest_check()
    execute("-m","unittest","discover","-s","tests","-v")
    if args.verify_only:
        from warehouse import obtain
        obtain(data)
        execute("verify.py","--data",str(data),"--out",str(frozen))
        execute("audit/check_intervals.py","--out",str(frozen))
        execute("audit/check_followup.py","--out",str(frozen))
        execute("audit/compare.py","audit/reconstruction.jsonl",str(frozen))
        execute("-I","review/independent_check.py","--data",str(data),"--out",str(frozen),
                "--json",str(Path(tempfile.gettempdir())/"warehouse_independent_check.json"))
        return
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        parser.error("Choose an empty directory for --out. The reference results are kept intact.")
    execute("fit.py","--data",str(data),"--out",str(dest))
    execute("estimate.py","--out",str(dest))
    execute("supplement.py","--out",str(dest))
    execute("audit_scores.py","--out",str(dest))
    execute("audit/check_events.py","--data",str(data),"--out",str(dest))
    execute("alternatives.py","--data",str(data),"--out",str(dest))
    execute("short_orders.py","--data",str(data),"--out",str(dest))
    execute("refit_checks.py","--data",str(data),"--out",str(dest))
    execute("verify.py","--data",str(data),"--out",str(dest))
    execute("audit/check_intervals.py","--out",str(dest))
    execute("audit/check_followup.py","--out",str(dest))
    execute("audit/compare.py","audit/reconstruction.jsonl",str(dest))
    execute("-I","review/independent_check.py","--data",str(data),"--out",str(dest),
            "--json",str(dest/"independent_check.json"))
    differences=[p.name for p in sorted(frozen.iterdir()) if p.is_file()
                 and (not (dest/p.name).exists() or content_digest(p)!=content_digest(dest/p.name))]
    if differences:
        print("Content differences against the frozen results:",", ".join(differences))
        print("Check library versions, platform, numerical differences and compression metadata.")
        if set(differences) - {"environment.json","model_B.json","model_S.json","trees_B.ubj","trees_S.ubj"}:
            raise SystemExit("One or more data files changed. Inspect before use.")
    else:
        print("All regenerated result files match the frozen results (gzip files compared after decompression).")


if __name__=="__main__":
    main()
