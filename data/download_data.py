"""Download the four public data sets into data/raw/ and check their SHA-256 checksums.

Usage: python data/download_data.py

Files already present with the right checksum are kept. If a download fails, the script names the landing page of the
data set so the file can be saved by hand under the path it prints.
"""
import csv
import hashlib
import os
import shutil
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(fp):
    h = hashlib.sha256()
    with open(fp, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ok = True
    with open(os.path.join(HERE, "MANIFEST.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        dest_dir = os.path.join(HERE, "raw", row["dataset"])
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, row["file"])
        label = f"{row['dataset']}/{row['file']}"
        if os.path.exists(dest) and sha256(dest) == row["sha256"]:
            print(f"present  {label}")
            continue
        req = urllib.request.Request(row["url"], headers={"User-Agent": "Mozilla/5.0 (data download script)"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, open(dest + ".part", "wb") as out:
                shutil.copyfileobj(resp, out)
            os.replace(dest + ".part", dest)
        except Exception as exc:
            ok = False
            print(f"FAILED   {label}: {exc}. Download it from {row['landing_page']} and save it as {dest}")
            continue
        if sha256(dest) != row["sha256"]:
            ok = False
            print(f"MISMATCH {label}: the SHA-256 checksum differs from data/MANIFEST.csv")
        else:
            print(f"ok       {label}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
