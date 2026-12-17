"""Read the project handoff index and optionally verify local archives. Standard library only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "benchmarks/reproduction/current-results.json"


def read(path):
    return json.loads(path.read_bytes())


def verify_file(relative, expected, checked):
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path outside workspace: {relative}")
    if path not in checked:
        with path.open("rb") as stream:
            checked[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    if checked[path] != expected:
        raise ValueError(f"SHA-256 mismatch: {relative}")


def main():
    if sys.platform == "win32" and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check original files, indexes and writer receipts")
    args = parser.parse_args()
    index = read(INDEX)
    checked = {}
    for record in index["records"]:
        path = record["path"]
        verify_file(path, record["sha256"], checked)
        print(f"{record['name']} | {record['scope']} | {path}")
        if args.verify and "hash_field" in record:
            payload = read(ROOT / path)
            for file, digest in payload[record["hash_field"]].items():
                verify_file(file, digest, checked)
    if args.verify:
        for file, digest in index["additional_files"].items():
            verify_file(file, digest, checked)
        cache = index["lightmem_cache"]
        lock = read(ROOT / cache["lock"])
        for file, digest in lock["files"].items():
            verify_file(file, digest, checked)
        base = ROOT / cache["base"]
        people = read(base / "predictions.json")
        if len(people) != 8 or len(lock["writes"]) != 996:
            raise ValueError("Expected eight LightMem histories and 996 cached writes")
        for person in people:
            file = Path(person["index_path"]) / "collection/nonchange/storage.sqlite"
            verify_file(file, lock["indexes"][str(person["persona"])], checked)
        for name, digest in lock["writes"].items():
            verify_file((base / "validated-writes" / name).relative_to(ROOT), digest, checked)
    print(f"Verified {len(checked)} local file digests.")


if __name__ == "__main__":
    main()
