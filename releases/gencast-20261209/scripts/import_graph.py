"""Import just the two frozen BW1100 graph files from a readable source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

RELEASE = Path(__file__).resolve().parents[1]
CONFIG = json.loads((RELEASE / "configs/bw1100.json").read_text())
DEST = RELEASE.parents[1] / CONFIG["case"] / "static-graphs/shared"
ORIGINAL = Path("/data_add/testuser/zym-model-dev/gencast/diagnostics/"
                "gencast-selective-aligned-20261030/diagnostics/graph-identity/"
                "bw-official-static-cache-20261030-a1")


def check(path, expected):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    if value.hexdigest() != expected:
        raise ValueError("Unexpected SHA256: " + str(path))


def import_graph(source):
    with tempfile.TemporaryDirectory(dir=str(DEST)) as temp:
        pending = []
        for name, expected in CONFIG["canonical_sha256"].items():
            target = DEST / name
            if target.exists():
                check(target, expected)
                continue
            staged = Path(temp) / name
            shutil.copyfile(str(source / name), str(staged))
            check(staged, expected)
            staged.chmod(0o640)
            pending.append((staged, target, expected))
        for staged, target, expected in pending:
            try:
                os.link(str(staged), str(target))
            except FileExistsError:
                check(target, expected)
    print("Both graph files verified in", DEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, default=ORIGINAL)
    try:
        import_graph(parser.parse_args().from_dir)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error))
