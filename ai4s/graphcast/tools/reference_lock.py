"""Build one reviewable reference from saved public previews and a verified source tree."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from operator_release import (
    REFERENCE_FORMAT, fingerprint, integration_digest, reference_mode, reference_path,
    release_selection, save_new, source_files, verify_policy_files,
)


def build(plans, root):
    files = source_files(root) if root else {}
    result = None
    for plan in plans:
        selected = plan["platform_selection"]
        task = plan["operator_release"]["task"]
        release = release_selection(task, plan, selected)
        path = reference_path(task, selected)
        if not path or bool(files) != (release["backend"] == "flaggems"):
            raise ValueError("supply a source tree for FlagGems only and use a registered policy")
        if release["selection_sha256"] != plan["operator_release"]["selection_sha256"]:
            raise ValueError("preview selection differs from the current implementation")
        if result is None:
            result = dict(schema=REFERENCE_FORMAT, task=task, model=selected["model"],
                          policy=selected["operator_policy"], integration_sha256=integration_digest(task),
                          scope="portable_source" if files else "native_selection_only",
                          source_tree_sha256=fingerprint(files) if files else None,
                          selections={}, files=files)
            destination = path
        mode = reference_mode(plan)
        if path != destination or mode in result["selections"]:
            raise ValueError("use distinct modes of one model and policy per reference")
        if files:
            verify_policy_files(root, release, selected, files)
        result["selections"][mode] = release["selection_sha256"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("plans", nargs="+", type=Path)
    args = parser.parse_args()
    record = build([json.loads(p.read_text()) for p in args.plans], args.source)
    save_new(args.output, (json.dumps(record, sort_keys=True, indent=2) + "\n").encode())
