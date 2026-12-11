"""GenCast BW1100 dry-run, material check and guarded execution."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gencast_pipeline import delivery as d
from gencast_pipeline.platforms.bw1100.environment import DRIVER_LD
from gencast_pipeline.platforms.bw1100.resources import snapshot
from check_materials import verify

INFERENCE = {"short3": 3, "full30": 30}


def runtime_env():
    return dict(os.environ, GENCAST_OUTPUT_ROOT=str(d.OUTPUT), GENCAST_LOCKS=str(d.LOCKS),
                GENCAST_VENV=str(d.ENVIRONMENT / "conda-env"), GENCAST_PREFIX=d.PREFIX,
                GENCAST_OVERLAY=str(d.OVERLAY), GENCAST_IMAGE=d.IMAGE, GENCAST_LD=DRIVER_LD,
                **{f"GENCAST_{role.upper()}_MOUNT": d.material_mount(role) for role in d.MATERIAL_MOUNTS},
                GENCAST_KERNELS=str(d.KERNELS), PYTHONDONTWRITEBYTECODE="1")


def compare(run, steps):
    ref = d.REFERENCE / d.REFERENCE_PATHS["short3" if steps == 3 else "full30"]
    command = ["docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}",
               "--mount", f"type=bind,src={d.ENVIRONMENT / 'conda-env'},dst={d.PREFIX},readonly",
               "--mount", f"type=bind,src={d.OVERLAY},dst=/gencast-deps,readonly",
               "-v", f"{d.SOURCE}:/aligned:ro", "-v", f"{ref}:/ref:ro", "-v", f"{run}:/results:rw",
               "-e", "PYTHONPATH=/gencast-deps", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "LD_LIBRARY_PATH="+DRIVER_LD,
               "--entrypoint", d.PREFIX + "/bin/python", d.IMAGE, "/aligned/performance/infer_compare.py",
               "--reference-zarr", "/ref/prediction.zarr", "--candidate-zarr", "/results/candidate/output/prediction.zarr",
               "--lead-hours", "12,24,36" if steps == 3 else "360", "--output-dir", "/results/vs-h100"]
    subprocess.run(command, check=True)
    subprocess.run([sys.executable, "-B", str(d.SOURCE / "h3_port/summarize_qk_pair.py"),
                    str(run), str(ref), "candidate"], check=True)
    if not json.loads((run / "verified-gpu-active.json").read_text())["accuracy_passed"]:
        raise ValueError("H100 accuracy gate failed")


ROUTES = {"short3": ("r8", "rocblas"), "full30": ("r8", "rocblas"),
          "smoke6": ("rocblas",), "official200": ("flagtree", "rocblas")}
INFER_CARDS = (*range(8), 10, 15)


def model_command(action, card, tag, qk):
    """Build the same native command for inspection and guarded execution."""
    if qk not in ROUTES[action]:
        raise ValueError(f"{action} accepts --qk {' or '.join(ROUTES[action])}")
    if card is not None and card not in (INFER_CARDS if action in INFERENCE else range(16)):
        raise ValueError(f"Unsupported physical card for {action}: {card}")
    device = str(card) if card is not None else "<physical-card>"
    if action in INFERENCE:
        return ["bash", str(d.SOURCE / "h3_port/run_model.sh"), device, tag, "candidate",
                str(INFERENCE[action]), qk]
    return [sys.executable, "-B", str(d.SOURCE / "scripts/run_train.py"),
            "--platform", "bw1100", "--recipe", action, "--hcu", device, "--run-id", tag,
            "--flagtree-qk", "on" if qk == "flagtree" else "off"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "short3", "full30", "smoke6", "official200"))
    parser.add_argument("--card", type=int, choices=range(16))
    parser.add_argument("--qk", choices=("r8", "flagtree", "rocblas"))
    parser.add_argument("--tag")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.action == "check":
        verify()
        print("Material SHA, H100 references and training sources verified.")
        return 0
    if args.card is None or not args.tag or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,44}", args.tag):
        parser.error("Specify --card and a fresh --tag (2-45 lowercase letters, digits or hyphens).")
    try:
        command = model_command(args.action, args.card, args.tag, args.qk)
    except ValueError as exc:
        parser.error(str(exc))
    env = runtime_env()
    if not args.execute:
        if args.action in INFERENCE:
            print(json.dumps(dict(status="PLAN_ONLY", steps=INFERENCE[args.action], qk=args.qk, output=str(d.OUTPUT / args.tag), command=command), indent=2))
        else:
            subprocess.run(command, env=env, check=True)
        return 0
    verify()
    if not snapshot(args.card)["passed"]:
        raise RuntimeError(f"HCU {args.card} did not pass the existing resource guard")
    lock = d.LOCKS / f"gencast-hcu{args.card}.lock"
    if args.action in INFERENCE:
        # The original lock lives in a private home. Probe the same read-only file
        # mount used by the runner. Its inner flock is held throughout inference.
        subprocess.run(["docker", "run", "--rm", "--network", "none", "--read-only",
                        "--cap-drop", "ALL", "--user", f"{os.getuid()}:{os.getgid()}",
                        "--mount", f"type=bind,src={lock},dst=/card.lock,readonly",
                        "--entrypoint", "sh", d.IMAGE, "-ec",
                        "test -f /card.lock && exec 9</card.lock && flock -n 9"], check=True)
    elif not lock.is_file():
        raise RuntimeError(f"Original GenCast card lock unavailable: {d.LOCKS}")
    d.OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.action in INFERENCE:
        subprocess.run(command, env=env, check=True)
        compare(d.OUTPUT / args.tag, INFERENCE[args.action])
    else:
        # The frozen training audits record ROCR ordinal as physical HCU. Only use a matching card.
        pci = json.loads(subprocess.check_output(["/opt/hyhal/bin/hy-smi", "--showbus", "--json"]))[f"card{args.card}"]["PCI Bus"].split()[0]
        inventory = subprocess.check_output(["bash",str(d.SOURCE / "h3_port/device_inventory.sh")], env=env, text=True)
        if inventory.lower().splitlines().count(f"{args.card} {pci}".lower()) != 1:
            raise ValueError("Physical HCU and HIP ordinal differ. Select a card with matching PCI mapping for this training recipe.")
        subprocess.run(command + ["--execute"], env=env, check=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        print(exc, file=sys.stderr)
        sys.exit(exc.returncode if exc.returncode >= 0 else 128 - exc.returncode)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
