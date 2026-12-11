"""Launch the frozen GPU45 H3 model after a fresh precision gate on the selected H100."""
import csv
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time

RELEASE = Path(__file__).resolve().parents[1]
BUNDLE = RELEASE.parents[1]
SOURCE = RELEASE / "src"
WRAPPER = SOURCE / "gencast/infer/h100"
PROJECT = "/workspace/FlagOS/gencast-multiplatform"
ASSETS = "/workspace/FlagOS/gencast-assets/google_deepmind_gencast_v02_0p25deg"
PYTHON = "/qktask/venv060/bin/python"
RECIPES = {"infer-short3": ("short3", 3, "12,24,36"), "infer-full30": ("full30", 30, "360")}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            value.update(block)
    return value.hexdigest()


def verify_files(root, files):
    for name, expected in files.items():
        if digest(root / name) != expected:
            raise ValueError("SHA256 mismatch: " + str(root / name))


def check_materials(cfg, recipes):
    release = read(RELEASE / "release.json")
    verify_files(RELEASE, release["source"])
    case = BUNDLE / cfg["case"]
    model = BUNDLE / cfg["model"]
    for root, index in ((model, "manifest.json"), (case, "layout-manifest.json")):
        key = str((root / index).relative_to(BUNDLE))
        verify_files(root, {index: release["material_indexes"][key]})
        verify_files(root, read(root / index)["files"])
    verify_files(BUNDLE / cfg["rect_plan"], cfg["rect_files"])
    reference = BUNDLE / cfg["reference"]
    for name in recipes:
        tag = "inference/" + RECIPES[name][0]
        index = tag + ".sha256.json"
        verify_files(reference, {index: release["reference_indexes"][index]})
        verify_files(reference / tag, read(reference / index))


def runtime_venv(cfg):
    return Path(os.getenv("GENCAST_H100_VENV") or BUNDLE / cfg["venv"]).expanduser().resolve()


def mounts(cfg, recipe, session):
    case = BUNDLE / cfg["case"]
    model = BUNDLE / cfg["model"]
    audit = SOURCE / "audits"
    return [
        (runtime_venv(cfg), "/qktask/venv060"),
        (SOURCE / "gencast/model", PROJECT),
        (model / "weights.npz", ASSETS + "/params/GenCast 0p25deg <2019.npz"),
        (model / "stats", ASSETS + "/stats"),
        (case / "dataset", ASSETS + "/dataset"),
        (case / "static-graphs/shared", "/aligned-graph-cache"),
        (BUNDLE / cfg["rect_plan"], "/rect-plan"),
        (WRAPPER / "h3", "/candidate"), (WRAPPER, "/aligned-wrapper"),
        (WRAPPER / "runner", "/audit-runner"),
        (SOURCE / "gencast/infer/runtime/h100", "/aligned-runtime"),
        (audit / "h100", "/qktask/h100"),
        (audit / "h100/install-manifest.json", "/qktask/install-manifest.json"),
        (audit / "prng-equality-cpu.json", "/qktask/prng-equality-cpu.json"),
        (SOURCE / "performance", "/comparison"),
        (BUNDLE / cfg["reference"] / "inference" / recipe, "/reference"),
        (session, "/audit-output"),
    ]


def container(cfg, bindings, uuid):
    command = ["docker", "run", "--rm", "--network", "none", "--runtime", "runc",
               "--gpus", "device=" + uuid, "--shm-size", "16g",
               "--user", "{}:{}".format(os.getuid(), os.getgid()),
               "-v", "/dev/null:/var/run/nvidia-container-devices/" + uuid + ":ro"]
    for host, target in bindings:
        mount = "type=bind,src={},dst={}".format(host, target)
        command.extend(["--mount", mount if target == "/audit-output" else mount + ",readonly"])
    env = dict(cfg["environment"], NVIDIA_VISIBLE_DEVICES=uuid)
    for name, value in env.items():
        command.extend(["-e", name + "=" + value])
    return command + ["--entrypoint", PYTHON, cfg["image"], "/aligned-wrapper/clone3_compat_exec.py", "--", PYTHON]


def commands(uuid, steps, leads, gate_sha):
    gate = "/audit-output/fullshape.json"
    return [
        ["/aligned-wrapper/tf32_qk_060.py", gate, uuid],
        ["/candidate/run_rect_av_x3_h3.py", "--variant", "h3", "--steps", str(steps),
         "--uuid", uuid, "--gate", gate, "--gate-sha", gate_sha, "--run", "/audit-output/run"],
        ["/comparison/infer_compare.py", "--reference-zarr", "/reference/prediction.zarr",
         "--candidate-zarr", "/audit-output/run/output/prediction.zarr", "--lead-hours", leads,
         "--reference-label", "H100 frozen H3", "--candidate-label", "H100 delivery H3",
         "--output-dir", "/audit-output/vs-h100"],
    ]


def gpu_query(device, field):
    return subprocess.check_output(["nvidia-smi", "-i", str(device), field,
                                    "--format=csv,noheader,nounits"], universal_newlines=True).strip()


def require_idle(uuid):
    for sample in range(3):
        row = gpu_query(uuid, "--query-gpu=uuid,name,memory.used,utilization.gpu")
        found, name, memory, util = [s.strip() for s in next(csv.reader([row]))]
        pids = gpu_query(uuid, "--query-compute-apps=pid")
        if found != uuid or "H100" not in name or pids or int(memory) > 1024 or int(util) != 0:
            raise RuntimeError("H100 is occupied or ineligible: " + row + ", processes: " + pids)
        if sample < 2:
            time.sleep(3)


def run_stage(label, cmd, log):
    print(label, flush=True)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, errors="replace") as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        log.flush()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def dispatch(args, parser):
    cfg = read(RELEASE / "configs/h100.json")
    if args.qk is not None:
        parser.error("--qk applies to BW1100. H100 H3 uses native JAX HIGH for QK.")
    if args.list:
        print("h100 | GenCast optimized H3 | infer-short3, infer-full30 | 1 GPU")
        return 0
    if args.workload and args.workload not in RECIPES:
        parser.error("Released H100 workloads: infer-short3, infer-full30")
    if args.check:
        check_materials(cfg, [args.workload] if args.workload else RECIPES)
        print("H100 source, model, case, rectangular plan and frozen predictions verified.")
        return 0
    if not args.workload or (args.devices is None and not args.plan):
        parser.error("Choose an H100 inference workload and specify --devices CARD for execution.")
    if args.devices is not None and args.devices < 0:
        parser.error("--devices must be a nonnegative physical GPU index.")
    work = args.work.expanduser().resolve()
    if work == BUNDLE or work in BUNDLE.parents or BUNDLE in work.parents:
        parser.error("--work must be separate from the delivery bundle.")
    recipe, steps, leads = RECIPES[args.workload]
    parent = work / "runs" / RELEASE.name
    session = parent / ("<run-id>" if args.plan else "h100-{}-{}".format(recipe, secrets.token_hex(8)))
    bindings = mounts(cfg, recipe, session)
    if args.plan:
        uuid = "<selected-H100-UUID>"
        print(json.dumps(dict(status="PLAN_ONLY", platform="h100", case=args.case, workload=args.workload,
                              variant=cfg["variant"], qk="native_JAX_HIGH", av="TF32_TF32_F32_X3",
                              devices=[] if args.devices is None else [args.devices], forecast_steps=steps,
                              seed=cfg["seed"], reference=str(BUNDLE / cfg["reference"] / "inference" / recipe),
                              results=str(session), image=cfg["image"], venv=str(runtime_venv(cfg)),
                              container_prefix=container(cfg, bindings, uuid),
                              native_commands=commands(uuid, steps, leads, "<fresh-gate-sha256>")), indent=2))
        return 0
    check_materials(cfg, [args.workload])
    python = runtime_venv(cfg) / "bin/python"
    if not python.is_symlink() and not python.is_file():
        raise ValueError("Set GENCAST_H100_VENV to the GPU45-compatible JAX 0.6.0 venv: " + str(runtime_venv(cfg)))
    subprocess.run(["docker", "image", "inspect", cfg["image"]], stdout=subprocess.DEVNULL, check=True)
    uuid = gpu_query(args.devices, "--query-gpu=uuid")
    if not uuid.startswith("GPU-") or "\n" in uuid:
        raise ValueError("Expected one physical H100 UUID")
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    if work.stat().st_uid != os.getuid() or not os.access(str(work), os.W_OK):
        raise ValueError("--work must be owned and writable by the current user")
    # A host-wide lock also covers launches from different accounts and work directories.
    with socket.socket(socket.AF_UNIX) as lock:
        lock.bind("\0gencast-h100-" + uuid)
        require_idle(uuid)
        session.mkdir(parents=True, exist_ok=False)
        print("Results:", session, flush=True)
        print("Session log:", session / "host.log", flush=True)
        prefix = container(cfg, bindings, uuid)
        with (session / "host.log").open("x", 1) as log:
            gate, _, compare = commands(uuid, steps, leads, "")
            run_stage("H100 QK qualification", prefix + gate, log)
            gate_sha = digest(session / "fullshape.json")
            require_idle(uuid)
            run_stage("H100 optimized H3 inference", prefix + commands(uuid, steps, leads, gate_sha)[1], log)
            run_stage("Compare predictions with frozen H100", prefix + compare, log)
    return 0
