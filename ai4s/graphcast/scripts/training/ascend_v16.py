"""Launch the pinned Ascend V16 model and its rank-local operator adapters."""
import json
import os
from pathlib import Path
import subprocess

from training_source_catalog import pinned_runtime
from training_profile import digest, load_profile, verify_tree

NAME = "910c-v16-hybrid-mm"
WORKER = Path(__file__).with_name("ascend_v16_worker.py")
ARCHIVE = Path("tools/training/experiments/ascend_v16_hybrid_mm/archive")
MODEL_MANIFEST = "provenance/training/ascend-v16-static-gather/model-manifest.json"
ROLLOUTS = (1, 1, 1, 6, 6, 6, 12, 12)
SHARD_SHA = "f277accdd54a8d652b2357035fde107fc80f7cdcfceb71d0ba155ed92b3c02a3"


def read(path):
    return json.loads(path.read_text())


def require_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"V16 SHA256 mismatch: {path}")


def bind(args, contract):
    if not all((args.diagnostic_runtime, args.flaggems_source_root, args.corpus, args.stats, args.pretrained_checkpoint)):
        raise ValueError("V16 requires the adaptation/model package, FlagGems runtime, corpus, stats and initial weights")
    package = Path(args.diagnostic_runtime).resolve()
    repo, model = package / "adaptation", package / "model"
    source, out = Path(args.flaggems_source_root).resolve(), Path(args.output_dir).resolve()
    config, corpus, stats, initial = map(Path, [args.config, args.corpus, args.stats, args.pretrained_checkpoint])
    if any(out == p or out in p.parents or p in out.parents for p in
           (package, model.resolve(), repo.resolve(), source, corpus.resolve().parent, stats.resolve(), initial.resolve())):
        raise ValueError("V16 output overlaps a protected input")
    recipe, policy = load_profile(NAME)
    origin = policy["source_provenance"]
    lock_file = repo / origin["lock"]
    require_hash(lock_file, origin["sha256"])
    lock = read(lock_file)
    source_manifest = source / "retest-source-manifest.json"
    current = pinned_runtime(policy)
    if lock["runtime"]["manifest_sha256"] != current["historical_manifest_sha256"]:
        raise ValueError("V16 historical source mismatch")
    require_hash(source_manifest, current["accepted_manifest_sha256"])
    source_count = verify_tree(source, read(source_manifest))
    require_hash(repo / MODEL_MANIFEST, lock["model"]["active_source_manifest_sha256"])
    model_count = verify_tree(model, read(repo / MODEL_MANIFEST))
    archive = repo / ARCHIVE
    for name, sha in lock["historical_sources_sha256"].items():
        require_hash(archive / name, sha)
    inputs = recipe["input_sha256"]
    for path, sha in [(config, inputs["config"]), (initial, inputs["initial"]), (corpus, inputs["corpus"]),
                      *((stats / k, v) for k, v in inputs["stats"].items())]:
        require_hash(path, sha)
    shard, = read(corpus)["shards"]
    require_hash(corpus.parent / shard["path"], SHARD_SHA)
    if source_count != lock["runtime"]["files"]:
        raise ValueError("V16 runtime inventory mismatch")
    argv = list(contract["engine_argv"])
    # The rank runs inside the frozen model tree. Resolve caller-relative inputs
    # here, while they still refer to the same files that passed the SHA checks.
    for flag, path in (("--config", model / recipe["model_config"]), ("--stats-dir", stats),
                       ("--corpus-manifest", corpus), ("--init-checkpoint", initial)):
        argv[argv.index(flag) + 1] = str(path.resolve())
    # The archived worker uses the six torchrun prefix tokens to locate the adapter.
    command = [*contract["launch_command"][:6], str(model / "scripts/validation/run_training_with_native_io.py"),
               "--layernorm-report", str(out / "layernorm-routing.json"), "--copy-report", str(out / "copy-routing.json"),
               str(model / "scripts/training/run_official_epoch_training.py"), *argv]
    plan = dict(command=command, model=str(model), new_source=str(source), output_dir=str(out), archive=str(archive),
                backend="flaggems", mode=args.mode, matrix_policy="hybrid", matrix_method="native-functional",
                clip_routing=True, project_routes=True, observer="none" if args.mode != "coverage" else "NPU profiler",
                expected_ln_sha=read(source_manifest)["src/flag_gems/ops/layernorm.py"],
                expected_operator_sha256=lock["operator_sha256"], native_cases=policy["native_cases"])
    return plan, dict(model_files=model_count, runtime_files=source_count, data_verified=True,
                      model_manifest=lock["model"]["active_source_manifest_sha256"],
                      source_manifest=current["accepted_manifest_sha256"], peak_tflops_per_device=182.565)


def execute(args, contract):
    plan, receipt = bind(args, contract)
    if args.check_profile:
        print(json.dumps(receipt))
        return 0
    out = Path(plan["output_dir"])
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("launch-plan", contract), ("launch", plan), ("preflight", receipt)):
        (out / (name + ".json")).write_text(json.dumps(data, indent=2))
    env = dict(os.environ, **contract["environment"])
    env["PYTHONPATH"] = os.pathsep.join([str(Path(plan["new_source"]) / "src"), str(Path(plan["model"]) / "src"),
                                         *filter(None, os.getenv("PYTHONPATH", "").split(os.pathsep))])
    rc = subprocess.call(contract["launch_command"], cwd=plan["model"], env=env)
    if rc:
        return rc
    route = read(out / "hybrid-matrix-routing.json")
    if (route.get("method") != "native-functional" or set(route["native_cases"]) != set(plan["native_cases"])
            or any(n <= 0 for n in route["native_cases"].values())):
        raise ValueError("device receipt does not confirm all five native signatures")
    precision = read(out / "exit-precision.json")["precision"]
    if not precision["npu_matmul_allow_hf32"] or not precision["npu_conv_allow_hf32"]:
        raise ValueError("expected NPU HF32")
    if args.mode == "coverage":
        return native_coverage_control(plan, contract, env)
    return 0


def native_coverage_control(candidate, contract, env):
    """Capture the per-R denominator with the same trainer and sampling order."""
    out = Path(candidate["output_dir"]) / "native-control"
    out.mkdir(exist_ok=False)
    engine = Path(candidate["model"]) / "scripts/training/run_official_epoch_training.py"
    argv = candidate["command"][candidate["command"].index(str(engine)) + 1:]
    for key, path in (("--run-dir", out / "run"), ("--save-checkpoint", out / "run/final_checkpoint.pt")):
        argv[argv.index(key) + 1] = str(path)
    plan = dict(candidate, output_dir=str(out), backend="native", command=[str(engine), *argv])
    path = out / "launch.json"
    path.write_text(json.dumps(plan, indent=2))
    env = dict(env, GRAPHCAST_FLAGOS_MODE="off", FLAGOS_REPLACE="0", GRAPHCAST_FLAGGEMS_OPS="",
               GRAPHCAST_TRITON_GRAPH_FUSION="0", GRAPHCAST_OPT_STATIC_GATHER="0",
               GRAPHCAST_TRAINING_NATIVE_COPY_IO="0", GRAPHCAST_V13_PATHS="",
               GRAPHCAST_FLAGGEMS_SOURCE_ROOT="", TRITON_CACHE_DIR=str(out/"cache/triton"),
               XDG_CACHE_HOME=str(out/"cache/xdg"), FLAGGEMS_CACHE_DIR=str(out/"cache/flaggems"))
    candidate_src = Path(candidate["new_source"]).resolve() / "src"
    env["PYTHONPATH"] = os.pathsep.join(p for p in env.get("PYTHONPATH", "").split(os.pathsep)
                                        if p and Path(p).resolve() != candidate_src)
    command = [*contract["launch_command"][:-1], str(path)]
    return subprocess.call(command, cwd=plan["model"], env=env)
