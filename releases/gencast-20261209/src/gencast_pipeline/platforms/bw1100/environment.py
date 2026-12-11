"""BW1100 container environment and legacy-path mount contract."""

from pathlib import Path

from gencast_pipeline import delivery

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "gencast/model"
INFER = ROOT / "gencast/infer/bw1100"
TRAIN = ROOT / "gencast/train/bw1100"
RUNTIME = ROOT / "gencast/infer/runtime/bw1100"
AUDITS = ROOT / "audits/bw1100"
OUTPUTS = delivery.OUTPUT
INFER_OUTPUTS = OUTPUTS / "infer/bw1100"
TRAIN_OUTPUTS = OUTPUTS / "train/bw1100"
NATIVE_LIBRARY = ROOT / "native/bw1100/libgencast_selective_xf32_ffi.so"
CONTAINER_LIBRARY = "/aligned/native/libgencast_selective_xf32_ffi.so"

ENVIRONMENT = delivery.ENVIRONMENT / "conda-env"
IMAGE = delivery.IMAGE
PREFIX = delivery.PREFIX
PYTHON = PREFIX + "/bin/python"
RUNTIME_SHA = "40300239aa8813cc394c918e0429bb472e87419fc2f26af34a40793b7f9c96c9"
DRIVER_LD = ":".join(
    (
        "/opt/hyhal/lib",
        "/opt/hyhal/hsa/lib",
        PREFIX + "/flagos-runtime/lib",
        PREFIX + "/lib",
        "/public/software/compiler/dtk-26.04/lib",
        "/public/software/compiler/dtk-26.04/hip/lib",
        "/public/software/compiler/dtk-26.04/lib64",
        "/public/software/compiler/dtk-26.04/llvm/lib",
        "/public/software/compiler/dtk-26.04/aillvm/lib",
        "/public/software/compiler/dtk-26.04/.hyhal/hydm/lib",
    )
)


def compatibility_mounts() -> list[str]:
    """Keep numerical entry paths stable while host outputs are platform-scoped."""
    return [
        "-v",
        f"{ROOT}:/aligned:ro",
        "-v",
        f"{MODEL}:/aligned/gencast/model:ro",
        "-v",
        f"{RUNTIME}:/aligned/gencast/infer/runtime:ro",
        "-v",
        f"{AUDITS}:/aligned/audits:ro",
        "-v",
        f"{NATIVE_LIBRARY}:{CONTAINER_LIBRARY}:ro",
        "-v",
        f"{ENVIRONMENT}:{PREFIX}:ro",
        "-v",
        f"{delivery.OVERLAY}:/gencast-deps:ro",
        *[arg for role in delivery.MATERIAL_MOUNTS for arg in ("--mount", delivery.material_mount(role))],
        "-v",
        "/opt/hyhal:/opt/hyhal:ro",
    ]


def numerical_environment() -> list[str]:
    return [
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONPATH=/gencast-deps:/aligned",
        "-e",
        "JAX_DEFAULT_MATMUL_PRECISION=highest",
        "-e",
        "JAX_ENABLE_COMPILATION_CACHE=false",
        "-e",
        "OPENBLAS_NUM_THREADS=8",
        "-e",
        "OMP_NUM_THREADS=8",
        "-e",
        "MKL_NUM_THREADS=8",
        "-e",
        "PYTHONUNBUFFERED=1",
        "-e",
        "JAX_THREEFRY_PARTITIONABLE=false",
        "-e",
        "JAX_DEFAULT_PRNG_IMPL=threefry2x32",
        "-e",
        "LD_LIBRARY_PATH=" + DRIVER_LD,
    ]


def create_container(name: str, hcu: int | None = None) -> list[str]:
    command = [
        "docker",
        "create",
        "--name",
        name,
        "--label",
        "com.zym.owner=gencast-qk-bw1100",
        "--runtime",
        "runc",
        "--network",
        "none",
        "--cpus",
        "16",
        "--shm-size",
        "16g",
        "--cap-add",
        "SYS_NICE",
        *compatibility_mounts(),
        "-v",
        f"{INFER}:/aligned/gencast/infer:ro",
        "-v",
        f"{INFER_OUTPUTS}:/aligned/outputs/infer:rw",
        *numerical_environment(),
        "-e",
        "XLA_PYTHON_CLIENT_PREALLOCATE=false",
    ]
    if hcu is None:
        command += [
            "-e",
            "JAX_PLATFORMS=cpu",
            "-e",
            "JAX_PLATFORM_NAME=cpu",
            "-e",
            "CUDA_VISIBLE_DEVICES=",
            "-e",
            "ROCR_VISIBLE_DEVICES=",
            "-e",
            "HIP_VISIBLE_DEVICES=",
        ]
    else:
        command += [
            "--device",
            "/dev/kfd",
            "--device",
            "/dev/dri",
            "--group-add",
            "video",
            "-e",
            "JAX_PLATFORMS=rocm",
            "-e",
            f"ROCR_VISIBLE_DEVICES={hcu}",
            "-e",
            "HIP_VISIBLE_DEVICES=0",
            "-e",
            "CUDA_VISIBLE_DEVICES=0",
        ]
    return command + ["--entrypoint", "bash", IMAGE, "-lc", "exec sleep infinity"]


def exec_python(
    container: str,
    *args: object,
    cpu: bool = False,
    extra_env: dict[str, str] | None = None,
    unset_env: tuple[str, ...] = (),
) -> list[str]:
    """Execute with an explicit numerical environment; never inherit XLA_FLAGS."""
    return [
        "docker",
        "exec",
        container,
        "env",
        "-u",
        "ROCBLAS_MATH_MODE",
        "-u",
        "XLA_FLAGS",
        "-u",
        "JAX_COMPILATION_CACHE_DIR",
        "-u",
        "JAX_PLATFORM_NAME",
        "-u",
        "GENCAST_DEVICE_PROFILE",
        *(argument for name in unset_env for argument in ("-u", name)),
        *(["JAX_PLATFORMS=cpu"] if cpu else []),
        *(f"{name}={value}" for name, value in (extra_env or {}).items()),
        PYTHON,
        "/aligned/gencast/infer/bw1100/numa_exec.py",
        PYTHON,
        *map(str, args),
    ]


def create_training_container(
    name: str, hcu: int, task_dir: Path | None = None
) -> list[str]:
    output_root = Path(task_dir) if task_dir is not None else TRAIN_OUTPUTS
    audit_output = output_root / "logs"
    runtime_root = (
        "/aligned/outputs/train/runs/_runtime"
        if task_dir is not None
        else "/aligned/outputs/train"
    )
    groups = sorted(
        {
            str(path.stat().st_gid)
            for path in (
                Path("/dev/kfd"),
                *Path("/dev/dri").glob("card*"),
                *Path("/dev/dri").glob("renderD*"),
            )
        }
    )
    return [
        "docker",
        "create",
        "--name",
        name,
        "--label",
        "com.zym.owner=gencast-qk-training-bw1100",
        "--runtime",
        "runc",
        "--network",
        "none",
        "--cpus",
        "24",
        "--shm-size",
        "16g",
        "--cap-add",
        "SYS_NICE",
        "--user",
        "0:0",
        "--device",
        "/dev/kfd",
        "--device",
        "/dev/dri",
        *[arg for group in groups for arg in ("--group-add", group)],
        *compatibility_mounts(),
        "-v",
        f"{TRAIN}:/aligned/gencast/train:ro",
        "-v",
        f"{TRAIN / 'model'}:/aligned/gencast/train/model:ro",
        "-v",
        f"{output_root}:/aligned/outputs/train:rw",
        "-v",
        f"{audit_output}:/aligned/outputs/audits:rw",
        "-e",
        f"PATH={PREFIX}/bin:/opt/hyhal/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        *numerical_environment(),
        "-e",
        f"HOME={runtime_root}/home",
        "-e",
        f"TMPDIR={runtime_root}/tmp",
        "-e",
        f"XDG_CACHE_HOME={runtime_root}/cache",
        "-e",
        "JAX_PLATFORMS=rocm",
        "-e",
        f"ROCR_VISIBLE_DEVICES={hcu}",
        "-e",
        "HIP_VISIBLE_DEVICES=0",
        "-e",
        "CUDA_VISIBLE_DEVICES=0",
        "-e",
        "XLA_PYTHON_CLIENT_ALLOCATOR=bfc",
        "-e",
        "XLA_PYTHON_CLIENT_PREALLOCATE=true",
        "-e",
        "XLA_PYTHON_CLIENT_MEM_FRACTION=0.85",
        "--entrypoint",
        "sleep",
        IMAGE,
        "infinity",
    ]
