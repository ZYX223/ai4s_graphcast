"""Resolve BW1100 QK backend and determinism command-line options."""

OFFICIAL200_XLA_FLAGS = "--xla_disable_hlo_passes=horizontal_loop_fusion"
DETERMINISTIC_XLA_FLAGS = (
    "--xla_gpu_exclude_nondeterministic_ops=true " + OFFICIAL200_XLA_FLAGS
)
DETERMINISTIC_UNSET = (
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "TF_FORCE_UNIFIED_MEMORY",
)


def add_inference_options(parser) -> None:
    parser.add_argument(
        "--flagtree-qk",
        choices=("off", "on"),
        default="off",
        help="Use FlagTree/FlagOS QK when 'on' (default: off)",
    )
    parser.add_argument(
        "--deterministic",
        choices=("off", "on"),
        default="off",
        help="Enable deterministic XLA when 'on' (default: off)",
    )


def inference_xla_flags(flagtree_qk: str, deterministic: str) -> str | None:
    if deterministic == "on":
        return DETERMINISTIC_XLA_FLAGS
    if flagtree_qk == "on":
        return OFFICIAL200_XLA_FLAGS
    return None


def inference_environment(flagtree_qk: str, deterministic: str) -> dict[str, str]:
    """Environment applied to numerical phases, including asset verification."""
    environment = {}
    flags = inference_xla_flags(flagtree_qk, deterministic)
    if flags:
        environment["XLA_FLAGS"] = flags
    if flagtree_qk == "on" or deterministic == "on":
        environment["XLA_MODE"] = "native"
    if deterministic == "on":
        environment.update(
            XLA_CLIENT_MEM_FRACTION="0.8",
            XLA_PYTHON_CLIENT_PREALLOCATE="true",
        )
    return environment


def resolved_numerics(flagtree_qk: str, deterministic: str) -> dict:
    if flagtree_qk == "on":
        experiment = "B16" if deterministic == "on" else "B15"
        qk_backend = "flagtree"
    else:
        experiment = "B12" if deterministic == "off" else "B12-deterministic"
        qk_backend = "private_xf32"
    return {
        "experiment": experiment,
        "qk_backend": qk_backend,
        "flagtree_qk": flagtree_qk,
        "deterministic": deterministic == "on",
        "xla_flags": inference_xla_flags(flagtree_qk, deterministic),
        "allocator_environment": inference_environment(flagtree_qk, deterministic),
        "jax_wheel_build": "20261109",
        "jax_base": "0.6.0",
        "jaxlib_base": "0.6.0",
    }
