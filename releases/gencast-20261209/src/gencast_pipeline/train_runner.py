"""Public cross-platform training entry."""

from gencast_pipeline.common.dispatch import platform_main


def main(argv=None) -> int:
    return platform_main("train_runner", argv)


if __name__ == "__main__":
    raise SystemExit(main())
