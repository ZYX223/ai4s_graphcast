"""Legacy 810E probe entry. The launcher uses platforms.ppu_devices directly."""

if __name__ == "__main__":
    import runpy
    from pathlib import Path

    runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "platforms/ppu_devices.py"), run_name="__main__"
    )
elif __package__ == "scripts.inference":
    from ..platforms.ppu_devices import MASK, select_for_worker, selection_policy
else:
    from platforms.ppu_devices import MASK, select_for_worker, selection_policy

__all__ = ["MASK", "select_for_worker", "selection_policy"]
