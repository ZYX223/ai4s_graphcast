"""Bind the three versioned c03e modules before GraphCast's eager package imports."""
import hashlib
import importlib
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path


PINNED_MODULES = ("backend", "autoregressive_inference", "operator_profile")


def pinned_modules(model_hashes):
    return {
        f"graphcast_compat.{name}": {
            "path": f"src/c550_c03e/{name}.py",
            "sha256": model_hashes[f"src/graphcast_compat/{name}.py"],
        }
        for name in PINNED_MODULES
    }


class _VerifiedSource(SourceFileLoader):
    """Compile the exact bytes just hashed, including when a stale .pyc exists."""

    def __init__(self, fullname, path, expected):
        super().__init__(fullname, str(path))
        self.expected = expected

    def get_code(self, fullname):
        source = self.get_data(self.path)
        if hashlib.sha256(source).hexdigest() != self.expected:
            raise ValueError(f"c550-c03e model source drift: {self.path}")
        return self.source_to_code(source, self.path)


def bind_model_imports(root, modules):
    # Package initialization imports google_small, which itself imports backend.
    # Replacing backend after that would leave old function references in use.
    if any(name == "graphcast_compat" or name.startswith("graphcast_compat.") for name in sys.modules):
        raise ValueError("c550-c03e requires a fresh worker before importing graphcast_compat")
    package = importlib.util.find_spec("graphcast_compat")
    if package is None or package.origin != str(root / "src/graphcast_compat/__init__.py"):
        raise ValueError("c550-c03e unexpected graphcast_compat package origin")

    class PinnedModules:
        def find_spec(self, fullname, path=None, target=None):
            if fullname in modules:
                record = modules[fullname]
                filename = root / record["path"]
                loader = _VerifiedSource(fullname, filename, record["sha256"])
                return importlib.util.spec_from_file_location(fullname, filename, loader=loader)
            return None

    finder = PinnedModules()
    sys.meta_path.insert(0, finder)
    try:
        for name, record in modules.items():
            module = importlib.import_module(name)
            if Path(module.__file__).resolve() != root / record["path"]:
                raise ValueError(f"c550-c03e unexpected module origin: {name}")
    finally:
        sys.meta_path.remove(finder)
