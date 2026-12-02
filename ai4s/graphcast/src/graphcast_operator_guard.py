"""Check the FlagGems modules actually loaded by a worker against its launch lock."""
import hashlib
import json
from pathlib import Path


def verify_loaded_modules(env, modules):
    root = Path(env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"]).resolve()
    raw = Path(env["GRAPHCAST_OPERATOR_LOCK_FILE"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != env["GRAPHCAST_OPERATOR_LOCK_SHA256"]:
        raise ValueError("operator lock file changed after launch")
    files = json.loads(raw)["files"]
    package_root = root / "src/flag_gems"
    package = getattr(modules.get("flag_gems"), "__file__", None)
    if not package or Path(package).resolve() != package_root / "__init__.py":
        raise ValueError("foreign FlagGems package imported")
    checked = {}
    for name, module in tuple(modules.items()):
        if module is None or (name != "flag_gems" and not name.startswith("flag_gems.")):
            continue
        path = getattr(module, "__file__", None)
        if path is None:
            locations = tuple(getattr(module, "__path__", ()))
            if locations and all(Path(item).resolve().is_relative_to(package_root) for item in locations):
                continue
            raise ValueError(f"unknown FlagGems module origin: {name}")
        path = Path(path).resolve()
        if not path.is_relative_to(package_root):
            raise ValueError(f"foreign FlagGems module {name}: {path}")
        key = path.relative_to(root).as_posix()
        if key not in checked:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if files.get(key) != actual:
                raise ValueError(f"imported operator source differs: {key}")
            checked[key] = actual
    return checked


def guard_external_imports(env, modules, meta_path):
    """Check lazy imports in frozen external workers where the backend cannot be edited."""
    from importlib.machinery import PathFinder

    if not env.get("GRAPHCAST_OPERATOR_LOCK_FILE"):
        return
    root = Path(env["GRAPHCAST_FLAGGEMS_SOURCE_ROOT"]).resolve()
    raw = Path(env["GRAPHCAST_OPERATOR_LOCK_FILE"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != env["GRAPHCAST_OPERATOR_LOCK_SHA256"]:
        raise ValueError("operator lock file changed after launch")
    records = json.loads(raw)["files"]
    if "flag_gems" in modules:
        verify_loaded_modules(env, modules)

    class LockedFlagGemsFinder:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "flag_gems" and not fullname.startswith("flag_gems."):
                return None
            spec = PathFinder.find_spec(fullname, path, target)
            if spec is None:
                raise ModuleNotFoundError(fullname, name=fullname)
            package = root / "src/flag_gems"
            if spec.origin is None:
                locations = list(spec.submodule_search_locations or ())
                if locations and all(Path(loc).resolve().is_relative_to(package) for loc in locations):
                    return spec
                raise ImportError(f"unverified FlagGems namespace: {fullname}")
            source = Path(spec.origin).resolve()
            if not source.is_relative_to(package):
                raise ImportError(f"foreign FlagGems module {fullname}: {source}")
            name = source.relative_to(root).as_posix()
            if hashlib.sha256(source.read_bytes()).hexdigest() != records.get(name):
                raise ImportError(f"imported operator source differs: {name}")
            return spec

    meta_path.insert(0, LockedFlagGemsFinder())
