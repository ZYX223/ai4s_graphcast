"""Exercise source-archive trust, relocation, and exclusive publication without hardware."""

import hashlib
import importlib.util
import json
import stat
import tempfile
import unittest
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[1] / "tools"
spec = importlib.util.spec_from_file_location(
    "operator_source_archive", TOOLS / "operator_source_archive.py"
)
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class SourceArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / "source"
        self.name = "src/flag_gems/ops/add.py"
        self.file = self.source / self.name
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"# pinned\n")
        self.raw = json.dumps({self.name: archive.sha256(self.file.read_bytes())}).encode()
        self.manifest = self.source / archive.MANIFEST
        self.manifest.write_bytes(self.raw)
        self.package = self.work / "source.zip"
        self.destination = self.work / "moved"
        pin = patch.object(archive, "policy_sha256", return_value=archive.sha256(self.raw))
        self.policy = pin.start()
        self.addCleanup(pin.stop)

    def export(self):
        return archive.export_snapshot("c550-c03e", self.source, self.package)

    def restore(self):
        return archive.import_snapshot("c550-c03e", self.package, self.destination)

    def test_relocation_and_repeatable_export(self):
        (self.source / "machine.log").write_text("local only")
        receipt = self.export()
        previous = self.package.read_bytes()
        self.package.unlink()
        self.export()
        self.assertEqual(self.package.read_bytes(), previous)
        self.assertEqual(self.restore(), receipt)
        self.assertEqual((self.destination / self.name).read_bytes(), self.file.read_bytes())
        self.assertEqual((self.destination / archive.MANIFEST).read_bytes(), self.raw)
        self.assertFalse((self.destination / "machine.log").exists())
        with self.assertRaises(FileExistsError):
            self.export()
        with self.assertRaises(FileExistsError):
            self.restore()

    def test_export_requires_matching_bytes_for_all_manifest_files(self):
        self.file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.export()
        self.file.unlink()
        with self.assertRaises(FileNotFoundError):
            self.export()
        self.assertFalse(self.package.exists())

    def test_overlap_leaves_source_tree_untouched(self):
        nested = self.source / "nested"
        with self.assertRaisesRegex(ValueError, "overlaps"):
            archive.export_snapshot("c550-c03e", self.source, nested / "source.zip")
        self.assertFalse(nested.exists())

    def test_source_symlink_is_rejected(self):
        other = self.work / "external"
        self.file.rename(other)
        self.file.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "regular source file"):
            self.export()
        self.assertFalse(self.package.exists())

    def test_wrong_profile_or_untrusted_manifest(self):
        self.export()
        self.policy.return_value = "f" * 64
        with self.assertRaisesRegex(ValueError, "training policy"):
            self.restore()
        self.assertFalse(self.destination.exists())

    def test_import_rejects_extra_duplicate_changed_and_symlink(self):
        for scenario in ("extra", "duplicate", "changed", "symlink"):
            with self.subTest(scenario=scenario), zipfile.ZipFile(self.package, "w") as z:
                archive.write_member(z, archive.MANIFEST, self.raw)
                if scenario == "symlink":
                    info = zipfile.ZipInfo(self.name)
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    z.writestr(info, self.file.read_bytes())
                else:
                    data = b"changed" if scenario == "changed" else self.file.read_bytes()
                    archive.write_member(z, self.name, data)
                if scenario == "extra":
                    archive.write_member(z, "../escape", b"untrusted")
                if scenario == "duplicate":
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        archive.write_member(z, self.name, self.file.read_bytes())
            with self.subTest(scenario=scenario), self.assertRaises(ValueError):
                self.restore()
            self.assertFalse(self.destination.exists())
            self.assertFalse((self.work / "escape").exists())

    def test_missing_member(self):
        with zipfile.ZipFile(self.package, "w") as z:
            archive.write_member(z, archive.MANIFEST, self.raw)
        with self.assertRaisesRegex(ValueError, "archive members"):
            self.restore()
        self.assertFalse(self.destination.exists())

    def test_unsafe_manifest_names(self):
        for name in (
            "../escape",
            "/escape",
            "src//nested",
            "dir/./x",
            "C:\\escape",
            archive.MANIFEST,
        ):
            with self.subTest(name=name):
                data = json.dumps({name: "0" * 64}).encode()
                with self.assertRaisesRegex(ValueError, "unsafe manifest"):
                    archive.read_manifest(data, archive.sha256(data))

    def test_concurrent_restore_has_one_complete_winner(self):
        self.export()
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = [executor.submit(self.restore) for _ in range(2)]
        errors = [result.exception() for result in results if result.exception()]
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], FileExistsError)
        self.assertEqual((self.destination / self.name).read_bytes(), self.file.read_bytes())

    def test_publish_preserves_newly_created_empty_destination(self):
        staged = self.work / "ready"
        staged.mkdir()
        self.destination.mkdir()
        with self.assertRaises(FileExistsError):
            archive.publish_directory(staged, self.destination)
        self.assertTrue(staged.is_dir())


class PolicyTest(unittest.TestCase):
    def test_real_policies_are_independent_of_archive(self):
        self.assertEqual(archive.policy_sha256("c550-parent")[:8], "6fab0c5f")
        self.assertEqual(archive.policy_sha256("810e-clip-six")[:8], "a314a288")
        self.assertEqual(archive.policy_sha256("bw1101-mm-full-store")[:8], "5f54dd3a")
        pin = archive.ROOT / "tools/c550_reproduction/locks/flaggems-accepted.json"
        self.assertEqual(
            hashlib.sha256(pin.read_bytes()).hexdigest(),
            "c03eb85f35abaf90665d922013f3ffe67f5c97b9bd919df60dd4d23c11510227",
        )
        self.assertEqual(
            archive.policy_sha256("c550-c03e"),
            "df65cf92496e800b1af0af363422c3f68192a06913b05e9d28aa52d636d4b0ef",
        )
