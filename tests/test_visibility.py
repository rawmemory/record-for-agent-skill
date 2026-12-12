"""Consent and replay tests. All folders and identifiers are synthetic."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import rfa_context as rfa


class VisibilityTests(unittest.TestCase):
    def record(self, **extra):
        return {
            "id": "01234567-1234-1234-1234-123456789abc", "sessionID": "sample",
            "startedAt": 1800000000000, "endedAt": 1800000010000,
            "sha256": "a" * 64, "sequence": 1, "byteCount": 4, **extra,
        }

    def loose(self, root, name, **extra):
        root.mkdir(exist_ok=True)
        (root / f"{name}.json").write_text(json.dumps(self.record(**extra)))
        (root / f"{name}.m4a").write_bytes(b"test")
        (root / f"{name}.txt").write_text("synthetic transcript")

    def test_skips_sidecars_for_private_unknown_malformed_and_conflicting_tiers(self):
        for flags in ({"privacyTier": "local_only"}, {"privacy_tier": "private"}, {"privacyTier": None},
                      {"localOnly": True}, {"privacyTier": "shareable", "local_only": True}):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as folder:
                self.loose(Path(folder), "clip", **flags)
                with patch.object(rfa, "_find_matching_external_transcript", side_effect=AssertionError("read private text")):
                    groups, stats = rfa.discover_groups([Path(folder)])
                self.assertEqual(groups, [])
                self.assertEqual(stats["restricted_segments_excluded"], 1)
                self.assertNotIn("synthetic transcript", json.dumps(stats, default=str))

    def test_webdav_withdrawal_wins_over_older_native_copy_in_either_order(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "native", Path(folder) / "remote"
            b.mkdir()
            self.loose(a, "clip", privacyTier="shareable")
            self.loose(a, "other", id="other-id")
            with zipfile.ZipFile(b / "sample.ctxaudio.zip", "w") as packet:
                packet.writestr("manifest.json", json.dumps(self.record(privacyTier="local_only", sha256="b" * 64)))
                packet.writestr("recording.m4a", b"test")
            for order in ([a, b], [b, a]):
                groups, stats = rfa.discover_groups(order)
                self.assertEqual([s.segment_id for g in groups for s in g.segments], ["other-id"])
                self.assertEqual(stats["restricted_segments_excluded"], 1)

    def test_native_grant_missing_start_still_revokes_old_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.loose(root, "first", privacyTier="shareable")
            groups, _ = rfa.discover_groups([root])
            self.assertEqual(len(groups), 1)
            (root / "hidden.json").write_text(json.dumps({"id": self.record()["id"].upper(), "privacyTier": "local_only"}))
            groups, _ = rfa.discover_groups([root])
            self.assertEqual(groups, [])

