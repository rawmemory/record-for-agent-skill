#!/usr/bin/env python3
"""Zero-API local ingestion, original-language ASR, and Dual-Factor (Voiceprint + LLM Context)
speaker diarization for Record for Agent.

Supports:
- Apple native iCloud Drive app folder (`~/Library/Mobile Documents/iCloud~dev~benzema~RecordForAgent~beta/Documents/Recordings/YYYY-MM-DD/`: `<time>_<seq>_<id>.m4a` + `.json` + optional `.txt`, zero Mac companion required)
- Google Drive synced folders (`<prefix>.manifest.json` + `<prefix>.m4a`/`.caf` + `.transcript-*`)
- WebDAV atomic packets (`*.ctxaudio.zip` containing `manifest.json` + `.m4a`)
- Legacy Mac Companion inbox (`~/.local/share/context-hub-v2/inbox/audio/`: `<id>.m4a` + `<id>.json`)

Never modifies, renames, or deletes source files. Cached transcripts, voiceprint embeddings,
and ONNX models live strictly under `~/.cache/record-for-agent/`.
"""

from __future__ import annotations

import argparse
import bisect
from collections import deque
import copy
import heapq
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:  # pragma: no cover - POSIX fallback
    msvcrt = None  # type: ignore[assignment]
import glob
import hashlib
import io
import json
import math
import os
from pathlib import Path
import plistlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Iterable
from typing import Any
import unicodedata
import urllib.request
import uuid
import wave
import zipfile
from zoneinfo import ZoneInfo

DEFAULT_ICLOUD_DRIVE_DIR = (
    Path.home()
    / "Library"
    / "Mobile Documents"
    / "iCloud~dev~benzema~RecordForAgent~beta"
    / "Documents"
    / "Recordings"
)
DEFAULT_LEGACY_INBOX_DIR = Path.home() / ".local" / "share" / "context-hub-v2" / "inbox" / "audio"
DEFAULT_INBOX_DIR = DEFAULT_ICLOUD_DRIVE_DIR
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "record-for-agent"
CONTEXT_HUB_MODELS_DIR = Path.home() / ".local" / "share" / "context-hub-v2" / "models"

SENSEVOICE_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
SENSEVOICE_FALLBACK_DIRS = (
    SENSEVOICE_DIR_NAME,
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
)
SENSEVOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{SENSEVOICE_DIR_NAME}.tar.bz2"
)
SENSEVOICE_SHA256 = "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"
SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
SILERO_VAD_SHA256 = "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"
SPEAKER_EMBED_NAME = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
SPEAKER_EMBED_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    f"{SPEAKER_EMBED_NAME}"
)
SPEAKER_EMBED_SHA256 = "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498"

NON_SPEECH_EVENTS = {"BGM", "Music", "Applause", "Noise"}
DEFAULT_SIM_THRESHOLD = 0.35
MIN_CLUSTER_DURATION_S = 1.2
VOICEPRINT_MATCH_THRESHOLD = 0.38
VOICEPRINT_MATCH_MARGIN = 0.08
SF_DATALESS = getattr(stat, "SF_DATALESS", 0x40000000)
_WIN_FILE_ATTRIBUTE_OFFLINE = getattr(stat, "FILE_ATTRIBUTE_OFFLINE", 0x1000)
_WIN_FILE_ATTRIBUTE_RECALL_ON_OPEN = getattr(stat, "FILE_ATTRIBUTE_RECALL_ON_OPEN", 0x00040000)
_WIN_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = getattr(stat, "FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS", 0x00400000)
_WINDOWS_CLOUD_PLACEHOLDER_ATTRS = (
    _WIN_FILE_ATTRIBUTE_OFFLINE
    | _WIN_FILE_ATTRIBUTE_RECALL_ON_OPEN
    | _WIN_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)


def _stat_is_dataless(st: Any) -> bool:
    """Return True when a stat result indicates a cloud-only/non-resident file on macOS or Windows."""
    if bool(getattr(st, "st_flags", 0) & SF_DATALESS):
        return True
    win_attrs = getattr(st, "st_file_attributes", 0)
    return isinstance(win_attrs, int) and bool(win_attrs & _WINDOWS_CLOUD_PLACEHOLDER_ATTRS)


def is_dataless_file(path: Path) -> bool:
    """Detect macOS FileProvider / iCloud Drive and Windows cloud-only placeholder files (including symlink targets) without opening."""
    for stat_fn in (os.lstat, os.stat):
        try:
            st = stat_fn(path)
        except OSError:
            continue
        if _stat_is_dataless(st):
            return True
    return False


def _is_icloud_drive_path(path: Path | str) -> bool:
    mobile_docs = str((Path.home() / "Library" / "Mobile Documents").expanduser())
    text = str(path)
    return text.startswith(mobile_docs) or "/Library/Mobile Documents/" in text


def _classify_os_error(exc: OSError) -> str:
    if isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EPERM):
        return "permission_denied"
    return "io_error"


def _safe_is_dir(path: Path) -> tuple[bool, OSError | None]:
    """Use os.stat directly so PermissionError / I/O errors are never swallowed (including Python 3.14+)."""
    is_dir, err, _ = _safe_stat_dir_identity(path)
    return is_dir, err


def _safe_stat_dir_identity(path: Path) -> tuple[bool, OSError | None, tuple[int, int] | None]:
    """Stat `path` once and return `(is_dir, error, (st_dev, st_ino) | None)`."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False, None, None
    except NotADirectoryError:
        return False, None, None
    except (ValueError, TypeError) as exc:
        return False, OSError(errno.EINVAL, str(exc)), None
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return False, None, None
        return False, exc, None
    if not stat.S_ISDIR(st.st_mode):
        return False, None, None
    ino = int(st.st_ino)
    ident = (int(st.st_dev), ino) if ino != 0 else None
    return True, None, ident


def _safe_is_file(path: Path) -> tuple[bool, OSError | None]:
    """Use os.stat directly so PermissionError / I/O errors are never swallowed (including Python 3.14+)."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return False, None
    except NotADirectoryError:
        return False, None
    except (ValueError, TypeError) as exc:
        return False, OSError(errno.EINVAL, str(exc))
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return False, None
        return False, exc
    return stat.S_ISREG(st.st_mode), None


def _sig_key(seg_id: str, sha256: str, sequence: int) -> str:
    return f"{seg_id}:{sha256}:{sequence}"


def _normalize_resolved_path(path: Path | str | None) -> str | None:
    if path is None:
        return None
    try:
        return str(Path(path).expanduser().resolve())
    except Exception:
        return os.path.normpath(str(path))


def _normalize_entry_path(path: Path | str | None) -> str | None:
    """Resolve the parent directory while preserving the final directory entry name (without dereferencing a file symlink)."""
    if path is None:
        return None
    p = Path(path).expanduser()
    name = p.name
    if not name or name in (".", ".."):
        return _normalize_resolved_path(p)
    parent_norm = _normalize_resolved_path(p.parent)
    if parent_norm:
        return os.path.join(parent_norm, name)
    return os.path.normpath(str(p))


class _NormalizedPathSet(frozenset):
    """Pre-normalized resolved path set for O(depth) ancestor membership checks without repeated resolve().

    On string misses, lazily builds a filesystem `(st_dev, st_ino)` index (plus case-aware missing
    entry anchors for evicted/non-existent paths) so case-alias paths on case-insensitive APFS/NTFS
    volumes match cleanly without ever conflating distinct directories on case-sensitive volumes.
    Optionally carries `unpaired_prefixes` for syncing recordings whose manifest/versioned sidecars
    have not arrived yet.
    """

    def __new__(
        cls,
        iterable: Iterable[str] = (),
        *,
        unpaired_prefixes: Iterable[str] = (),
        entry_only_paths: Iterable[str] = (),
        pinned_roots: Iterable[tuple[str, tuple[int, int] | None]] = (),
    ) -> "_NormalizedPathSet":
        obj = super().__new__(cls, iterable)
        obj._unpaired_prefixes = tuple(dict.fromkeys(p for p in unpaired_prefixes if isinstance(p, str) and p))
        obj._entry_only_paths = frozenset(p for p in entry_only_paths if isinstance(p, str) and p)
        obj._pinned_roots = tuple(pinned_roots)
        return obj

    def _identity_index(
        self,
    ) -> tuple[set[tuple[int, int]], dict[tuple[int, int], tuple[bool, set[tuple[str, ...]]]]]:
        cached = getattr(self, "_ident_index_cache", None)
        if cached is not None:
            return cached
        existing_idents: set[tuple[int, int]] = set()
        missing_anchors: dict[tuple[int, int], tuple[bool, set[tuple[str, ...]]]] = {}
        ci_by_anchor: dict[tuple[int, int], bool] = {}
        entry_only = getattr(self, "_entry_only_paths", frozenset())
        for r in self:
            try:
                st = os.lstat(r)
            except (FileNotFoundError, NotADirectoryError):
                st = None
            except OSError:
                continue
            if st is not None:
                if int(st.st_ino) != 0:
                    existing_idents.add((int(st.st_dev), int(st.st_ino)))
                if stat.S_ISLNK(st.st_mode) and r not in entry_only:
                    try:
                        st_t = os.stat(r)
                        if stat.S_ISDIR(st_t.st_mode) and int(st_t.st_ino) != 0:
                            existing_idents.add((int(st_t.st_dev), int(st_t.st_ino)))
                    except OSError:
                        pass
                continue
            # Non-existent path (e.g. an evicted `.icloud` logical path): anchor it at its nearest
            # existing directory inode and fold relative tail components only on case-insensitive volumes.
            cur = r
            tail_rev: list[str] = []
            while True:
                base = os.path.basename(cur)
                parent = os.path.dirname(cur)
                if not parent or parent == cur:
                    break
                if base:
                    tail_rev.append(base)
                cur = parent
                try:
                    anc_st = os.lstat(cur)
                except (FileNotFoundError, NotADirectoryError):
                    continue
                except OSError:
                    break
                if stat.S_ISLNK(anc_st.st_mode):
                    try:
                        anc_st = os.stat(cur)
                    except OSError:
                        break
                if stat.S_ISDIR(anc_st.st_mode) and tail_rev and int(anc_st.st_ino) != 0:
                    anc_ident = (int(anc_st.st_dev), int(anc_st.st_ino))
                    ci = ci_by_anchor.get(anc_ident)
                    if ci is None:
                        ci = _is_dir_case_insensitive(Path(cur))
                        ci_by_anchor[anc_ident] = ci
                    tail = tuple(c.casefold() for c in reversed(tail_rev)) if ci else tuple(reversed(tail_rev))
                    if anc_ident not in missing_anchors:
                        missing_anchors[anc_ident] = (ci, {tail})
                    else:
                        missing_anchors[anc_ident][1].add(tail)
                break
        result = (existing_idents, missing_anchors)
        self._ident_index_cache = result
        return result

    def _unpaired_prefix_index(
        self,
    ) -> tuple[dict[str, tuple[bool, set[str]]], dict[tuple[int, int], tuple[bool, set[str]]]]:
        """Lazily build O(1) parent -> (case_insensitive, stems) lookup tables once per scan."""
        cached = getattr(self, "_unpaired_prefix_index_cache", None)
        if cached is not None:
            return cached
        by_parent_norm: dict[str, tuple[bool, set[str]]] = {}
        by_parent_ident: dict[tuple[int, int], tuple[bool, set[str]]] = {}
        ci_by_parent: dict[str, bool] = {}
        for pref_str in getattr(self, "_unpaired_prefixes", ()):
            pref_p = Path(pref_str)
            pref_stem = pref_p.name
            if not pref_stem:
                continue
            pref_parent = pref_p.parent
            pref_parent_norm = _normalize_resolved_path(pref_parent) or os.path.normpath(str(pref_parent))
            ci = ci_by_parent.get(pref_parent_norm)
            if ci is None:
                ci = _is_dir_case_insensitive(pref_parent)
                ci_by_parent[pref_parent_norm] = ci
            norm_stem = pref_stem.casefold() if ci else pref_stem
            if pref_parent_norm not in by_parent_norm:
                by_parent_norm[pref_parent_norm] = (ci, {norm_stem})
            else:
                by_parent_norm[pref_parent_norm][1].add(norm_stem)
            parent_ident = _file_identity(pref_parent)
            if parent_ident is not None:
                if parent_ident not in by_parent_ident:
                    by_parent_ident[parent_ident] = (ci, {norm_stem})
                else:
                    by_parent_ident[parent_ident][1].add(norm_stem)
        result = (by_parent_norm, by_parent_ident)
        self._unpaired_prefix_index_cache = result
        return result


def _as_normalized_path_set(roots: Iterable[str] | None) -> _NormalizedPathSet:
    if isinstance(roots, _NormalizedPathSet):
        return roots
    if not roots:
        return _NormalizedPathSet()
    out: set[str] = set()
    for r in roots:
        norm_r = _normalize_resolved_path(r)
        if norm_r:
            out.add(norm_r)
    return _NormalizedPathSet(out)


def _is_normalized_path_within_set(norm_p: str, root_set: _NormalizedPathSet) -> bool:
    if not norm_p or not root_set:
        return False
    cur = norm_p
    while True:
        if cur in root_set:
            return True
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            break
        cur = parent
    existing_idents, missing_anchors = root_set._identity_index()
    if not existing_idents and not missing_anchors:
        return False
    cur = norm_p
    tail_rev: list[str] = []
    while True:
        st: os.stat_result | None = None
        try:
            st = os.lstat(cur)
        except (FileNotFoundError, NotADirectoryError):
            st = None
        except OSError:
            return False
        if st is not None:
            ident: tuple[int, int] | None = (
                (int(st.st_dev), int(st.st_ino)) if int(st.st_ino) != 0 else None
            )
            if ident is not None and ident in existing_idents:
                return True
            if stat.S_ISLNK(st.st_mode) and tail_rev:
                try:
                    st_t = os.stat(cur)
                    t_ident: tuple[int, int] | None = (
                        (int(st_t.st_dev), int(st_t.st_ino)) if int(st_t.st_ino) != 0 else None
                    )
                    if t_ident is not None and t_ident in existing_idents:
                        return True
                    ident = t_ident
                except OSError:
                    pass
            if tail_rev and ident is not None and ident in missing_anchors:
                ci, tails = missing_anchors[ident]
                tail_seq = tuple(c.casefold() for c in reversed(tail_rev)) if ci else tuple(reversed(tail_rev))
                for k in range(1, len(tail_seq) + 1):
                    if tail_seq[:k] in tails:
                        return True
            tail_rev.clear()
        else:
            base = os.path.basename(cur)
            if base:
                tail_rev.append(base)
        parent = os.path.dirname(cur)
        if not parent or parent == cur:
            return False
        cur = parent


def _is_path_within_any(path_str: str, roots: Iterable[str] | _NormalizedPathSet) -> bool:
    if not roots:
        return False
    norm_p = _normalize_resolved_path(path_str)
    if not norm_p:
        return False
    root_set = _as_normalized_path_set(roots)
    return _is_normalized_path_within_set(norm_p, root_set)


def _group_segment_signature(group: RecordingGroup) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in group.segments:
        item: dict[str, Any] = {
            "segment_id": s.segment_id,
            "sha256": s.sha256,
            "sequence": s.sequence,
        }
        src_manifest = _normalize_entry_path(s.manifest_path)
        if src_manifest:
            item["source_manifest_path"] = src_manifest
        all_manifests = sorted(
            {
                p
                for p in (
                    _normalize_entry_path(mp)
                    for mp in ([s.manifest_path] + list(s.alternate_manifest_paths))
                    if mp is not None
                )
                if p
            }
        )
        if len(all_manifests) > 1:
            item["source_manifest_paths"] = all_manifests
        out.append(item)
    return out


def _signature_tuples(entries: Any) -> set[tuple[str, str, int]] | None:
    if not isinstance(entries, list):
        return None
    out: set[tuple[str, str, int]] = set()
    for item in entries:
        if not isinstance(item, dict):
            return None
        seg_id = item.get("segment_id")
        sha = item.get("sha256")
        seq = item.get("sequence")
        if not isinstance(seg_id, str) or not isinstance(sha, str) or not isinstance(seq, int):
            return None
        out.add((seg_id, sha, seq))
    return out


def _duplicate_signatures_in_entries(entries: Any) -> set[tuple[str, str, int]]:
    """Return any `(segment_id, sha256, sequence)` signatures appearing more than once in `entries`."""
    if not isinstance(entries, list):
        return set()
    counts: dict[tuple[str, str, int], int] = {}
    for item in entries:
        if not isinstance(item, dict):
            continue
        seg_id = item.get("segment_id")
        sha = item.get("sha256")
        seq = item.get("sequence")
        if isinstance(seg_id, str) and isinstance(sha, str) and isinstance(seq, int):
            sig = (seg_id.strip().lower(), sha.strip().lower(), seq)
            counts[sig] = counts.get(sig, 0) + 1
    return {sig for sig, cnt in counts.items() if cnt > 1}


def _duplicate_signatures_in_group(group: RecordingGroup) -> set[tuple[str, str, int]]:
    """Return any `(segment_id, sha256, sequence)` signatures colliding across distinct segments in `group`."""
    counts: dict[tuple[str, str, int], int] = {}
    for s in group.segments:
        sig = (s.segment_id, s.sha256, s.sequence)
        counts[sig] = counts.get(sig, 0) + 1
    return {sig for sig, cnt in counts.items() if cnt > 1}


def _extract_utterance_segment_ids(cached: dict[str, Any] | None) -> set[str]:
    if not isinstance(cached, dict):
        return set()
    utts = cached.get("utterances")
    if not isinstance(utts, list):
        return set()
    out: set[str] = set()
    for u in utts:
        if isinstance(u, dict):
            seg_id = u.get("segment_id")
            if isinstance(seg_id, str) and seg_id.strip():
                out.add(seg_id.strip().lower())
    return out


def _text_sha256_short(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def _incomplete_path_set_from_stats(stats: dict[str, Any]) -> _NormalizedPathSet:
    raw_paths: list[str] = list(stats.get("incomplete_paths") or ())
    seen: set[str] = set(raw_paths)
    for incomplete_root in (
        list(stats.get("empty_roots") or ())
        + list(stats.get("cloud_only_roots") or ())
        + list(stats.get("unreadable_only_roots") or ())
        + list(stats.get("pending_sync_only_roots") or ())
    ):
        if not isinstance(incomplete_root, str) or not incomplete_root:
            continue
        for cand in (
            incomplete_root,
            _normalize_resolved_path(incomplete_root),
            _normalize_entry_path(incomplete_root),
        ):
            if cand and cand not in seen:
                seen.add(cand)
                raw_paths.append(cand)
    return _NormalizedPathSet(
        raw_paths,
        unpaired_prefixes=stats.get("unpaired_recording_prefixes") or (),
        entry_only_paths=stats.get("entry_only_incomplete_paths") or (),
    )


_TRANSCRIPT_MARKER_RE = re.compile(r"\.transcript-", re.IGNORECASE)


def _is_path_blocked_by_unpaired_prefix(
    norm_src: str,
    inc_set: _NormalizedPathSet,
) -> bool:
    """Return True if `norm_src` is a manifest or transcript sidecar (including versioned
    `<prefix>.transcript-*.txt`/`.json` sidecars) belonging to a recording prefix whose audio or
    sidecar arrived without its sibling manifest yet. Uses an O(1) cached parent+stem index."""
    if not norm_src:
        return False
    src_p = Path(norm_src)
    src_name = src_p.name
    if not src_name:
        return False
    lower_name = src_name.lower()
    cand_stem: str | None = None
    is_versioned_tx = False
    tx_match = (
        _TRANSCRIPT_MARKER_RE.search(src_name)
        if (lower_name.endswith(".txt") or lower_name.endswith(".json"))
        else None
    )
    if lower_name.endswith(".manifest.json"):
        cand_stem = src_name[: -len(".manifest.json")]
    elif tx_match is not None:
        cand_stem = src_name[: tx_match.start()]
        is_versioned_tx = True
    elif lower_name.endswith(".json"):
        cand_stem = src_name[:-5]
    elif lower_name.endswith(".txt"):
        cand_stem = src_name[:-4]
    if not cand_stem:
        return False

    prefixes: tuple[str, ...] = getattr(inc_set, "_unpaired_prefixes", ())
    if prefixes:
        by_parent_norm, by_parent_ident = inc_set._unpaired_prefix_index()
        src_parent = src_p.parent
        parent_entry = by_parent_norm.get(str(src_parent))
        if parent_entry is None:
            resolved_parent = _normalize_resolved_path(src_parent) or os.path.normpath(str(src_parent))
            parent_entry = by_parent_norm.get(resolved_parent)
        if parent_entry is None and by_parent_ident:
            parent_ident = _file_identity(src_parent)
            if parent_ident is not None:
                parent_entry = by_parent_ident.get(parent_ident)
        if parent_entry is not None:
            ci, stems = parent_entry
            lookup_stem = cand_stem.casefold() if ci else cand_stem
            if lookup_stem in stems:
                return True
        return False
    # Fallback for direct callers passing raw `stats["incomplete_paths"]` without `unpaired_prefixes`:
    # unpaired recording artifacts always register `<prefix>.json`, `<prefix>.manifest.json`, and `<prefix>.txt`.
    if inc_set and is_versioned_tx:
        stem_base = src_p.parent / cand_stem
        expected_siblings = (
            _normalize_entry_path(Path(f"{stem_base}.json")),
            _normalize_entry_path(Path(f"{stem_base}.manifest.json")),
            _normalize_entry_path(Path(f"{stem_base}.txt")),
        )
        if all(sib and _is_normalized_path_within_set(sib, inc_set) for sib in expected_siblings):
            return True
    return False


def _record_incomplete_path(
    stats: dict[str, Any],
    path: Path | str,
    *,
    include_resolved: bool = True,
) -> None:
    """Record a path (and un-stubbed target if `.icloud`) whose contents could not be fully read."""
    inc_list = stats.setdefault("incomplete_paths", [])
    inc_set: set[str] | None = stats.get("_incomplete_paths_set")
    p = Path(path) if isinstance(path, str) else path
    targets: list[Path] = [p]
    if p.name.startswith(".") and p.name.lower().endswith(".icloud"):
        logical = p.name[1 : -len(".icloud")]
        if logical:
            targets.append(p.parent / logical)
    for cand in targets:
        norms: list[str] = []
        if include_resolved:
            norm_resolved = _normalize_resolved_path(cand)
            if norm_resolved:
                norms.append(norm_resolved)
        norm_entry = _normalize_entry_path(cand)
        if norm_entry and norm_entry not in norms:
            norms.append(norm_entry)
        if not include_resolved and norm_entry:
            eo_list = stats.setdefault("entry_only_incomplete_paths", [])
            eo_set: set[str] | None = stats.get("_entry_only_incomplete_set")
            if eo_set is not None:
                if norm_entry not in eo_set:
                    eo_set.add(norm_entry)
                    eo_list.append(norm_entry)
            elif norm_entry not in eo_list:
                eo_list.append(norm_entry)
        for norm in norms:
            if inc_set is not None:
                if norm in inc_set:
                    continue
                inc_set.add(norm)
                inc_list.append(norm)
            elif norm not in inc_list:
                inc_list.append(norm)


def _record_unpaired_recording_prefix(stats: dict[str, Any], stem_base: Path) -> None:
    """Record the normalized recording prefix (`<parent>/<stem>`) for an unpaired audio file."""
    pref_list = stats.setdefault("unpaired_recording_prefixes", [])
    pref_set: set[str] | None = stats.get("_unpaired_prefixes_set")
    norms: list[str] = []
    norm_entry = _normalize_entry_path(stem_base)
    if norm_entry:
        norms.append(norm_entry)
    norm_resolved = _normalize_resolved_path(stem_base)
    if norm_resolved and norm_resolved not in norms:
        norms.append(norm_resolved)
    for norm in norms:
        if pref_set is not None:
            if norm in pref_set:
                continue
            pref_set.add(norm)
            pref_list.append(norm)
        elif norm not in pref_list:
            pref_list.append(norm)


def _audio_entry_match_key(path: Path, *, case_insensitive: bool | None = None) -> str:
    """Stable directory-entry key for matching discovered audio against paired manifests.

    Collapses parent-symlink and case-insensitive filename aliases of the SAME directory entry
    while keeping hard links in distinct folders (or under distinct names in the same folder)
    separate so every audio entry requires its own sibling manifest.
    """
    ci = _is_dir_case_insensitive(path.parent) if case_insensitive is None else case_insensitive
    norm_name = path.name.casefold() if ci else path.name
    try:
        pst = os.stat(path.parent)
        lst = os.lstat(path)
        if int(pst.st_ino) != 0 and int(lst.st_ino) != 0:
            return f"entry:{int(pst.st_dev)}:{int(pst.st_ino)}:{int(lst.st_dev)}:{int(lst.st_ino)}:{norm_name}"
    except OSError:
        pass
    parent_norm = _normalize_resolved_path(path.parent) or os.path.normpath(str(path.parent))
    return f"path:{parent_norm}{os.sep}{norm_name}"


def _dir_entry_dedup_key(path: Path, *, case_insensitive: bool | None = None) -> str:
    """Stable deduplication key for a specific directory entry (parent dir + entry inode + name),
    collapsing relative/absolute/symlinked-parent aliases and case-insensitive spelling aliases
    on the same volume while keeping symlinks in different lookup directories and distinct-named
    hard links in the same directory distinct."""
    ci = _is_dir_case_insensitive(path.parent) if case_insensitive is None else case_insensitive
    norm_name = path.name.casefold() if ci else path.name
    try:
        pst = os.stat(path.parent)
        lst = os.lstat(path)
        if int(pst.st_ino) != 0 and int(lst.st_ino) != 0:
            return f"inode:{int(pst.st_dev)}:{int(pst.st_ino)}:{int(lst.st_dev)}:{int(lst.st_ino)}:{norm_name}"
    except OSError:
        pass
    parent_norm = _normalize_resolved_path(path.parent) or os.path.normpath(str(path.parent))
    return f"path:{parent_norm}{os.sep}{norm_name}"


def _record_pending_stub(
    stats: dict[str, Any],
    path: Path,
    seen_stubs: set[str],
    *,
    case_insensitive: bool | None = None,
) -> None:
    _record_incomplete_path(stats, path)
    pending_paths: list[str] | None = stats.get("_pending_stub_paths")
    if pending_paths is not None:
        pending_paths.append(str(path))
    dedup_key = _dir_entry_dedup_key(path, case_insensitive=case_insensitive)
    if dedup_key in seen_stubs:
        return
    seen_stubs.add(dedup_key)
    stats["icloud_pending_download_stubs"] += 1
    if len(stats["icloud_pending_stub_samples"]) < 5:
        stats["icloud_pending_stub_samples"].append(str(path))


def _record_unreadable_file(
    stats: dict[str, Any],
    path: Path,
    exc: Exception,
    seen_unreadable: set[str] | None = None,
    *,
    is_unrelated_json: bool = False,
) -> None:
    if not is_unrelated_json:
        _record_incomplete_path(stats, path)
    key = str(path)
    if seen_unreadable is not None:
        if key in seen_unreadable:
            return
        seen_unreadable.add(key)
    elif any(item.get("path") == key for item in stats["unreadable_files"]):
        return
    entry: dict[str, Any] = {"path": key, "error": str(exc)}
    if isinstance(exc, OSError):
        entry["kind"] = _classify_os_error(exc)
    if is_unrelated_json:
        entry["unrelated_json"] = True
    stats["unreadable_files"].append(entry)


# ---------------------------------------------------------------------------
# Data Models & Parsing
# ---------------------------------------------------------------------------


@dataclass
class SegmentRecord:
    segment_id: str
    group_id: str
    sequence: int
    started_at_ms: int
    ended_at_ms: int
    timezone_id: str | None
    sha256: str
    byte_count: int
    audio_path: Path | None = None
    audio_pending_download: bool = False
    zip_packet_path: Path | None = None
    zip_audio_member: str | None = None
    manifest_path: Path | None = None
    existing_transcript: str | None = None
    transcript_source_path: Path | None = None
    transcript_pending_download: bool = False
    transcript_unreadable: bool = False
    location: dict[str, Any] | None = None
    biometrics: dict[str, Any] | None = None
    markers: list[dict[str, Any]] = field(default_factory=list)
    alternate_audio_paths: list[Path] = field(default_factory=list)
    alternate_zip_sources: list[tuple[Path, str]] = field(default_factory=list)
    alternate_manifest_paths: list[Path] = field(default_factory=list)
    audio_expected_bytes: dict[Path, int] = field(default_factory=dict)
    audio_expected_byte_candidates: dict[Path, set[int]] = field(default_factory=dict)
    zip_expected_bytes: dict[tuple[Path, str], int] = field(default_factory=dict)
    zip_expected_byte_candidates: dict[tuple[Path, str], set[int]] = field(default_factory=dict)
    has_explicit_sequence: bool = True
    has_conflicting_explicit_sequence: bool = False
    conflicting_explicit_sequences: set[int] = field(default_factory=set)
    group_first_sequence: int | None = None
    has_unavailable_audio_alternative: bool = False
    unreadable_audio_errors: list[dict[str, str]] = field(default_factory=list)
    attributed_error_paths: list[str] = field(default_factory=list)
    attributed_transcript_error_paths: list[str] = field(default_factory=list)
    audio_verified_targets: dict[Path, tuple[Path, tuple[int, int] | None]] = field(default_factory=dict)
    zip_verified_targets: dict[
        Path,
        tuple[
            Path,
            tuple[int, int] | None,
            tuple[int, int, int, int] | None,
            tuple[str, str, int, int | None, str],
        ],
    ] = field(default_factory=dict)
    observed_manifest_texts_by_path: dict[str, str | None] = field(default_factory=dict)
    allowed_audio_roots: list[tuple[str, tuple[int, int] | None]] = field(default_factory=list)
    protected_source_roots: list[str] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, (self.ended_at_ms - self.started_at_ms) / 1000.0)


@dataclass
class RecordingGroup:
    group_id: str
    segments: list[SegmentRecord]

    @property
    def started_at_ms(self) -> int:
        return min(s.started_at_ms for s in self.segments)

    @property
    def ended_at_ms(self) -> int:
        return max(s.ended_at_ms for s in self.segments)

    @property
    def timezone_id(self) -> str | None:
        for s in self.segments:
            if s.timezone_id:
                return s.timezone_id
        return None

    @property
    def duration_seconds(self) -> float:
        return sum(s.duration_seconds for s in self.segments)

    @property
    def marker_count(self) -> int:
        return sum(len(s.markers) for s in self.segments)

    @property
    def has_biometrics(self) -> bool:
        return any(s.biometrics is not None for s in self.segments)

    @property
    def has_location(self) -> bool:
        return any(s.location is not None for s in self.segments)

    @property
    def has_existing_transcript(self) -> bool:
        return any(bool((s.existing_transcript or "").strip()) for s in self.segments)

    @property
    def all_segments_have_existing_transcript(self) -> bool:
        return bool(self.segments) and all(bool((s.existing_transcript or "").strip()) for s in self.segments)

    @staticmethod
    def _has_local_audio_source(s: SegmentRecord) -> bool:
        return (
            s.audio_path is not None
            or bool(s.alternate_audio_paths)
            or (s.zip_packet_path is not None and bool(s.zip_audio_member))
            or any(zp is not None and bool(zm) for zp, zm in s.alternate_zip_sources)
        )

    def segments_needing_asr(
        self,
        *,
        include_existing: bool = True,
        fallback_existing_texts: dict[tuple[str, str, int], str] | None = None,
        force_asr_signatures: set[tuple[str, str, int]] | None = None,
    ) -> list[SegmentRecord]:
        if include_existing:
            return list(self.segments)
        forced = force_asr_signatures or set()
        out: list[SegmentRecord] = []
        for s in self.segments:
            sig = (s.segment_id, s.sha256, s.sequence)
            if sig in forced:
                out.append(s)
                continue
            if (s.existing_transcript or "").strip():
                continue
            if fallback_existing_texts and (fallback_existing_texts.get(sig) or "").strip():
                continue
            out.append(s)
        return out

    def pending_audio_ids_for(
        self,
        *,
        include_existing: bool = True,
        fallback_existing_texts: dict[tuple[str, str, int], str] | None = None,
        force_asr_signatures: set[tuple[str, str, int]] | None = None,
    ) -> list[str]:
        return [
            s.segment_id
            for s in self.segments_needing_asr(
                include_existing=include_existing,
                fallback_existing_texts=fallback_existing_texts,
                force_asr_signatures=force_asr_signatures,
            )
            if not self._has_local_audio_source(s) and s.audio_pending_download
        ]

    def missing_audio_ids_for(
        self,
        *,
        include_existing: bool = True,
        fallback_existing_texts: dict[tuple[str, str, int], str] | None = None,
        force_asr_signatures: set[tuple[str, str, int]] | None = None,
    ) -> list[str]:
        return [
            s.segment_id
            for s in self.segments_needing_asr(
                include_existing=include_existing,
                fallback_existing_texts=fallback_existing_texts,
                force_asr_signatures=force_asr_signatures,
            )
            if not self._has_local_audio_source(s) and not s.audio_pending_download
        ]

    @property
    def pending_audio_segment_ids(self) -> list[str]:
        return self.pending_audio_ids_for(include_existing=True)

    @property
    def missing_audio_segment_ids(self) -> list[str]:
        return self.missing_audio_ids_for(include_existing=True)

    @property
    def has_pending_audio(self) -> bool:
        return bool(self.pending_audio_segment_ids)

    @property
    def has_unavailable_audio(self) -> bool:
        return bool(self.pending_audio_segment_ids or self.missing_audio_segment_ids)

    def local_date_str(self) -> str:
        return format_timestamp(self.started_at_ms, self.timezone_id)[:10]


def _segment_version_key(seg: SegmentRecord) -> tuple[str, str]:
    """Canonical per-version identity matching discovery's `(segment_id, sha256)` key."""
    return (seg.segment_id, seg.sha256)


def _effective_known_sequence(
    seg: SegmentRecord,
    exact_slots: dict[tuple[str, str], int] | dict[str, int] | None = None,
) -> int | None:
    if seg.has_conflicting_explicit_sequence:
        return None
    if seg.has_explicit_sequence:
        return seg.sequence
    if exact_slots is not None:
        vkey = _segment_version_key(seg)
        if vkey in exact_slots:
            return exact_slots[vkey]  # type: ignore[index]
        if seg.segment_id in exact_slots:
            return exact_slots[seg.segment_id]  # type: ignore[index]
    return _filename_hint_sequence(seg)


def _can_join_asr_clips(
    prev_seg: SegmentRecord,
    seg: SegmentRecord,
    *,
    exact_slots: dict[tuple[str, str], int] | dict[str, int] | None = None,
    unresolved_gap_seg_ids: set[tuple[str, str]] | set[str] | None = None,
) -> bool:
    """Return True when two consecutive ASR clips belong in the same continuous VAD/ASR run."""
    if unresolved_gap_seg_ids and (
        _segment_version_key(prev_seg) in unresolved_gap_seg_ids
        or prev_seg.segment_id in unresolved_gap_seg_ids
        or _segment_version_key(seg) in unresolved_gap_seg_ids
        or seg.segment_id in unresolved_gap_seg_ids
    ):
        return False
    if seg.has_explicit_sequence and prev_seg.has_explicit_sequence:
        return seg.sequence == prev_seg.sequence + 1
    prev_known = _effective_known_sequence(prev_seg, exact_slots)
    cur_known = _effective_known_sequence(seg, exact_slots)
    if prev_known is not None and cur_known is not None and cur_known != prev_known + 1:
        return False
    return (
        prev_seg.ended_at_ms > prev_seg.started_at_ms
        and abs(seg.started_at_ms - prev_seg.ended_at_ms) <= 1500
    )


def parse_timestamp_ms(value: Any) -> int | None:
    """Parse epoch milliseconds, epoch seconds, Apple CFAbsoluteTime, or ISO-8601 strings."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        if num > 1e11:
            return int(round(num))
        if num > 1e9:
            return int(round(num * 1000))
        return int(round((num + 978307200.0) * 1000))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(round(dt.timestamp() * 1000))
        except ValueError:
            return None
    return None


def format_timestamp(ms: int, tz_id: str | None = None) -> str:
    dt_utc = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    if tz_id:
        try:
            return dt_utc.astimezone(ZoneInfo(tz_id)).strftime("%Y-%m-%d %H:%M:%S %Z")
        except Exception:
            pass
    return dt_utc.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _extract_manifest_transcript_text(data: dict[str, Any]) -> str | None:
    """Extract non-empty phone transcript text from a manifest dict (accepts both string and `{"text": "..."}`)."""
    raw = data.get("transcript")
    if isinstance(raw, dict):
        raw = raw.get("text")
    if isinstance(raw, str):
        trimmed = raw.strip()
        if trimmed:
            return trimmed
    return None


def _parse_nonneg_int_sequence(value: Any) -> int | None:
    """Parse an authoritative non-negative integer sequence value.

    Rejects booleans, negative numbers, non-finite floats, fractional numbers (such as `1.8`),
    and non-integer strings so invalid sequence fields can never fabricate or bridge sequence
    anchors.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer() and value >= 0:
            return int(value)
        return None
    if isinstance(value, str):
        s = value.strip()
        if s and s.isascii() and s.isdigit():
            try:
                return int(s)
            except ValueError:
                return None
    return None


def _restricted_segment_id(data: Any) -> str | None:
    """Only legacy records without a tier or explicitly shareable records may reach an Agent."""
    if not isinstance(data, dict):
        return None
    sid = str(data.get("id") or "").strip().lower()
    if not sid:
        return None
    for key in ("privacyTier", "privacy_tier"):
        if key in data and (not isinstance(data[key], str) or data[key].lower() != "shareable"):
            return sid
    if any(key in data and data[key] is not False for key in ("localOnly", "local_only")):
        return sid
    return None


def _parse_manifest_dict(
    data: dict[str, Any],
    *,
    manifest_path: Path | None = None,
    audio_path: Path | None = None,
    alternate_audio_paths: list[Path] | None = None,
    audio_pending_download: bool = False,
    has_unavailable_audio_alternative: bool = False,
    unreadable_audio_errors: list[dict[str, str]] | None = None,
    zip_packet_path: Path | None = None,
    zip_audio_member: str | None = None,
    external_transcript: str | None = None,
    external_transcript_path: Path | None = None,
    transcript_pending_download: bool = False,
    transcript_unreadable: bool = False,
    attributed_error_paths: Iterable[str] | None = None,
    audio_verified_targets: dict[Path, tuple[Path, tuple[int, int] | None]] | None = None,
    allowed_audio_roots: list[tuple[str, tuple[int, int] | None]] | None = None,
) -> SegmentRecord | None:
    seg_id = str(data.get("id") or "").strip().lower()
    if not seg_id or _restricted_segment_id(data) is not None:
        return None

    started_ms = parse_timestamp_ms(data.get("startedAt"))
    ended_ms = parse_timestamp_ms(data.get("endedAt"))
    if started_ms is None:
        return None
    if ended_ms is None or ended_ms < started_ms:
        ended_ms = started_ms

    rec_group = data.get("recordingGroup")
    group_first_sequence: int | None = None
    if isinstance(rec_group, dict):
        raw_first_seq = rec_group.get("firstSequence")
        parsed_first_seq = _parse_nonneg_int_sequence(raw_first_seq)
        if parsed_first_seq is not None:
            group_first_sequence = parsed_first_seq
    if isinstance(rec_group, dict) and rec_group.get("id"):
        group_id = str(rec_group["id"]).strip().lower()
    elif data.get("recordingGroupID"):
        group_id = str(data["recordingGroupID"]).strip().lower()
    elif data.get("sessionID"):
        group_id = str(data["sessionID"]).strip().lower()
    else:
        group_id = seg_id

    parsed_sequence = _parse_nonneg_int_sequence(data.get("sequence"))
    if parsed_sequence is not None:
        sequence = parsed_sequence
        has_explicit_sequence = True
    else:
        sequence = 0
        has_explicit_sequence = False

    sha = str(data.get("sha256") or "").strip().lower()
    raw_byte_count = data.get("byteCount", 0)
    try:
        if isinstance(raw_byte_count, bool) or (
            isinstance(raw_byte_count, float) and not math.isfinite(raw_byte_count)
        ):
            byte_count = 0
        else:
            byte_count = int(raw_byte_count)
    except (TypeError, ValueError, OverflowError):
        byte_count = 0

    transcript = _extract_manifest_transcript_text(data)
    transcript_source_path: Path | None = None
    if transcript:
        transcript_source_path = manifest_path
    else:
        transcript = external_transcript
        if isinstance(transcript, str) and transcript.strip():
            transcript_source_path = external_transcript_path or manifest_path

    markers = data.get("markers")
    if not isinstance(markers, list):
        markers = []

    biometrics = data.get("biometrics") if isinstance(data.get("biometrics"), dict) else None
    location = data.get("location") if isinstance(data.get("location"), dict) else None

    extra_audio = [p for p in (alternate_audio_paths or ()) if p != audio_path]
    expected_audio_bytes: dict[Path, int] = {}
    if audio_path is not None:
        expected_audio_bytes[audio_path] = byte_count
    for alt_p in extra_audio:
        expected_audio_bytes[alt_p] = byte_count

    return SegmentRecord(
        segment_id=seg_id,
        group_id=group_id,
        sequence=sequence,
        started_at_ms=started_ms,
        ended_at_ms=ended_ms,
        timezone_id=data.get("timeZoneIdentifier") if isinstance(data.get("timeZoneIdentifier"), str) else None,
        sha256=sha,
        byte_count=byte_count,
        audio_path=audio_path,
        audio_pending_download=audio_pending_download,
        zip_packet_path=zip_packet_path,
        zip_audio_member=zip_audio_member,
        manifest_path=manifest_path,
        existing_transcript=transcript.strip() if isinstance(transcript, str) and transcript.strip() else None,
        transcript_source_path=transcript_source_path,
        transcript_pending_download=(
            False
            if (isinstance(transcript, str) and transcript.strip())
            else transcript_pending_download
        ),
        transcript_unreadable=(
            False
            if (isinstance(transcript, str) and transcript.strip())
            else transcript_unreadable
        ),
        location=location,
        biometrics=biometrics,
        markers=[m for m in markers if isinstance(m, dict)],
        alternate_audio_paths=extra_audio,
        audio_expected_bytes=expected_audio_bytes,
        zip_expected_bytes=(
            {(zip_packet_path, zip_audio_member): byte_count}
            if zip_packet_path is not None and zip_audio_member
            else {}
        ),
        has_explicit_sequence=has_explicit_sequence,
        group_first_sequence=group_first_sequence,
        has_unavailable_audio_alternative=has_unavailable_audio_alternative,
        unreadable_audio_errors=list(unreadable_audio_errors or ()),
        attributed_error_paths=list(dict.fromkeys(p for p in (attributed_error_paths or ()) if isinstance(p, str) and p)),
        audio_verified_targets=dict(audio_verified_targets or {}),
        allowed_audio_roots=list(allowed_audio_roots or ()),
    )


_NATIVE_AUDIO_STEM_RE = re.compile(r"^(?:\d{2}-\d{2}-\d{2}|\d{6})_\d+_[0-9a-f]{6,}$", re.IGNORECASE)
_UUID_STEM_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)
_DRIVE_STEM_RE = re.compile(
    r"^(?:\d{8}-\d{4,}|\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}[+-]\d{4}_.+)$",
    re.IGNORECASE,
)
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_AUDIO_SUFFIXES = (".m4a", ".caf", ".wav", ".aac", ".mp3")


def _extract_recording_transcript_sidecar_prefix(path: Path) -> str | None:
    """Return the recording prefix if `path` is a recording-specific transcript sidecar
    (`<prefix>.transcript-<version>.txt`/`.json` or `<recording_stem>.txt`), else `None`."""
    name = path.name
    lower = name.lower()
    if name.startswith(".") or lower.endswith(".rfa-transcript.json"):
        return None
    if lower.endswith(".txt") or lower.endswith(".json"):
        m = _TRANSCRIPT_MARKER_RE.search(name)
        if m is not None and m.start() > 0:
            return name[: m.start()]
    if lower.endswith(".txt"):
        stem = name[:-4]
        if (
            _NATIVE_AUDIO_STEM_RE.match(stem)
            or _UUID_STEM_RE.match(stem)
            or _DRIVE_STEM_RE.match(stem)
        ):
            return stem
    return None


def _extract_recording_manifest_prefix(path: Path) -> str | None:
    """Return the recording prefix if `path` could be a recording manifest (`.manifest.json` or `.json`,
    excluding `.rfa-transcript.json` and `.transcript-*` sidecars), else `None`."""
    name = path.name
    lower = name.lower()
    if name.startswith(".") or lower.endswith(".rfa-transcript.json"):
        return None
    if _TRANSCRIPT_MARKER_RE.search(name) is not None:
        return None
    if lower.endswith(".manifest.json"):
        prefix = name[: -len(".manifest.json")]
        return prefix or None
    if lower.endswith(".json"):
        prefix = name[: -len(".json")]
        return prefix or None
    return None


def _looks_like_recording_audio(path: Path) -> bool:
    """Identify recording audio files that belong to Record for Agent sync layouts."""
    suffix = path.suffix.lower()
    if suffix not in _AUDIO_SUFFIXES:
        return False
    stem = path.stem
    if _NATIVE_AUDIO_STEM_RE.match(stem) or _UUID_STEM_RE.match(stem) or _DRIVE_STEM_RE.match(stem):
        return True
    if _DATE_DIR_RE.match(path.parent.name) and suffix in (".m4a", ".caf"):
        return True
    return False


_KNOWN_NON_RECORDING_FILE_SUFFIXES = frozenset(
    {
        ".txt",
        ".pdf",
        ".md",
        ".markdown",
        ".rtf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".csv",
        ".tsv",
        ".xml",
        ".html",
        ".htm",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".heic",
        ".heif",
        ".bmp",
        ".tif",
        ".tiff",
        ".svg",
        ".ico",
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".zip",
        ".gz",
        ".tar",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".dmg",
        ".pkg",
        ".log",
        ".ini",
        ".cfg",
        ".conf",
        ".toml",
        ".yaml",
        ".yml",
        ".plist",
        ".bak",
        ".tmp",
        ".temp",
        ".part",
        ".partial",
        ".download",
        ".crdownload",
        ".ds_store",
    }
)


def _is_known_non_recording_stub_name(logical_name: str) -> bool:
    """Return True when `logical_name` (from `.Name.icloud`) clearly names an unrelated non-recording file."""
    lower = logical_name.lower()
    if not lower or lower.endswith(".rfa-transcript.json"):
        return True
    if _is_potential_recording_artifact_name(logical_name):
        return False
    suffix = Path(logical_name).suffix.lower()
    return suffix in _KNOWN_NON_RECORDING_FILE_SUFFIXES


def _classify_icloud_stub(
    path: Path,
    resolved_roots: list[tuple[str, tuple[int, int] | None]] | None = None,
) -> tuple[str, OSError | None]:
    """Inspect an `.icloud` placeholder plist (bounded to 64 KiB) to distinguish evicted directories
    from regular files when available. Returns `('directory' | 'regular_file' | 'unknown', None)`
    or `('error', exc)` on read failure.

    When `resolved_roots` is provided, opens the placeholder through the root-pinned descriptor
    opener (and verifies `SF_DATALESS` on `os.fstat(fd)` before reading) so a concurrent sync
    transition can neither read outside the selected roots nor materialize a dataless placeholder.
    """
    raw = b""
    nonblock_flag = getattr(os, "O_NONBLOCK", 0)
    try:
        if resolved_roots and _supports_dir_fd_open():
            fd = _open_contained_readonly_fd(
                path,
                resolved_roots,
                os.O_RDONLY | nonblock_flag,
                allow_external_leaf_symlink=False,
            )
            try:
                fh = os.fdopen(fd, "rb")
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            with fh:
                raw = fh.read(65_536)
        else:
            if resolved_roots and not _is_symlink_target_within_roots(path, resolved_roots):
                raise _SidecarEscapeError(f"iCloud placeholder symlink escapes selected sync root: {path}")
            pre_lst = os.lstat(path)
            if stat.S_ISLNK(pre_lst.st_mode):
                if resolved_roots:
                    resolved_target = path.resolve(strict=True)
                    if _match_resolved_dir_to_pinned_root(resolved_target.parent, resolved_roots) is None:
                        raise _SidecarEscapeError(f"iCloud placeholder target escapes selected sync root: {path}")
                    pre_st = os.lstat(resolved_target)
                    open_target = resolved_target
                else:
                    pre_st = os.stat(path)
                    open_target = path
            else:
                pre_st = pre_lst
                open_target = path
            if not stat.S_ISREG(pre_st.st_mode):
                return "error", OSError(errno.EINVAL, "iCloud placeholder is not a regular file", str(path))
            if _stat_is_dataless(pre_lst) or _stat_is_dataless(pre_st):
                return "unknown", None
            open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | nonblock_flag
            if hasattr(os, "O_NOFOLLOW") and not stat.S_ISLNK(pre_lst.st_mode):
                open_flags |= os.O_NOFOLLOW
            fd = os.open(str(open_target), open_flags)
            fh_fallback = None
            try:
                fd_st = os.fstat(fd)
                if not stat.S_ISREG(fd_st.st_mode):
                    return "error", OSError(errno.EINVAL, "iCloud placeholder is not a regular file", str(path))
                if _stat_is_dataless(fd_st):
                    return "unknown", None
                if (int(fd_st.st_dev), int(fd_st.st_ino)) != (int(pre_st.st_dev), int(pre_st.st_ino)):
                    return "error", OSError(errno.EAGAIN, "iCloud placeholder changed during open", str(path))
                fh_fallback = os.fdopen(fd, "rb")
                fd = -1  # Ownership transferred to fh_fallback.
                raw = fh_fallback.read(65_536)
            finally:
                if fh_fallback is not None:
                    try:
                        fh_fallback.close()
                    except OSError:
                        pass
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
    except _SidecarDatalessError:
        return "unknown", None
    except _SidecarEscapeError as exc:
        return "error", OSError(errno.EACCES, str(exc), str(path))
    except OSError as exc:
        return "error", exc
    if not raw:
        return "unknown", None
    try:
        parsed = plistlib.loads(raw)
    except Exception:
        return "unknown", None
    if not isinstance(parsed, dict):
        return "unknown", None
    rtype = parsed.get("NSURLFileResourceTypeKey") or parsed.get("NSFileType")
    if rtype in ("NSURLFileResourceTypeDirectory", "NSFileTypeDirectory") or parsed.get("isDirectory") is True:
        return "directory", None
    if rtype in ("NSURLFileResourceTypeRegular", "NSFileTypeRegular"):
        return "regular_file", None
    return "unknown", None


def _is_potential_recording_artifact_name(name: str, *, is_icloud_stub: bool = False) -> bool:
    """Return True if `name` matches a known recording file type (audio, manifest, recording transcript, or zip packet).

    Directory placeholders (both extensionless like `.2026-12-02.icloud` and dotted like
    `.Meetings.v2.icloud`) are classified separately via `_classify_icloud_stub` so plist metadata
    explicitly identifying a regular non-recording file (e.g. `.README.icloud`) is honored.
    """
    logical = name
    if is_icloud_stub and logical.startswith(".") and logical.lower().endswith(".icloud"):
        logical = logical[1 : -len(".icloud")]
    lower = logical.lower()
    if not lower or lower.endswith(".rfa-transcript.json"):
        return False
    if (
        lower.endswith(_AUDIO_SUFFIXES)
        or lower.endswith(".ctxaudio.zip")
        or lower.endswith(".json")
    ):
        return True
    if lower.endswith(".txt"):
        return _extract_recording_transcript_sidecar_prefix(Path(logical)) is not None
    return False


def _file_identity(path: Path) -> tuple[int, int] | None:
    """Return filesystem `(st_dev, st_ino)` identity for case-insensitive / hardlink-safe matching.

    Returns `None` when the filesystem reports `st_ino == 0` (inode / file-ID unavailable) so
    distinct paths on the same device are never collapsed to `(st_dev, 0)`.
    """
    try:
        st = path.stat()
        ino = int(st.st_ino)
        if ino == 0:
            return None
        return (int(st.st_dev), ino)
    except OSError:
        return None


def _entry_identity(path: Path) -> tuple[int, int] | None:
    """Return directory-entry `(st_dev, st_ino)` via `os.lstat` (never dereferencing a symlink)."""
    try:
        st = os.lstat(path)
        ino = int(st.st_ino)
        if ino == 0:
            return None
        return (int(st.st_dev), ino)
    except OSError:
        return None


def _paths_match_entry_identity(orig_paths: Iterable[str], cur_paths: set[str]) -> bool:
    """Match normalized paths by exact string fast path, falling back to directory-entry `(st_dev, st_ino)`
    (or case-aware parent identity for evicted/non-existent paths) without conflating distinct files
    on case-sensitive volumes or dereferencing symlinks."""
    orig_list = list(orig_paths)
    if not orig_list or not cur_paths:
        return False
    if any(p in cur_paths for p in orig_list):
        return True
    cur_idents: set[tuple[int, int]] = set()
    cur_missing_keys: set[tuple[tuple[int, int], str]] = set()
    ci_cache: dict[tuple[int, int], bool] = {}

    def _missing_key(path_str: str) -> tuple[tuple[int, int], str] | None:
        p = Path(path_str)
        name = p.name
        if not name:
            return None
        pid = _entry_identity(p.parent)
        if pid is None:
            return None
        ci = ci_cache.get(pid)
        if ci is None:
            ci = _is_dir_case_insensitive(p.parent)
            ci_cache[pid] = ci
        return (pid, name.casefold() if ci else name)

    for cp in cur_paths:
        ident = _entry_identity(Path(cp))
        if ident is not None:
            cur_idents.add(ident)
        else:
            mk = _missing_key(cp)
            if mk is not None:
                cur_missing_keys.add(mk)
    for op in orig_list:
        ident = _entry_identity(Path(op))
        if ident is not None:
            if ident in cur_idents:
                return True
        elif cur_missing_keys:
            mk = _missing_key(op)
            if mk is not None and mk in cur_missing_keys:
                return True
    return False


def _same_directory_entry_paths(orig_paths: Iterable[str], cur_paths: Iterable[str]) -> bool:
    """Return True iff an original path and a current path refer to the same directory entry
    (same parent directory identity + case-aware filename), never matching hardlinks or symlinks
    in different sync directories that happen to share a target manifest file."""
    orig_list = [p for p in orig_paths if p]
    cur_list = [p for p in cur_paths if p]
    if not orig_list or not cur_list:
        return False
    cur_set = set(cur_list)
    if any(p in cur_set for p in orig_list):
        return True
    ci_cache: dict[tuple[int, int] | str, bool] = {}

    def _dir_entry_key(path_str: str) -> tuple[tuple[int, int] | str, str] | None:
        norm = _normalize_entry_path(path_str)
        if not norm:
            return None
        p = Path(norm)
        name = p.name
        if not name:
            return None
        parent = p.parent
        parent_id = _file_identity(parent)
        parent_key: tuple[int, int] | str = (
            parent_id
            if parent_id is not None
            else (_normalize_resolved_path(parent) or os.path.normpath(str(parent)))
        )
        ci = ci_cache.get(parent_key)
        if ci is None:
            ci = _is_dir_case_insensitive(parent)
            ci_cache[parent_key] = ci
        return (parent_key, name.casefold() if ci else name)

    cur_keys = {k for k in (_dir_entry_key(cp) for cp in cur_list) if k is not None}
    if not cur_keys:
        return False
    for op in orig_list:
        ok = _dir_entry_key(op)
        if ok is not None and ok in cur_keys:
            return True
    return False


def _local_audio_target(seg: SegmentRecord) -> Path | None:
    """Return the first materialized local audio or zip-packet path for `seg`, or `None` if absent/dataless."""
    loose_candidates: list[Path] = []
    if seg.audio_path is not None:
        loose_candidates.append(seg.audio_path)
    loose_candidates.extend(seg.alternate_audio_paths)
    for cand in loose_candidates:
        if not is_dataless_file(cand):
            return cand
    zip_candidates: list[tuple[Path, str]] = []
    if seg.zip_packet_path is not None and bool(seg.zip_audio_member):
        zip_candidates.append((seg.zip_packet_path, seg.zip_audio_member))
    zip_candidates.extend(seg.alternate_zip_sources)
    for zpath, _ in zip_candidates:
        if not is_dataless_file(zpath):
            return zpath
    return None


def _icloud_stub_for(path: Path) -> Path:
    return path.parent / f".{path.name}.icloud"


def _check_file_readable(path: Path) -> OSError | None:
    """Verify a local non-dataless file can be opened read-only without triggering cloud downloads."""
    try:
        with path.open("rb"):
            return None
    except OSError as exc:
        return exc


def _audio_file_stamp(path: Path) -> dict[str, int] | None:
    """Return `(dev, ino, size, mtime_ns, ctime_ns)` stamp for detecting when a previously
    unreadable/partial audio file is replaced or repaired even with the same size and mtime."""
    try:
        st = path.stat()
        return {
            "dev": int(st.st_dev),
            "ino": int(st.st_ino),
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "ctime_ns": int(st.st_ctime_ns),
        }
    except OSError:
        return None


def _all_local_audio_stamps(seg: SegmentRecord) -> list[dict[str, Any]]:
    """Return sorted `(path, dev, ino, size, mtime_ns, ctime_ns)` stamps for every materialized loose or ZIP audio source of `seg`."""
    candidates: list[Path] = []
    if seg.audio_path is not None:
        candidates.append(seg.audio_path)
    candidates.extend(seg.alternate_audio_paths)
    if seg.zip_packet_path is not None and bool(seg.zip_audio_member):
        candidates.append(seg.zip_packet_path)
    for zp, zm in seg.alternate_zip_sources:
        if zp is not None and bool(zm):
            candidates.append(zp)
    seen: set[str] = set()
    stamps: list[dict[str, Any]] = []
    for cand in candidates:
        if not _safe_is_file(cand)[0] or is_dataless_file(cand):
            continue
        norm = _normalize_resolved_path(cand) or str(cand)
        if norm in seen:
            continue
        seen.add(norm)
        st = _audio_file_stamp(cand)
        if st is not None:
            stamps.append(
                {
                    "path": norm,
                    "dev": st["dev"],
                    "ino": st["ino"],
                    "size": st["size"],
                    "mtime_ns": st["mtime_ns"],
                    "ctime_ns": st["ctime_ns"],
                }
            )
    stamps.sort(key=lambda item: item["path"])
    return stamps


def _file_fingerprint_stamp(st: os.stat_result) -> tuple[int, int, int, int, int]:
    """Stable file identity + modification stamp for invalidating memoized content digests."""
    return (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns), int(st.st_ctime_ns))


_MAX_ZIP_MANIFEST_BYTES = 4 * 1024 * 1024


def _read_bounded_zip_manifest_json(
    zf: zipfile.ZipFile,
    manifest_name: str,
    *,
    max_bytes: int | None = None,
) -> dict[str, Any]:
    """Read and parse a ZIP packet's `manifest.json` via bounded streaming (`zf.open`) so an
    oversized/malicious packet member can never exhaust memory."""
    effective_max = _MAX_ZIP_MANIFEST_BYTES if max_bytes is None else max_bytes
    with zf.open(manifest_name, "r") as mf:
        raw = mf.read(effective_max + 1)
    if len(raw) > effective_max:
        raise ValueError(f"ZIP manifest.json exceeds {effective_max}-byte size limit")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ZIP manifest.json must be a JSON object")
    return data


def _resolve_verified_zip_read_target(
    seg: SegmentRecord,
    zip_path: Path,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Bind a `.ctxaudio.zip` packet read/hash/decode to the verified archive inspected during discovery."""
    allowed_roots = seg.allowed_audio_roots
    if allowed_roots and not _is_symlink_target_within_roots(zip_path, allowed_roots):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "symlink_outside_sync_root",
            "error": f"ZIP packet symlink target escapes selected sync root: {zip_path}",
        }
    binding = seg.zip_verified_targets.get(zip_path)
    if binding is None:
        return zip_path, None
    verified_target, verified_ident, verified_stamp, _packet_meta = binding
    try:
        cand_lst = os.lstat(zip_path)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": _classify_os_error(exc),
            "error": str(exc),
        }
    try:
        cand_live_resolved = zip_path.resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": str(exc),
        }
    try:
        cand_live_st = os.stat(zip_path)
    except OSError:
        if stat.S_ISLNK(cand_lst.st_mode):
            return None, {
                "segment_id": seg.segment_id,
                "path": str(zip_path),
                "reason": "zip_identity_changed_after_discovery",
                "error": f"ZIP packet symlink target became unavailable after discovery: {zip_path}",
            }
        return None, None
    if not stat.S_ISREG(cand_live_st.st_mode):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"ZIP packet target is no longer a regular file: {zip_path}",
        }
    cand_live_ident: tuple[int, int] | None = (
        (int(cand_live_st.st_dev), int(cand_live_st.st_ino)) if int(cand_live_st.st_ino) != 0 else None
    )
    if cand_live_resolved != verified_target or (
        verified_ident is not None and cand_live_ident != verified_ident
    ):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"ZIP packet target changed after discovery: {zip_path}",
        }
    if allowed_roots:
        target_in_roots = False
        target_str = str(verified_target)
        target_ident = _file_identity(verified_target)
        for root_str, root_ident in allowed_roots:
            target_is_root = target_str == root_str or (root_ident is not None and target_ident == root_ident)
            if not target_is_root and _is_dir_at_or_within_root(verified_target.parent, root_str, root_ident):
                target_in_roots = True
                break
        if not target_in_roots:
            return None, {
                "segment_id": seg.segment_id,
                "path": str(zip_path),
                "reason": "symlink_outside_sync_root",
                "error": f"Verified ZIP target lies outside selected sync root: {verified_target}",
            }
    try:
        target_lst = os.lstat(verified_target)
    except OSError as exc:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(verified_target),
            "reason": _classify_os_error(exc),
            "error": str(exc),
        }
    if stat.S_ISLNK(target_lst.st_mode) or not stat.S_ISREG(target_lst.st_mode):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"Verified ZIP target is no longer a regular file: {verified_target}",
        }
    if verified_ident is not None and (target_lst.st_dev, target_lst.st_ino) != verified_ident:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"ZIP packet inode changed after discovery: {zip_path}",
        }
    if verified_stamp is not None and _file_fingerprint_stamp(target_lst) != verified_stamp:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"ZIP packet content changed after discovery: {zip_path}",
        }
    return verified_target, None


def _validate_open_zip_manifest_for_segment(
    zf: zipfile.ZipFile,
    seg: SegmentRecord,
    zip_path: Path,
) -> dict[str, Any] | None:
    """Revalidate open ZIP descriptor identity and embedded `manifest.json` from the exact
    open `ZipFile` handle used to stream audio, preventing atomic replacement races."""
    binding = seg.zip_verified_targets.get(zip_path)
    packet_meta: tuple[str, str, int, int | None, str] | None = None
    if binding is not None:
        _, verified_ident, verified_stamp, packet_meta = binding
        fp = getattr(zf, "fp", None)
        if fp is not None and hasattr(fp, "fileno"):
            try:
                fst = os.fstat(fp.fileno())
            except OSError as exc:
                return {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": _classify_os_error(exc),
                    "error": str(exc),
                }
            if verified_ident is not None and (fst.st_dev, fst.st_ino) != verified_ident:
                return {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": "zip_identity_changed_after_discovery",
                    "error": f"Opened ZIP descriptor inode changed after discovery: {zip_path}",
                }
            if verified_stamp is not None and _file_fingerprint_stamp(fst) != verified_stamp:
                return {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": "zip_identity_changed_after_discovery",
                    "error": f"Opened ZIP descriptor fingerprint changed after discovery: {zip_path}",
                }
    manifest_name = next((n for n in zf.namelist() if n.endswith("manifest.json")), None)
    if not manifest_name:
        if binding is None:
            return None
        return {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"Opened ZIP packet missing manifest.json: {zip_path}",
        }
    try:
        data = _read_bounded_zip_manifest_json(zf, manifest_name)
    except Exception as exc:
        return {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"Opened ZIP manifest.json unreadable: {exc}",
        }
    parsed_seg = _parse_manifest_dict(data, manifest_path=zip_path, zip_packet_path=zip_path)
    if parsed_seg is None:
        return {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"Opened ZIP manifest.json invalid: {zip_path}",
        }
    if packet_meta is not None:
        exp_sid, exp_gid, exp_started_ms, exp_seq, exp_sha = packet_meta
        parsed_seq = parsed_seg.sequence if parsed_seg.has_explicit_sequence else None
        if (
            parsed_seg.segment_id != exp_sid
            or parsed_seg.group_id != exp_gid
            or parsed_seg.started_at_ms != exp_started_ms
            or parsed_seq != exp_seq
            or parsed_seg.sha256 != exp_sha
        ):
            return {
                "segment_id": seg.segment_id,
                "path": str(zip_path),
                "reason": "zip_identity_changed_after_discovery",
                "error": f"Opened ZIP manifest metadata changed after discovery for segment {exp_sid}: {zip_path}",
            }
    elif (
        parsed_seg.segment_id != seg.segment_id
        or parsed_seg.group_id != seg.group_id
        or (seg.sha256 and parsed_seg.sha256 and parsed_seg.sha256 != seg.sha256)
    ):
        return {
            "segment_id": seg.segment_id,
            "path": str(zip_path),
            "reason": "zip_identity_changed_after_discovery",
            "error": f"Opened ZIP manifest identity no longer matches segment {seg.segment_id}: {zip_path}",
        }
    return None


def _resolve_verified_loose_audio_read_target(
    seg: SegmentRecord,
    cand_path: Path,
) -> tuple[Path | None, dict[str, Any] | None]:
    """Bind a loose audio read/hash/decode to the verified target approved during discovery.

    Keeps the original entry path for sidecar/pairing logic while ensuring that if a symlink or
    file entry is retargeted or replaced between discovery and transcription, reads never escape
    the selected `--dir` roots or silently decode a different file identity.
    """
    allowed_roots = seg.allowed_audio_roots
    if allowed_roots and not _is_symlink_target_within_roots(cand_path, allowed_roots):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": "symlink_outside_sync_root",
            "error": f"Audio symlink target escapes selected sync root: {cand_path}",
        }
    binding = seg.audio_verified_targets.get(cand_path)
    if binding is None:
        return cand_path, None
    verified_target, verified_ident = binding
    try:
        cand_lst = os.lstat(cand_path)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": _classify_os_error(exc),
            "error": str(exc),
        }
    try:
        cand_live_resolved = cand_path.resolve(strict=False)
    except (OSError, ValueError, RuntimeError) as exc:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": "audio_identity_changed_after_discovery",
            "error": str(exc),
        }
    try:
        cand_live_st = os.stat(cand_path)
    except OSError:
        if stat.S_ISLNK(cand_lst.st_mode):
            return None, {
                "segment_id": seg.segment_id,
                "path": str(cand_path),
                "reason": "audio_identity_changed_after_discovery",
                "error": f"Audio symlink target became unavailable after discovery: {cand_path}",
            }
        return None, None
    if not stat.S_ISREG(cand_live_st.st_mode):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": "audio_identity_changed_after_discovery",
            "error": f"Audio target is no longer a regular file: {cand_path}",
        }
    cand_live_ident: tuple[int, int] | None = (
        (int(cand_live_st.st_dev), int(cand_live_st.st_ino)) if int(cand_live_st.st_ino) != 0 else None
    )
    if cand_live_resolved != verified_target or (
        verified_ident is not None and cand_live_ident != verified_ident
    ):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": "audio_identity_changed_after_discovery",
            "error": f"Audio target changed after discovery: {cand_path}",
        }
    if allowed_roots:
        target_in_roots = False
        target_str = str(verified_target)
        target_ident = _file_identity(verified_target)
        for root_str, root_ident in allowed_roots:
            target_is_root = target_str == root_str or (root_ident is not None and target_ident == root_ident)
            if not target_is_root and _is_dir_at_or_within_root(verified_target.parent, root_str, root_ident):
                target_in_roots = True
                break
        if not target_in_roots:
            return None, {
                "segment_id": seg.segment_id,
                "path": str(cand_path),
                "reason": "symlink_outside_sync_root",
                "error": f"Verified audio target lies outside selected sync root: {verified_target}",
            }
    try:
        target_lst = os.lstat(verified_target)
    except OSError as exc:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(verified_target),
            "reason": _classify_os_error(exc),
            "error": str(exc),
        }
    if stat.S_ISLNK(target_lst.st_mode) or not stat.S_ISREG(target_lst.st_mode):
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": "audio_identity_changed_after_discovery",
            "error": f"Verified audio target is no longer a regular file: {verified_target}",
        }
    if verified_ident is not None and (int(target_lst.st_dev), int(target_lst.st_ino)) != verified_ident:
        return None, {
            "segment_id": seg.segment_id,
            "path": str(cand_path),
            "reason": "audio_identity_changed_after_discovery",
            "error": f"Verified audio file identity changed after discovery: {verified_target}",
        }
    return verified_target, None


def _sha256_open_fd(fd: int) -> tuple[str, int]:
    """Compute SHA-256 hex digest and byte count directly from an open file descriptor."""
    h = hashlib.sha256()
    total_read = 0
    while True:
        chunk = os.read(fd, 256 * 1024)
        if not chunk:
            break
        h.update(chunk)
        total_read += len(chunk)
    return h.hexdigest().lower(), total_read


def _fingerprint_verified_loose_audio(
    seg: SegmentRecord,
    cand: Path,
    *,
    fingerprint_cache: dict[tuple[str, str], Any] | None = None,
) -> str | None:
    """Compute (or return cached) SHA-256 for a loose audio copy bound to its discovery identity.

    Opens the resolved regular file directly via `os.open` (with `O_NOFOLLOW` when bound),
    validates `os.fstat(fd)` against `SF_DATALESS`, `S_ISREG`, the discovery `(dev, ino)` binding,
    and declared positive `byteCount` before hashing or accepting a cache entry, hashes from that
    same descriptor, and re-verifies both `fstat(fd)` and the live discovery binding before
    returning or populating `fingerprint_cache`.
    """
    read_path, bind_err = _resolve_verified_loose_audio_read_target(seg, cand)
    if bind_err is not None or read_path is None:
        return None
    binding = seg.audio_verified_targets.get(cand)
    has_binding = binding is not None
    verified_ident = binding[1] if binding is not None else None
    exp_set = _expected_byte_set_for_loose(seg, cand)
    cache_key = ("file", str(read_path))
    open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if has_binding and hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW

    for _attempt in range(2):
        # Pre-open dataless / binding guard so we never trigger iCloud materialization via os.open.
        try:
            pre_st = os.lstat(read_path) if has_binding else os.stat(read_path)
        except OSError:
            return None
        if has_binding and stat.S_ISLNK(pre_st.st_mode):
            return None
        if not stat.S_ISREG(pre_st.st_mode):
            return None
        if _stat_is_dataless(pre_st):
            return None
        if not has_binding and is_dataless_file(read_path):
            return None
        if verified_ident is not None and (int(pre_st.st_dev), int(pre_st.st_ino)) != verified_ident:
            return None
        if pre_st.st_size <= 0 or (exp_set and pre_st.st_size not in exp_set):
            return None

        fd = -1
        try:
            fd = os.open(str(read_path), open_flags)
            st1 = os.fstat(fd)
            if not stat.S_ISREG(st1.st_mode):
                return None
            if _stat_is_dataless(st1):
                return None
            if verified_ident is not None and (int(st1.st_dev), int(st1.st_ino)) != verified_ident:
                return None
            if st1.st_size <= 0 or (exp_set and st1.st_size not in exp_set):
                return None
            s1 = _file_fingerprint_stamp(st1)

            if fingerprint_cache is not None:
                cached_entry = fingerprint_cache.get(cache_key)
                if (
                    isinstance(cached_entry, tuple)
                    and len(cached_entry) == 2
                    and cached_entry[0] == s1
                    and isinstance(cached_entry[1], str)
                    and cached_entry[1]
                ):
                    post_path, post_err = _resolve_verified_loose_audio_read_target(seg, cand)
                    if post_err is not None or post_path != read_path:
                        return None
                    st_live = os.lstat(read_path) if has_binding else os.stat(read_path)
                    if (
                        _file_fingerprint_stamp(os.fstat(fd)) == s1
                        and _file_fingerprint_stamp(st_live) == s1
                    ):
                        return cached_entry[1]
                    continue

            cand_digest, total_read = _sha256_open_fd(fd)
            if total_read != st1.st_size or total_read <= 0 or (exp_set and total_read not in exp_set):
                continue
            st2 = os.fstat(fd)
            if _file_fingerprint_stamp(st2) != s1:
                continue
            post_path, post_err = _resolve_verified_loose_audio_read_target(seg, cand)
            if post_err is not None or post_path != read_path:
                return None
            st_live = os.lstat(read_path) if has_binding else os.stat(read_path)
            if _file_fingerprint_stamp(st_live) != s1:
                continue
            if fingerprint_cache is not None:
                fingerprint_cache[cache_key] = (s1, cand_digest)
            return cand_digest
        except OSError:
            return None
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return None


def _fingerprint_verified_zip_member(
    seg: SegmentRecord,
    zpath: Path,
    member: str,
    *,
    fingerprint_cache: dict[tuple[str, str], Any] | None = None,
) -> str | None:
    """Compute (or return cached) SHA-256 for a `.ctxaudio.zip` audio member bound to its open FD."""
    read_zpath, z_bind_err = _resolve_verified_zip_read_target(seg, zpath)
    if z_bind_err is not None or read_zpath is None:
        return None
    binding = seg.zip_verified_targets.get(zpath)
    has_binding = binding is not None
    verified_ident = binding[1] if binding is not None else None
    verified_stamp = binding[2] if binding is not None else None
    exp_set = _expected_byte_set_for_zip(seg, zpath, member)
    cache_key = ("zip", f"{read_zpath}::{member}")
    open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if has_binding and hasattr(os, "O_NOFOLLOW"):
        open_flags |= os.O_NOFOLLOW

    for _attempt in range(2):
        try:
            pre_st = os.lstat(read_zpath) if has_binding else os.stat(read_zpath)
        except OSError:
            return None
        if has_binding and stat.S_ISLNK(pre_st.st_mode):
            return None
        if not stat.S_ISREG(pre_st.st_mode):
            return None
        if _stat_is_dataless(pre_st):
            return None
        if not has_binding and is_dataless_file(read_zpath):
            return None
        if verified_ident is not None and (int(pre_st.st_dev), int(pre_st.st_ino)) != verified_ident:
            return None
        if verified_stamp is not None and _file_fingerprint_stamp(pre_st) != verified_stamp:
            return None

        fd = -1
        try:
            fd = os.open(str(read_zpath), open_flags)
            st1 = os.fstat(fd)
            if not stat.S_ISREG(st1.st_mode):
                return None
            if _stat_is_dataless(st1):
                return None
            if verified_ident is not None and (int(st1.st_dev), int(st1.st_ino)) != verified_ident:
                return None
            s1 = _file_fingerprint_stamp(st1)
            if verified_stamp is not None and s1 != verified_stamp:
                return None
            zf_fp = os.fdopen(fd, "rb")
            fd = -1  # Ownership transferred to zf_fp.
            with zf_fp:
                with zipfile.ZipFile(zf_fp, "r") as zf:
                    if _validate_open_zip_manifest_for_segment(zf, seg, zpath) is not None:
                        return None
                    info = zf.getinfo(member)
                    member_size = info.file_size
                    if member_size <= 0 or (exp_set and member_size not in exp_set):
                        return None
                    if fingerprint_cache is not None:
                        cached_entry = fingerprint_cache.get(cache_key)
                        if (
                            isinstance(cached_entry, tuple)
                            and len(cached_entry) == 2
                            and cached_entry[0] == s1
                            and isinstance(cached_entry[1], str)
                            and cached_entry[1]
                        ):
                            post_zp, post_err = _resolve_verified_zip_read_target(seg, zpath)
                            if post_err is not None or post_zp != read_zpath:
                                return None
                            st_live = os.lstat(read_zpath) if has_binding else os.stat(read_zpath)
                            if (
                                _file_fingerprint_stamp(os.fstat(zf_fp.fileno())) == s1
                                and _file_fingerprint_stamp(st_live) == s1
                            ):
                                return cached_entry[1]
                            continue
                    h = hashlib.sha256()
                    total_read = 0
                    with zf.open(info, "r") as member_stream:
                        while True:
                            chunk = member_stream.read(1 << 20)
                            if not chunk:
                                break
                            h.update(chunk)
                            total_read += len(chunk)
                if total_read != member_size or total_read <= 0 or (exp_set and total_read not in exp_set):
                    continue
                if _file_fingerprint_stamp(os.fstat(zf_fp.fileno())) != s1:
                    continue
            post_zp, post_err = _resolve_verified_zip_read_target(seg, zpath)
            if post_err is not None or post_zp != read_zpath:
                return None
            st_live = os.lstat(read_zpath) if has_binding else os.stat(read_zpath)
            if _file_fingerprint_stamp(st_live) != s1:
                continue
            digest = h.hexdigest().lower()
            if fingerprint_cache is not None:
                fingerprint_cache[cache_key] = (s1, digest)
            return digest
        except Exception:
            return None
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return None


def _all_audio_content_sha256s_for_seg(
    seg: SegmentRecord,
    fingerprint_cache: dict[tuple[str, str], Any] | None = None,
) -> set[str]:
    """Compute SHA-256 content fingerprints across all size-valid materialized local audio copies
    (used for hashless manifests).

    Rejects empty (0-byte) copies and copies disagreeing with their declared positive `byteCount`
    BEFORE hashing or accepting a cached digest, binds open file descriptors to discovery identity
    and `(dev, ino, size, mtime_ns, ctime_ns)`, and verifies the binding and stamp stay stable
    across hashing so an atomic replacement never produces or caches a mismatched digest.
    """
    hashes: set[str] = set()
    loose: list[Path] = []
    if seg.audio_path is not None:
        loose.append(seg.audio_path)
    loose.extend(seg.alternate_audio_paths)
    for cand in loose:
        digest = _fingerprint_verified_loose_audio(seg, cand, fingerprint_cache=fingerprint_cache)
        if digest is not None:
            hashes.add(digest)
    zips: list[tuple[Path, str]] = []
    if seg.zip_packet_path is not None and bool(seg.zip_audio_member):
        zips.append((seg.zip_packet_path, seg.zip_audio_member))
    zips.extend(seg.alternate_zip_sources)
    for zpath, member in zips:
        digest = _fingerprint_verified_zip_member(seg, zpath, member, fingerprint_cache=fingerprint_cache)
        if digest is not None:
            hashes.add(digest)
    return hashes


def _local_audio_candidate_count(seg: SegmentRecord) -> int:
    return (
        (1 if seg.audio_path is not None else 0)
        + len(seg.alternate_audio_paths)
        + (1 if (seg.zip_packet_path is not None and seg.zip_audio_member) else 0)
        + len(seg.alternate_zip_sources)
    )


def _expected_byte_set_for_loose(seg: SegmentRecord, cand: Path) -> set[int]:
    opts: set[int] = set()
    cand_opts = seg.audio_expected_byte_candidates.get(cand)
    if cand_opts:
        opts.update(v for v in cand_opts if v > 0)
    if cand in seg.audio_expected_bytes:
        val = seg.audio_expected_bytes[cand]
        if val is not None and val > 0:
            opts.add(val)
    elif not opts and seg.byte_count is not None and seg.byte_count > 0:
        opts.add(seg.byte_count)
    return opts


def _expected_byte_set_for_zip(seg: SegmentRecord, zpath: Path, member: str) -> set[int]:
    key = (zpath, member)
    opts: set[int] = set()
    cand_opts = seg.zip_expected_byte_candidates.get(key)
    if cand_opts:
        opts.update(v for v in cand_opts if v > 0)
    if key in seg.zip_expected_bytes:
        val = seg.zip_expected_bytes[key]
        if val is not None and val > 0:
            opts.add(val)
    elif not opts and seg.byte_count is not None and seg.byte_count > 0:
        opts.add(seg.byte_count)
    return opts


def _single_verified_audio_content_sha256(
    seg: SegmentRecord,
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> tuple[str | None, bool]:
    """Return `(sole_digest, has_conflict)` across all materialized local audio candidates of `seg`."""
    cshas = _all_audio_content_sha256s_for_seg(seg, fingerprint_cache=fingerprint_cache)
    if len(cshas) == 1:
        return next(iter(cshas)), False
    if len(cshas) > 1:
        return None, True
    return None, False


def _has_external_audio_decoder() -> bool:
    return bool(shutil.which("afconvert") or shutil.which("ffmpeg"))


def _is_valid_sim_threshold(value: Any) -> bool:
    """Cosine similarity threshold is valid across the full cosine range [-1.0, 1.0]."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and -1.0 <= float(value) <= 1.0
    )


def _is_dir_case_insensitive(parent: Path, filenames: list[str] | None = None) -> bool:
    """Detect whether `parent` resides on a case-insensitive filesystem using read-only lstat checks
    confined strictly to the same volume (`st_dev`) as `parent` (avoiding cross-mount false positives
    under `/Volumes` on macOS)."""
    try:
        parent_dev = os.lstat(parent).st_dev
    except OSError:
        return False

    def _unenumerated_case_variant(name: str, enumerated: set[str]) -> str | None:
        swapped = name.swapcase()
        if swapped != name and swapped not in enumerated:
            return swapped
        for idx, ch in enumerate(name):
            if ("a" <= ch <= "z") or ("A" <= ch <= "Z"):
                alt = name[:idx] + ch.swapcase() + name[idx + 1 :]
                if alt != name and alt not in enumerated:
                    return alt
        return None

    probe_pairs: list[tuple[Path, Path]] = []
    if filenames is not None:
        name_set = set(filenames)
        for fn in filenames:
            alt_fn = _unenumerated_case_variant(fn, name_set)
            if alt_fn is not None:
                probe_pairs.append((parent / fn, parent / alt_fn))
                break
    else:
        try:
            with os.scandir(parent) as it:
                scanned_names = [entry.name for entry in it]
            scanned_set = set(scanned_names)
            for fn in scanned_names:
                alt_fn = _unenumerated_case_variant(fn, scanned_set)
                if alt_fn is not None:
                    probe_pairs.append((parent / fn, parent / alt_fn))
                    break
        except OSError:
            pass

    for orig_p, alt_p in probe_pairs:
        try:
            st_orig = os.lstat(orig_p)
        except OSError:
            continue
        try:
            st_alt = os.lstat(alt_p)
        except FileNotFoundError:
            return False
        except OSError:
            continue
        if int(st_orig.st_ino) == 0 or int(st_alt.st_ino) == 0:
            continue
        return (st_orig.st_dev, st_orig.st_ino) == (st_alt.st_dev, st_alt.st_ino)

    # Only fall back to probing `parent` or its ancestors when the containing directory resides on
    # the EXACT same filesystem device (`st_dev == parent_dev`), never across mount boundaries.
    try:
        cur = parent
        while cur != cur.parent:
            try:
                st_cur = os.lstat(cur)
                st_cur_parent = os.lstat(cur.parent)
            except OSError:
                break
            if st_cur.st_dev != parent_dev or st_cur_parent.st_dev != parent_dev:
                break
            if cur.name and cur.name.swapcase() != cur.name:
                try:
                    st_swapped = os.lstat(cur.parent / cur.name.swapcase())
                except FileNotFoundError:
                    return False
                except OSError:
                    break
                if int(st_cur.st_ino) == 0 or int(st_swapped.st_ino) == 0:
                    cur = cur.parent
                    continue
                return (st_cur.st_dev, st_cur.st_ino) == (st_swapped.st_dev, st_swapped.st_ino)
            cur = cur.parent
    except OSError:
        pass
    return False


def _lstat_identity(path: Path) -> tuple[int, int] | None:
    try:
        st = os.lstat(path)
        ino = int(st.st_ino)
        if ino == 0:
            return None
        return (int(st.st_dev), ino)
    except OSError:
        return None


def _sidecar_index_insert(bucket_map: dict[str, list[str]], key: str, fname: str) -> None:
    bucket = bucket_map.setdefault(key, [])
    if fname not in bucket:
        bucket.append(fname)
        if len(bucket) > 1:
            bucket.sort()


def _sidecar_index_remove(bucket_map: dict[str, list[str]], key: str, fname: str) -> None:
    bucket = bucket_map.get(key)
    if not bucket:
        return
    try:
        bucket.remove(fname)
    except ValueError:
        return
    if not bucket:
        bucket_map.pop(key, None)


def _add_entry_to_dir_sidecar_index(index: dict[str, Any], fname: str) -> None:
    """Incrementally index a single directory entry name into an existing directory sidecar index."""
    case_insensitive = bool(index.get("case_insensitive"))
    all_names: set[str] = index["all_names"]
    if fname in all_names:
        return
    all_names.add(fname)

    def _key(prefix_part: str) -> str:
        return prefix_part.lower() if case_insensitive else prefix_part

    def _nfc_key(prefix_part: str) -> str:
        norm = unicodedata.normalize("NFC", prefix_part)
        return norm.lower() if case_insensitive else norm

    if case_insensitive:
        _sidecar_index_insert(index["names_by_lower"], fname.lower(), fname)
    if not fname.isascii():
        _sidecar_index_insert(index["names_by_nfc"], _nfc_key(fname), fname)

    lower_name = fname.lower()
    if fname.startswith(".") and lower_name.endswith(".icloud"):
        logical = fname[1 : -len(".icloud")]
        logical_lower = logical.lower()
        logical_stem, logical_ext = os.path.splitext(logical)
        if logical_ext.lower() in _AUDIO_SUFFIXES:
            _sidecar_index_insert(index["stub_audio_by_logical"], _key(logical), fname)
            if not logical.isascii():
                _sidecar_index_insert(index["stub_audio_by_logical_nfc"], _nfc_key(logical), fname)
            if logical_stem:
                _sidecar_index_insert(index["stub_audio_by_prefix"], _key(logical_stem), fname)
                if not logical_stem.isascii():
                    _sidecar_index_insert(index["stub_audio_by_prefix_nfc"], _nfc_key(logical_stem), fname)
        elif logical_lower.endswith(".txt"):
            m = _TRANSCRIPT_MARKER_RE.search(logical)
            if m is not None and m.start() > 0:
                tr_prefix = logical[: m.start()]
                _sidecar_index_insert(index["stub_tr_txt"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_insert(index["stub_tr_txt_nfc"], _nfc_key(tr_prefix), fname)
            else:
                plain_stem = logical[:-4]
                _sidecar_index_insert(index["stub_plain_txt"], _key(plain_stem), fname)
                if not plain_stem.isascii():
                    _sidecar_index_insert(index["stub_plain_txt_nfc"], _nfc_key(plain_stem), fname)
        elif logical_lower.endswith(".json"):
            m = _TRANSCRIPT_MARKER_RE.search(logical)
            if m is not None and m.start() > 0:
                tr_prefix = logical[: m.start()]
                _sidecar_index_insert(index["stub_tr_json"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_insert(index["stub_tr_json_nfc"], _nfc_key(tr_prefix), fname)
    elif not fname.startswith("."):
        stem_part, ext_part = os.path.splitext(fname)
        if ext_part.lower() in _AUDIO_SUFFIXES:
            if stem_part:
                _sidecar_index_insert(index["audio_by_prefix"], _key(stem_part), fname)
                if not stem_part.isascii():
                    _sidecar_index_insert(index["audio_by_prefix_nfc"], _nfc_key(stem_part), fname)
        elif lower_name.endswith(".txt"):
            m = _TRANSCRIPT_MARKER_RE.search(fname)
            if m is not None and m.start() > 0:
                tr_prefix = fname[: m.start()]
                _sidecar_index_insert(index["tx_tr_txt"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_insert(index["tx_tr_txt_nfc"], _nfc_key(tr_prefix), fname)
            else:
                plain_stem = fname[:-4]
                _sidecar_index_insert(index["tx_plain_txt"], _key(plain_stem), fname)
                if not plain_stem.isascii():
                    _sidecar_index_insert(index["tx_plain_txt_nfc"], _nfc_key(plain_stem), fname)
        elif lower_name.endswith(".json"):
            m = _TRANSCRIPT_MARKER_RE.search(fname)
            if m is not None and m.start() > 0:
                tr_prefix = fname[: m.start()]
                _sidecar_index_insert(index["tx_tr_json"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_insert(index["tx_tr_json_nfc"], _nfc_key(tr_prefix), fname)


def _remove_entry_from_dir_sidecar_index(index: dict[str, Any], fname: str) -> None:
    """Incrementally remove a vanished entry (such as a materialized `.icloud` stub) from a sidecar index."""
    case_insensitive = bool(index.get("case_insensitive"))
    all_names: set[str] = index["all_names"]
    if fname not in all_names:
        return
    all_names.discard(fname)

    def _key(prefix_part: str) -> str:
        return prefix_part.lower() if case_insensitive else prefix_part

    def _nfc_key(prefix_part: str) -> str:
        norm = unicodedata.normalize("NFC", prefix_part)
        return norm.lower() if case_insensitive else norm

    if case_insensitive:
        _sidecar_index_remove(index["names_by_lower"], fname.lower(), fname)
    if not fname.isascii():
        _sidecar_index_remove(index["names_by_nfc"], _nfc_key(fname), fname)

    lower_name = fname.lower()
    if fname.startswith(".") and lower_name.endswith(".icloud"):
        logical = fname[1 : -len(".icloud")]
        logical_lower = logical.lower()
        logical_stem, logical_ext = os.path.splitext(logical)
        if logical_ext.lower() in _AUDIO_SUFFIXES:
            _sidecar_index_remove(index["stub_audio_by_logical"], _key(logical), fname)
            if not logical.isascii():
                _sidecar_index_remove(index["stub_audio_by_logical_nfc"], _nfc_key(logical), fname)
            if logical_stem:
                _sidecar_index_remove(index["stub_audio_by_prefix"], _key(logical_stem), fname)
                if not logical_stem.isascii():
                    _sidecar_index_remove(index["stub_audio_by_prefix_nfc"], _nfc_key(logical_stem), fname)
        elif logical_lower.endswith(".txt"):
            m = _TRANSCRIPT_MARKER_RE.search(logical)
            if m is not None and m.start() > 0:
                tr_prefix = logical[: m.start()]
                _sidecar_index_remove(index["stub_tr_txt"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_remove(index["stub_tr_txt_nfc"], _nfc_key(tr_prefix), fname)
            else:
                plain_stem = logical[:-4]
                _sidecar_index_remove(index["stub_plain_txt"], _key(plain_stem), fname)
                if not plain_stem.isascii():
                    _sidecar_index_remove(index["stub_plain_txt_nfc"], _nfc_key(plain_stem), fname)
        elif logical_lower.endswith(".json"):
            m = _TRANSCRIPT_MARKER_RE.search(logical)
            if m is not None and m.start() > 0:
                tr_prefix = logical[: m.start()]
                _sidecar_index_remove(index["stub_tr_json"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_remove(index["stub_tr_json_nfc"], _nfc_key(tr_prefix), fname)
    elif not fname.startswith("."):
        stem_part, ext_part = os.path.splitext(fname)
        if ext_part.lower() in _AUDIO_SUFFIXES:
            if stem_part:
                _sidecar_index_remove(index["audio_by_prefix"], _key(stem_part), fname)
                if not stem_part.isascii():
                    _sidecar_index_remove(index["audio_by_prefix_nfc"], _nfc_key(stem_part), fname)
        elif lower_name.endswith(".txt"):
            m = _TRANSCRIPT_MARKER_RE.search(fname)
            if m is not None and m.start() > 0:
                tr_prefix = fname[: m.start()]
                _sidecar_index_remove(index["tx_tr_txt"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_remove(index["tx_tr_txt_nfc"], _nfc_key(tr_prefix), fname)
            else:
                plain_stem = fname[:-4]
                _sidecar_index_remove(index["tx_plain_txt"], _key(plain_stem), fname)
                if not plain_stem.isascii():
                    _sidecar_index_remove(index["tx_plain_txt_nfc"], _nfc_key(plain_stem), fname)
        elif lower_name.endswith(".json"):
            m = _TRANSCRIPT_MARKER_RE.search(fname)
            if m is not None and m.start() > 0:
                tr_prefix = fname[: m.start()]
                _sidecar_index_remove(index["tx_tr_json"], _key(tr_prefix), fname)
                if not tr_prefix.isascii():
                    _sidecar_index_remove(index["tx_tr_json_nfc"], _nfc_key(tr_prefix), fname)


def _resolve_enumerated_entry_path(
    parent: Path,
    name: str,
    dir_sidecar_index: dict[str, Any] | None,
) -> Path:
    """Resolve `parent / name` to the directory's enumerated entry spelling when the filesystem
    folded case or Unicode normalization (e.g. NFC manifest `café.m4a` vs NFD APFS entry), without
    ever conflating distinct hard links that are both enumerated in the directory."""
    literal = parent / name
    if dir_sidecar_index is None:
        return literal
    all_names: set[str] = dir_sidecar_index.get("all_names") or set()
    if name in all_names:
        return literal
    lit_ident = _lstat_identity(literal)
    if lit_ident is None:
        return literal
    idx_ci = bool(dir_sidecar_index.get("case_insensitive"))
    candidates: list[str] = []
    if idx_ci:
        candidates.extend(dir_sidecar_index.get("names_by_lower", {}).get(name.lower(), ()))
    if not name.isascii():
        nfc_key = unicodedata.normalize("NFC", name)
        if idx_ci:
            nfc_key = nfc_key.lower()
        for fn in dir_sidecar_index.get("names_by_nfc", {}).get(nfc_key, ()):
            if fn not in candidates:
                candidates.append(fn)
    for fn in candidates:
        cand_path = parent / fn
        if _lstat_identity(cand_path) == lit_ident:
            return cand_path
    return literal


def _build_dir_sidecar_index(
    filenames: list[str],
    *,
    case_insensitive: bool = False,
) -> dict[str, Any]:
    """Index transcript sidecars, enumerated names, and audio/transcript `.icloud` stubs once per walked directory."""
    index: dict[str, Any] = {
        "case_insensitive": case_insensitive,
        "all_names": set(),
        "names_by_lower": {},
        "names_by_nfc": {},
        "tx_tr_txt": {},
        "tx_tr_txt_nfc": {},
        "tx_tr_json": {},
        "tx_tr_json_nfc": {},
        "tx_plain_txt": {},
        "tx_plain_txt_nfc": {},
        "stub_tr_txt": {},
        "stub_tr_txt_nfc": {},
        "stub_tr_json": {},
        "stub_tr_json_nfc": {},
        "stub_plain_txt": {},
        "stub_plain_txt_nfc": {},
        "audio_by_prefix": {},
        "audio_by_prefix_nfc": {},
        "stub_audio_by_logical": {},
        "stub_audio_by_logical_nfc": {},
        "stub_audio_by_prefix": {},
        "stub_audio_by_prefix_nfc": {},
    }
    for fname in sorted(filenames):
        _add_entry_to_dir_sidecar_index(index, fname)
    return index


def _is_dir_at_or_within_root(
    cand_dir: Path,
    resolved_root_str: str,
    root_ident: tuple[int, int] | None,
) -> bool:
    cand_str = str(cand_dir)
    if root_ident is None:
        try:
            if os.path.commonpath([cand_str, resolved_root_str]) == resolved_root_str:
                return True
        except ValueError:
            pass
        return False
    # When scan-time `(st_dev, st_ino)` root identity is known, require the live directory at
    # `resolved_root_str` (or an ancestor of `cand_dir`) to match that exact identity so a
    # mid-scan replacement/remount at the same path cannot silently adopt a different library.
    try:
        if os.path.commonpath([cand_str, resolved_root_str]) == resolved_root_str:
            live_root_ident = _file_identity(Path(resolved_root_str))
            if live_root_ident is not None and live_root_ident == root_ident:
                return True
    except ValueError:
        pass
    anc = cand_dir
    while True:
        try:
            st = os.stat(anc)
            if (int(st.st_dev), int(st.st_ino)) == root_ident:
                return True
        except (FileNotFoundError, NotADirectoryError):
            pass
        except OSError:
            return False
        anc_parent = anc.parent
        if anc_parent == anc:
            break
        anc = anc_parent
    return False


def _resolve_containment_roots(roots: Iterable[Path]) -> list[tuple[str, tuple[int, int] | None]]:
    resolved: list[tuple[str, tuple[int, int] | None]] = []
    for root_dir in roots:
        try:
            pre_ident = _file_identity(root_dir)
            rr = root_dir.resolve()
            post_ident = _file_identity(rr)
            if pre_ident is not None and post_ident is not None and post_ident != pre_ident:
                continue
            resolved.append((str(rr), post_ident))
        except (OSError, ValueError, RuntimeError):
            continue
    return resolved


class _SidecarEscapeError(ValueError):
    """Raised when a sidecar's parent directory or symlink target escapes the pinned roots."""


class _SidecarDatalessError(OSError):
    """Raised when an fd-verified sidecar entry is an unmaterialized iCloud dataless file."""


def _is_symlink_target_within_roots(
    named_entry: Path,
    resolved_roots: list[tuple[str, tuple[int, int] | None]],
) -> bool:
    """Verify that `named_entry`'s parent directory resolves within one of `resolved_roots` AND
    (if `named_entry` is itself a symlink) its resolved target lies strictly within one of
    `resolved_roots` — BEFORE calling `stat`, `is_dataless_file`, or opening/reading it."""
    if not resolved_roots:
        return False
    try:
        resolved_parent = named_entry.parent.resolve(strict=False)
    except (OSError, ValueError, RuntimeError):
        return False
    if not any(
        _is_dir_at_or_within_root(resolved_parent, resolved_root_str, root_ident)
        for resolved_root_str, root_ident in resolved_roots
    ):
        return False
    try:
        lst = os.lstat(named_entry)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return True
    if not stat.S_ISLNK(lst.st_mode):
        return True
    try:
        resolved_target = named_entry.resolve(strict=False)
    except (OSError, ValueError, RuntimeError):
        return False
    resolved_target_str = str(resolved_target)
    resolved_target_ident = _file_identity(resolved_target)
    for resolved_root_str, root_ident in resolved_roots:
        target_is_root = resolved_target_str == resolved_root_str or (
            root_ident is not None and resolved_target_ident == root_ident
        )
        if not target_is_root and _is_dir_at_or_within_root(
            resolved_target.parent, resolved_root_str, root_ident
        ):
            return True
    return False


def _supports_dir_fd_open() -> bool:
    """Return True on POSIX platforms that support `O_DIRECTORY`, `O_NOFOLLOW`, and `dir_fd` opens.

    Note: on macOS CPython 3.11+, `os.open` and `os.stat` are registered in `os.supports_dir_fd`
    (with `follow_symlinks=False` via `os.supports_follow_symlinks`), whereas `os.lstat` is NOT
    listed in `os.supports_dir_fd`.
    """
    return (
        os.name != "nt"
        and hasattr(os, "O_DIRECTORY")
        and hasattr(os, "O_NOFOLLOW")
        and os.open in getattr(os, "supports_dir_fd", set())
        and os.stat in getattr(os, "supports_dir_fd", set())
        and os.stat in getattr(os, "supports_follow_symlinks", set())
    )


def _match_resolved_dir_to_pinned_root(
    resolved_dir: Path,
    resolved_roots: list[tuple[str, tuple[int, int] | None]],
) -> tuple[str, tuple[int, int] | None, tuple[str, ...]] | None:
    """Find a pinned root containing `resolved_dir` and return `(root_str, root_ident, rel_parts)`.

    Derives `rel_parts` from the exact ancestor whose scan-time `(st_dev, st_ino)` identity (or
    path when `root_ident` is unavailable) matches the pinned root, so case-insensitive APFS
    aliases still resolve cleanly while mid-scan root replacements/remounts are rejected.
    """
    # Prefer the most specific (longest) matching root when nested roots are selected.
    ordered_roots = sorted(resolved_roots, key=lambda item: len(item[0]), reverse=True)
    for resolved_root_str, root_ident in ordered_roots:
        cur = resolved_dir
        rev_parts: list[str] = []
        while True:
            if root_ident is not None:
                cur_ident = _file_identity(cur)
                matched = cur_ident is not None and cur_ident == root_ident
            else:
                matched = str(cur) == resolved_root_str
            if matched:
                return resolved_root_str, root_ident, tuple(reversed(rev_parts))
            parent = cur.parent
            if parent == cur:
                break
            rev_parts.append(cur.name)
            cur = parent
    return None


def _open_dir_walk_nofollow(
    root_str: str,
    root_ident: tuple[int, int] | None,
    rel_parts: tuple[str, ...],
    display_path: Path,
) -> int:
    """Open `root_str/rel_parts` using `O_DIRECTORY | O_NOFOLLOW` at every step below the pinned root."""
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open(root_str, dir_flags)
    try:
        root_st = os.fstat(cur_fd)
        if not stat.S_ISDIR(root_st.st_mode):
            raise _SidecarEscapeError(f"Pinned sync root is not a directory: {root_str}")
        if root_ident is not None and (root_st.st_dev, root_st.st_ino) != root_ident:
            raise _SidecarEscapeError(f"Pinned sync root identity changed during read: {root_str}")
        for part in rel_parts:
            if not part or part in (".", ".."):
                raise _SidecarEscapeError(f"Invalid relative directory component for sidecar: {display_path}")
            try:
                next_fd = os.open(part, dir_flags | nofollow_flag, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise _SidecarEscapeError(
                        f"Transcript sidecar parent directory became a symlink or non-directory: {display_path}"
                    ) from exc
                raise
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        try:
            os.close(cur_fd)
        except OSError:
            pass
        raise


def _open_contained_readonly_fd(
    target_path: Path,
    resolved_roots: list[tuple[str, tuple[int, int] | None]],
    flags: int,
    *,
    allow_external_leaf_symlink: bool = False,
) -> int:
    """Open `target_path` read-only bound to a root-walked `O_DIRECTORY | O_NOFOLLOW` directory FD.

    Rejects any parent directory swap or sync-root identity change outside `resolved_roots`, and
    checks `SF_DATALESS` before calling `os.open` so cloud-only iCloud files are never materialized
    during discovery. When `allow_external_leaf_symlink` is False (default for transcript sidecars),
    leaf symlinks must also resolve inside `resolved_roots`; when True (for recording manifests),
    the manifest's parent directory is strictly pinned to the scan-time root while a legitimate
    shared leaf symlink may point outside.
    """
    if not resolved_roots:
        raise _SidecarEscapeError(f"No pinned sync roots available to verify file: {target_path}")
    entry_name = target_path.name
    if not entry_name or entry_name in (".", ".."):
        raise _SidecarEscapeError(f"Invalid filename: {target_path}")
    parent_resolved = target_path.parent.resolve(strict=True)
    parent_match = _match_resolved_dir_to_pinned_root(parent_resolved, resolved_roots)
    if parent_match is None:
        raise _SidecarEscapeError(f"File parent escapes selected sync root: {target_path}")

    nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
    base_ro_flags = (flags & ~getattr(os, "O_WRONLY", 1) & ~getattr(os, "O_RDWR", 2)) | os.O_RDONLY
    ro_flags = base_ro_flags | nofollow_flag
    parent_fd = _open_dir_walk_nofollow(*parent_match, display_path=target_path)
    link_target: str | None = None
    try:
        entry_lst = os.stat(entry_name, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(entry_lst.st_mode):
            if allow_external_leaf_symlink:
                target_st = os.stat(entry_name, dir_fd=parent_fd, follow_symlinks=True)
                if not stat.S_ISREG(target_st.st_mode):
                    raise OSError(errno.EINVAL, "Symlink target is not a regular file", str(target_path))
                if _stat_is_dataless(entry_lst) or _stat_is_dataless(target_st):
                    raise _SidecarDatalessError(errno.EAGAIN, "File is cloud-only (dataless)", str(target_path))
                fd = os.open(entry_name, base_ro_flags, dir_fd=parent_fd)
                try:
                    fd_st = os.fstat(fd)
                    if not stat.S_ISREG(fd_st.st_mode):
                        raise OSError(errno.EINVAL, "Symlink target is not a regular file", str(target_path))
                    if _stat_is_dataless(fd_st):
                        raise _SidecarDatalessError(errno.EAGAIN, "File is cloud-only (dataless)", str(target_path))
                except BaseException:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
                return fd
            link_target = os.readlink(entry_name, dir_fd=parent_fd)
        else:
            if not stat.S_ISREG(entry_lst.st_mode):
                raise OSError(errno.EINVAL, "Transcript sidecar is not a regular file", str(target_path))
            if _stat_is_dataless(entry_lst):
                raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar is cloud-only (dataless)", str(target_path))
            try:
                fd = os.open(entry_name, ro_flags, dir_fd=parent_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise _SidecarEscapeError(
                        f"Transcript sidecar became a symlink during open: {target_path}"
                    ) from exc
                raise
            try:
                fd_st = os.fstat(fd)
                if not stat.S_ISREG(fd_st.st_mode):
                    raise OSError(errno.EINVAL, "Transcript sidecar is not a regular file", str(target_path))
                if _stat_is_dataless(fd_st):
                    raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar is cloud-only (dataless)", str(target_path))
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            return fd
    finally:
        try:
            os.close(parent_fd)
        except OSError:
            pass

    # Symlink sidecar: resolve relative to the verified parent directory, confirm strict containment
    # inside one of `resolved_roots`, then open the resolved leaf via a fresh root-walked `O_NOFOLLOW`.
    assert link_target is not None
    link_path = Path(link_target)
    resolved_target = (link_path if link_path.is_absolute() else (parent_resolved / link_path)).resolve(strict=True)
    resolved_target_str = str(resolved_target)
    resolved_target_ident = _file_identity(resolved_target)
    for resolved_root_str, root_ident in resolved_roots:
        if resolved_target_str == resolved_root_str or (
            root_ident is not None and resolved_target_ident == root_ident
        ):
            raise _SidecarEscapeError(f"Transcript sidecar symlink points to sync root directory: {target_path}")
    target_match = _match_resolved_dir_to_pinned_root(resolved_target.parent, resolved_roots)
    if target_match is None:
        raise _SidecarEscapeError(f"Transcript sidecar symlink target escapes selected sync root: {target_path}")
    target_name = resolved_target.name
    if not target_name or target_name in (".", ".."):
        raise _SidecarEscapeError(f"Invalid resolved sidecar target name: {target_path}")
    target_dir_fd = _open_dir_walk_nofollow(*target_match, display_path=target_path)
    try:
        t_lst = os.stat(target_name, dir_fd=target_dir_fd, follow_symlinks=False)
        if stat.S_ISLNK(t_lst.st_mode):
            raise _SidecarEscapeError(f"Transcript sidecar symlink target changed during open: {target_path}")
        if not stat.S_ISREG(t_lst.st_mode):
            raise OSError(errno.EINVAL, "Transcript sidecar symlink target is not a regular file", str(target_path))
        if _stat_is_dataless(t_lst):
            raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar target is cloud-only (dataless)", str(target_path))
        try:
            fd = os.open(target_name, ro_flags, dir_fd=target_dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise _SidecarEscapeError(
                    f"Transcript sidecar symlink target became a symlink during open: {target_path}"
                ) from exc
            raise
        try:
            fd_st = os.fstat(fd)
            if not stat.S_ISREG(fd_st.st_mode):
                raise OSError(errno.EINVAL, "Transcript sidecar symlink target is not a regular file", str(target_path))
            if _stat_is_dataless(fd_st):
                raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar target is cloud-only (dataless)", str(target_path))
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        return fd
    finally:
        try:
            os.close(target_dir_fd)
        except OSError:
            pass


def _read_contained_text_file(
    candidate: Path,
    resolved_roots: list[tuple[str, tuple[int, int] | None]],
    *,
    allow_external_leaf_symlink: bool = False,
) -> str:
    """Read UTF-8 text from `candidate` while validating containment against `resolved_roots`.

    Uses a root-walked `O_DIRECTORY | O_NOFOLLOW` descriptor opener on POSIX platforms, and a
    containment-preserving regular-file read with pre/post containment and inode checks on
    platforms without directory-FD support (e.g. Windows).
    """
    if _supports_dir_fd_open():
        def _opener(_path: str | os.PathLike[str], flags: int) -> int:
            return _open_contained_readonly_fd(
                candidate,
                resolved_roots,
                flags,
                allow_external_leaf_symlink=allow_external_leaf_symlink,
            )

        with io.open(candidate, "r", encoding="utf-8", opener=_opener) as fh:
            return fh.read()

    if not resolved_roots:
        raise _SidecarEscapeError(f"No pinned sync roots available to verify sidecar: {candidate}")
    entry_name = candidate.name
    if not entry_name or entry_name in (".", ".."):
        raise _SidecarEscapeError(f"Invalid sidecar filename: {candidate}")
    parent_resolved = candidate.parent.resolve(strict=True)
    if _match_resolved_dir_to_pinned_root(parent_resolved, resolved_roots) is None:
        raise _SidecarEscapeError(f"Transcript sidecar parent escapes selected sync root: {candidate}")
    entry_lst = os.lstat(candidate)
    if stat.S_ISLNK(entry_lst.st_mode):
        resolved_target = candidate.resolve(strict=True)
        if not allow_external_leaf_symlink:
            resolved_target_str = str(resolved_target)
            resolved_target_ident = _file_identity(resolved_target)
            for resolved_root_str, root_ident in resolved_roots:
                if resolved_target_str == resolved_root_str or (
                    root_ident is not None and resolved_target_ident == root_ident
                ):
                    raise _SidecarEscapeError(f"Transcript sidecar symlink points to sync root directory: {candidate}")
            if _match_resolved_dir_to_pinned_root(resolved_target.parent, resolved_roots) is None:
                raise _SidecarEscapeError(f"Transcript sidecar symlink target escapes selected sync root: {candidate}")
        target_st = os.stat(resolved_target)
        if not stat.S_ISREG(target_st.st_mode):
            raise OSError(errno.EINVAL, "Transcript sidecar symlink target is not a regular file", str(candidate))
        if _stat_is_dataless(entry_lst) or _stat_is_dataless(target_st):
            raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar target is cloud-only (dataless)", str(candidate))
        open_target = resolved_target
        expected_ident = (target_st.st_dev, target_st.st_ino) if (target_st.st_dev or target_st.st_ino) else None
    else:
        if not stat.S_ISREG(entry_lst.st_mode):
            raise OSError(errno.EINVAL, "Transcript sidecar is not a regular file", str(candidate))
        if _stat_is_dataless(entry_lst):
            raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar is cloud-only (dataless)", str(candidate))
        open_target = parent_resolved / entry_name
        expected_ident = (entry_lst.st_dev, entry_lst.st_ino) if (entry_lst.st_dev or entry_lst.st_ino) else None

    with io.open(open_target, "r", encoding="utf-8") as fh:
        fd_st = os.fstat(fh.fileno())
        if not stat.S_ISREG(fd_st.st_mode):
            raise OSError(errno.EINVAL, "Transcript sidecar is not a regular file", str(candidate))
        if _stat_is_dataless(fd_st):
            raise _SidecarDatalessError(errno.EAGAIN, "Transcript sidecar is cloud-only (dataless)", str(candidate))
        if expected_ident is not None and (fd_st.st_dev or fd_st.st_ino):
            if (fd_st.st_dev, fd_st.st_ino) != expected_ident:
                raise _SidecarEscapeError(f"Transcript sidecar identity changed during open: {candidate}")
        text = fh.read()
    # Re-verify parent containment after reading on non-dir_fd platforms.
    post_parent = candidate.parent.resolve(strict=True)
    if _match_resolved_dir_to_pinned_root(post_parent, resolved_roots) is None:
        raise _SidecarEscapeError(f"Transcript sidecar parent escaped selected sync root during read: {candidate}")
    return text


def _find_matching_external_transcript(
    parent: Path,
    prefix: str,
    stats: dict[str, Any] | None = None,
    seen_stubs: set[str] | None = None,
    seen_unreadable: set[str] | None = None,
    dir_sidecar_index: dict[str, Any] | None = None,
    matched_entries: list[Path] | None = None,
    matched_stub_logicals: list[Path] | None = None,
    matched_error_paths: list[str] | None = None,
    allowed_root: Path | None = None,
    allowed_roots: list[Path] | None = None,
    resolved_allowed_roots: list[tuple[str, tuple[int, int] | None]] | None = None,
) -> tuple[str | None, Path | None, bool, bool]:
    pending_cloud = False
    unreadable_sidecar = False
    if resolved_allowed_roots is not None:
        resolved_containment_roots = list(resolved_allowed_roots)
    else:
        containment_roots: list[Path] = []
        if allowed_roots:
            containment_roots.extend(allowed_roots)
        elif allowed_root is not None:
            containment_roots.append(allowed_root)
        else:
            containment_roots.append(parent)
        resolved_containment_roots = _resolve_containment_roots(containment_roots)

    def _is_parent_within_roots() -> bool:
        if not resolved_containment_roots:
            return False
        try:
            resolved_p = parent.resolve(strict=False)
        except (OSError, ValueError, RuntimeError):
            return False
        return any(
            _is_dir_at_or_within_root(resolved_p, rr_str, rr_ident)
            for rr_str, rr_ident in resolved_containment_roots
        )

    effective_index = dir_sidecar_index
    if effective_index is None:
        if not _is_parent_within_roots():
            unreadable_sidecar = True
            if matched_error_paths is not None:
                matched_error_paths.append(str(parent))
            if stats is not None:
                _record_unreadable_file(
                    stats,
                    parent,
                    ValueError(f"Transcript sidecar parent directory escapes selected sync root: {parent}"),
                    seen_unreadable,
                )
            return None, None, False, True
        try:
            entries = os.listdir(parent)
            effective_index = _build_dir_sidecar_index(
                entries,
                case_insensitive=_is_dir_case_insensitive(parent, entries),
            )
        except OSError:
            effective_index = None

    def _lookup_sidecars(direct_bucket: str, nfc_bucket: str, *, is_stub: bool = False) -> list[Path]:
        assert effective_index is not None
        idx_ci = bool(effective_index.get("case_insensitive"))
        lookup_prefix = prefix.lower() if idx_ci else prefix
        direct = [parent / fn for fn in effective_index[direct_bucket].get(lookup_prefix, ())]
        if direct or prefix.isascii():
            return direct
        # On index miss for non-ASCII prefixes, verify filesystem-level Unicode normalization
        # equivalence (e.g. macOS APFS NFC vs NFD) via literal sibling lookup + lstat inode check
        # against NFC-matched directory entries, never conflating distinct names on Linux or
        # folding ASCII case on case-sensitive volumes.
        nfc_lookup = unicodedata.normalize("NFC", prefix)
        if idx_ci:
            nfc_lookup = nfc_lookup.lower()
        nfc_cands = effective_index.get(nfc_bucket, {}).get(nfc_lookup, ())
        if not nfc_cands:
            return []
        matched: list[Path] = []
        for fn in nfc_cands:
            cand_p = parent / fn
            if is_stub:
                logical = fn[1 : -len(".icloud")]
                m = _TRANSCRIPT_MARKER_RE.search(logical)
                suffix_part = logical[m.start() :] if (m is not None and m.start() > 0) else ".txt"
                literal_p = parent / f".{prefix}{suffix_part}.icloud"
            else:
                m = _TRANSCRIPT_MARKER_RE.search(fn)
                suffix_part = fn[m.start() :] if (m is not None and m.start() > 0) else ".txt"
                literal_p = parent / f"{prefix}{suffix_part}"
            lit_id = _lstat_identity(literal_p)
            if lit_id is not None and _lstat_identity(cand_p) == lit_id:
                matched.append(cand_p)
        return matched

    if effective_index is not None:
        candidate_groups: list[list[Path]] = [
            _lookup_sidecars("tx_tr_txt", "tx_tr_txt_nfc"),
            _lookup_sidecars("tx_tr_json", "tx_tr_json_nfc"),
            _lookup_sidecars("tx_plain_txt", "tx_plain_txt_nfc"),
        ]
    else:
        escaped = glob.escape(prefix)
        candidate_groups = [
            sorted(parent.glob(f"{escaped}.transcript-*.txt")),
            sorted(parent.glob(f"{escaped}.transcript-*.json")),
            sorted(parent.glob(f"{escaped}.txt")),
        ]
    if matched_entries is not None:
        for group_cands in candidate_groups:
            matched_entries.extend(group_cands)
    def _find_live_sidecar_stub(cand: Path) -> Path | None:
        if not _is_parent_within_roots():
            return None
        direct_stub = parent / f".{cand.name}.icloud"
        try:
            st = os.lstat(direct_stub)
            if not stat.S_ISDIR(st.st_mode):
                return direct_stub
        except OSError:
            pass
        try:
            live_entries = os.listdir(parent)
        except OSError:
            return None
        live_ci = _is_dir_case_insensitive(parent, live_entries)
        target_cmp = cand.name.lower() if live_ci else cand.name
        target_nfc = unicodedata.normalize("NFC", cand.name)
        if live_ci:
            target_nfc = target_nfc.lower()
        for entry_name in live_entries:
            if not (entry_name.startswith(".") and entry_name.lower().endswith(".icloud") and len(entry_name) > len("..icloud")):
                continue
            logical = entry_name[1 : -len(".icloud")]
            logical_cmp = logical.lower() if live_ci else logical
            logical_nfc = unicodedata.normalize("NFC", logical)
            if live_ci:
                logical_nfc = logical_nfc.lower()
            if logical_cmp == target_cmp or logical_nfc == target_nfc:
                stub_path = parent / entry_name
                try:
                    st = os.lstat(stub_path)
                    if not stat.S_ISDIR(st.st_mode):
                        return stub_path
                except OSError:
                    continue
        return None

    selected_text: str | None = None
    selected_path: Path | None = None
    for group_cands in candidate_groups:
        for candidate in group_cands:
            if not _is_symlink_target_within_roots(candidate, resolved_containment_roots):
                unreadable_sidecar = True
                if matched_error_paths is not None:
                    matched_error_paths.append(str(candidate))
                if stats is not None:
                    _record_unreadable_file(
                        stats,
                        candidate,
                        ValueError(f"Transcript sidecar symlink target escapes selected sync root: {candidate}"),
                        seen_unreadable,
                    )
                continue
            is_file, file_err = _safe_is_file(candidate)
            if file_err is not None:
                unreadable_sidecar = True
                if stats is not None:
                    _record_unreadable_file(stats, candidate, file_err, seen_unreadable)
                continue
            if not is_file:
                try:
                    lst = os.lstat(candidate)
                except OSError:
                    lst = None
                if lst is not None and stat.S_ISLNK(lst.st_mode):
                    unreadable_sidecar = True
                    if stats is not None:
                        _record_unreadable_file(
                            stats,
                            candidate,
                            FileNotFoundError(
                                errno.ENOENT,
                                "Dangling transcript sidecar symlink (target unavailable)",
                                str(candidate),
                            ),
                            seen_unreadable,
                        )
                elif lst is None:
                    # An indexed sidecar vanished after directory enumeration (e.g. iCloud evicted
                    # `clip.txt` -> `.clip.txt.icloud` mid-scan): re-probe live `.icloud` stubs
                    # or mark the scan incomplete so `check` never reports a clean inventory.
                    live_stub = _find_live_sidecar_stub(candidate)
                    if live_stub is not None:
                        pending_cloud = True
                        if matched_stub_logicals is not None:
                            matched_stub_logicals.append(candidate)
                        if stats is not None and seen_stubs is not None:
                            _record_pending_stub(stats, live_stub, seen_stubs)
                    else:
                        unreadable_sidecar = True
                        if stats is not None:
                            _record_unreadable_file(
                                stats,
                                candidate,
                                FileNotFoundError(
                                    errno.ENOENT,
                                    "Transcript sidecar disappeared during discovery",
                                    str(candidate),
                                ),
                                seen_unreadable,
                            )
                continue
            if is_dataless_file(candidate):
                pending_cloud = True
                if matched_stub_logicals is not None:
                    matched_stub_logicals.append(candidate)
                if stats is not None and seen_stubs is not None:
                    _record_pending_stub(stats, candidate, seen_stubs)
                continue
            try:
                raw = _read_contained_text_file(candidate, resolved_containment_roots).strip()
                if candidate.suffix.lower() == ".json":
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict) or not isinstance(parsed.get("text"), str):
                        unreadable_sidecar = True
                        if stats is not None:
                            _record_unreadable_file(
                                stats,
                                candidate,
                                ValueError("Transcript sidecar JSON must be an object with a string 'text' field"),
                                seen_unreadable,
                            )
                        continue
                    text = parsed["text"].strip()
                    if text and selected_text is None:
                        selected_text = text
                        selected_path = candidate
                else:
                    if not raw:
                        continue
                    if selected_text is None:
                        selected_text = raw
                        selected_path = candidate
            except _SidecarDatalessError:
                pending_cloud = True
                if matched_stub_logicals is not None:
                    matched_stub_logicals.append(candidate)
                if stats is not None and seen_stubs is not None:
                    _record_pending_stub(stats, candidate, seen_stubs)
                continue
            except _SidecarEscapeError as exc:
                unreadable_sidecar = True
                if matched_error_paths is not None:
                    matched_error_paths.append(str(candidate))
                if stats is not None:
                    _record_unreadable_file(stats, candidate, exc, seen_unreadable)
                continue
            except Exception as exc:
                if isinstance(exc, FileNotFoundError):
                    live_stub = _find_live_sidecar_stub(candidate)
                    if live_stub is not None:
                        pending_cloud = True
                        if matched_stub_logicals is not None:
                            matched_stub_logicals.append(candidate)
                        if stats is not None and seen_stubs is not None:
                            _record_pending_stub(stats, live_stub, seen_stubs)
                        continue
                unreadable_sidecar = True
                if stats is not None:
                    _record_unreadable_file(stats, candidate, exc, seen_unreadable)
                continue
    # Also detect evicted `.icloud` placeholders for matching transcript sidecars so cache
    # validation can distinguish cloud-only sidecars from intentionally removed phone text
    # and inventory checks never miss pending placeholders beside an earlier readable sidecar.
    if effective_index is not None:
        stub_groups: list[list[Path]] = [
            _lookup_sidecars("stub_tr_txt", "stub_tr_txt_nfc", is_stub=True),
            _lookup_sidecars("stub_tr_json", "stub_tr_json_nfc", is_stub=True),
            _lookup_sidecars("stub_plain_txt", "stub_plain_txt_nfc", is_stub=True),
        ]
    else:
        escaped = glob.escape(prefix)
        stub_groups = [
            sorted(parent.glob(f".{escaped}.transcript-*.txt.icloud")),
            sorted(parent.glob(f".{escaped}.transcript-*.json.icloud")),
            sorted(parent.glob(f".{escaped}.txt.icloud")),
        ]
    for stub_cands in stub_groups:
        for stub in stub_cands:
            if not _is_symlink_target_within_roots(stub, resolved_containment_roots):
                unreadable_sidecar = True
                if matched_error_paths is not None:
                    matched_error_paths.append(str(stub))
                if stats is not None:
                    _record_unreadable_file(
                        stats,
                        stub,
                        ValueError(f"Transcript sidecar stub symlink target escapes selected sync root: {stub}"),
                        seen_unreadable,
                    )
                continue
            stub_is_file, stub_err = _safe_is_file(stub)
            if stub_err is not None:
                unreadable_sidecar = True
                if matched_error_paths is not None:
                    matched_error_paths.append(str(stub))
                if stats is not None:
                    _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                continue
            if stub_is_file:
                pending_cloud = True
                if matched_stub_logicals is not None and stub.name.startswith(".") and stub.name.lower().endswith(".icloud"):
                    matched_stub_logicals.append(stub.parent / stub.name[1 : -len(".icloud")])
                if stats is not None and seen_stubs is not None:
                    _record_pending_stub(stats, stub, seen_stubs)
    if selected_text is not None and selected_path is not None:
        return selected_text, selected_path, pending_cloud, unreadable_sidecar
    return None, None, pending_cloud, unreadable_sidecar


def _find_matching_audio(
    parent: Path,
    prefix: str,
    file_name: str | None,
    stats: dict[str, Any] | None = None,
    seen_stubs: set[str] | None = None,
    seen_unreadable: set[str] | None = None,
    manifest_path: Path | None = None,
    matched_entries: list[Path] | None = None,
    dir_sidecar_index: dict[str, Any] | None = None,
    allowed_root: Path | None = None,
    allowed_roots: list[Path] | None = None,
    resolved_allowed_roots: list[tuple[str, tuple[int, int] | None]] | None = None,
    dir_sidecar_indices: dict[Path, dict[str, Any] | None] | None = None,
    dir_sidecar_indices_by_ident: dict[tuple[int, int], dict[str, Any]] | None = None,
    unreadable_audio_errors: list[dict[str, str]] | None = None,
    verified_targets: dict[Path, tuple[Path, tuple[int, int] | None]] | None = None,
) -> tuple[Path | None, list[Path], bool, bool]:
    effective_index = dir_sidecar_index
    if effective_index is None:
        try:
            entries = os.listdir(parent)
            effective_index = _build_dir_sidecar_index(
                entries,
                case_insensitive=_is_dir_case_insensitive(parent, entries),
            )
        except OSError:
            effective_index = None
    index_ci = bool(effective_index.get("case_insensitive")) if effective_index is not None else False

    if resolved_allowed_roots is not None:
        resolved_containment_roots = list(resolved_allowed_roots)
    else:
        containment_roots: list[Path] = []
        if allowed_roots:
            containment_roots.extend(allowed_roots)
        elif allowed_root is not None:
            containment_roots.append(allowed_root)
        else:
            containment_roots.append(parent)
        resolved_containment_roots = _resolve_containment_roots(containment_roots)

    def _is_symlink_target_within_containment_roots(named_entry: Path) -> bool:
        return _is_symlink_target_within_roots(named_entry, resolved_containment_roots)

    def _resolve_safe_nested_relative_path(rel_name: str) -> Path | None:
        """Resolve intermediate directory components of a nested relative `fileName` (e.g.
        `audio/clip.m4a`, `../audio/clip.m4a`, or `link/../clip.m4a`) with POSIX symlink semantics
        BEFORE applying `..`, preserve the named final entry (so a symlink like `audio/<uuid>.m4a`
        is still matched and paired as that entry), and verify BOTH the named entry and its
        symlink-resolved target stay strictly inside an enclosing selected sync root."""
        raw_parts = [p for p in rel_name.split("/") if p and p != "."]
        if not raw_parts or raw_parts[-1] == "..":
            return None
        dir_parts = raw_parts[:-1]
        final_name = raw_parts[-1]
        try:
            cur_dir = parent.resolve(strict=True)
            for idx, part in enumerate(dir_parts):
                if part == "..":
                    cur_dir = cur_dir.parent
                    continue
                nxt = cur_dir / part
                if idx + 1 < len(dir_parts) and dir_parts[idx + 1] == "..":
                    # Kernel `namei` requires every component preceding `..` to exist and
                    # resolve to a directory; never lexically erase `missing/..` or `link/..`.
                    cur_dir = nxt.resolve(strict=True)
                    if not cur_dir.is_dir():
                        return None
                else:
                    try:
                        cur_dir = nxt.resolve(strict=True)
                        if not cur_dir.is_dir():
                            return None
                    except FileNotFoundError:
                        if ".." in dir_parts[idx + 1 :]:
                            return None
                        cur_dir = (cur_dir / Path(*dir_parts[idx:])).resolve(strict=False)
                        break
            named_entry = cur_dir / final_name
            resolved_target = named_entry.resolve(strict=False)
        except (OSError, ValueError, RuntimeError):
            return None

        named_entry_str = str(named_entry)
        resolved_target_str = str(resolved_target)
        named_entry_ident = _entry_identity(named_entry)
        resolved_target_ident = _file_identity(resolved_target)
        entry_in_allowed_root = False
        target_in_allowed_root = False
        for resolved_root_str, root_ident in resolved_containment_roots:
            try:
                named_is_root = named_entry_str == resolved_root_str or (
                    root_ident is not None and named_entry_ident == root_ident
                )
                target_is_root = resolved_target_str == resolved_root_str or (
                    root_ident is not None and resolved_target_ident == root_ident
                )
                if not named_is_root and _is_dir_at_or_within_root(cur_dir, resolved_root_str, root_ident):
                    entry_in_allowed_root = True
                if not target_is_root and _is_dir_at_or_within_root(resolved_target.parent, resolved_root_str, root_ident):
                    target_in_allowed_root = True
                if entry_in_allowed_root and target_in_allowed_root:
                    return named_entry
            except (OSError, ValueError, RuntimeError):
                continue
        return None

    candidate_names: list[str] = []
    nested_resolved_paths: dict[str, Path] = {}
    pending_cloud = False
    unavailable_alt = False
    readable_candidates: list[Path] = []
    seen_cand_idents: set[tuple[int, int]] = set()
    seen_cand_paths: set[str] = set()
    seen_checked_stubs: set[str] = set()
    seen_audio_err_keys: set[tuple[str, str]] = set()

    def _record_audio_read_error(
        err_path: Path,
        exc: BaseException,
        *,
        reason_override: str | None = None,
    ) -> None:
        if unreadable_audio_errors is None:
            return
        reason = reason_override or (_classify_os_error(exc) if isinstance(exc, OSError) else "invalid_audio")
        path_str = str(err_path)
        key = (path_str, reason)
        if key in seen_audio_err_keys:
            return
        seen_audio_err_keys.add(key)
        unreadable_audio_errors.append(
            {
                "path": path_str,
                "reason": reason,
                "error": str(exc),
            }
        )

    if file_name:
        if (
            "\x00" in file_name
            or "\\" in file_name
            or file_name in (".", "..")
            or file_name.startswith("/")
            or file_name.endswith("/")
        ):
            invalid_exc = ValueError(f"Invalid manifest fileName: {file_name!r}")
            unavailable_alt = True
            _record_audio_read_error(
                manifest_path or parent,
                invalid_exc,
                reason_override="invalid_manifest_filename",
            )
            if stats is not None:
                _record_unreadable_file(
                    stats,
                    manifest_path or parent,
                    invalid_exc,
                    seen_unreadable,
                )
        elif "/" in file_name:
            # Resolve nested relative paths with real symlink semantics before `..` and verify
            # containment inside an enclosing selected sync root (rejecting escapes/loops).
            resolved_nested = _resolve_safe_nested_relative_path(file_name)
            if resolved_nested is not None:
                nested_resolved_paths[file_name] = resolved_nested
                candidate_names.append(file_name)
            else:
                invalid_nested_exc = ValueError(
                    f"Invalid manifest fileName outside sync root or symlink loop: {file_name!r}"
                )
                unavailable_alt = True
                _record_audio_read_error(
                    manifest_path or parent,
                    invalid_nested_exc,
                    reason_override="invalid_manifest_filename",
                )
                if stats is not None:
                    _record_unreadable_file(
                        stats,
                        manifest_path or parent,
                        invalid_nested_exc,
                        seen_unreadable,
                    )
        else:
            candidate_names.append(file_name)
    if effective_index is not None:
        lookup_prefix = prefix.lower() if index_ci else prefix
        enum_audio_names = list(effective_index.get("audio_by_prefix", {}).get(lookup_prefix, ()))
        if not enum_audio_names and not prefix.isascii():
            nfc_prefix = unicodedata.normalize("NFC", prefix)
            if index_ci:
                nfc_prefix = nfc_prefix.lower()
            for aname in effective_index.get("audio_by_prefix_nfc", {}).get(nfc_prefix, ()):
                a_ext = os.path.splitext(aname)[1]
                lit_id = _lstat_identity(parent / f"{prefix}{a_ext}")
                if lit_id is not None and _lstat_identity(parent / aname) == lit_id:
                    enum_audio_names.append(aname)
        # Preserve canonical audio format preference order while honoring the directory's exact
        # enumerated extension spelling (e.g. `clip.M4A` on case-sensitive volumes) and keeping
        # prefix matching case-sensitive when `not index_ci`.
        ext_order = {ext: idx for idx, ext in enumerate(_AUDIO_SUFFIXES)}
        enum_audio_names.sort(
            key=lambda n: (ext_order.get(os.path.splitext(n)[1].lower(), len(_AUDIO_SUFFIXES)), n)
        )
        for aname in enum_audio_names:
            if aname not in candidate_names:
                candidate_names.append(aname)
    for ext in _AUDIO_SUFFIXES:
        name = f"{prefix}{ext}"
        if name not in candidate_names:
            candidate_names.append(name)

    def _probe_audio_stub(stub_path: Path) -> None:
        nonlocal pending_cloud, unavailable_alt
        stub_key = os.path.normpath(str(stub_path))
        if stub_key in seen_checked_stubs:
            return
        seen_checked_stubs.add(stub_key)
        stub_is_file, stub_err = _safe_is_file(stub_path)
        if stub_err is not None:
            unavailable_alt = True
            _record_audio_read_error(stub_path, stub_err)
            if stats is not None:
                _record_unreadable_file(stats, stub_path, stub_err, seen_unreadable)
            return
        if stub_is_file:
            if stats is not None and seen_stubs is not None:
                _record_pending_stub(stats, stub_path, seen_stubs)
            pending_cloud = True
            unavailable_alt = True

    for cname in candidate_names:
        is_nested_rel = cname in nested_resolved_paths
        candidate = nested_resolved_paths[cname] if is_nested_rel else _resolve_enumerated_entry_path(parent, cname, effective_index)
        if is_nested_rel:
            evicted_parent = _inspect_evicted_ancestor_stub(candidate.parent)
            if evicted_parent is not None:
                ev_path, ev_err = evicted_parent
                if ev_err is not None:
                    unavailable_alt = True
                    _record_audio_read_error(ev_path, ev_err)
                    if stats is not None:
                        _record_unreadable_file(stats, ev_path, ev_err, seen_unreadable)
                else:
                    if stats is not None and seen_stubs is not None:
                        _record_pending_stub(stats, ev_path, seen_stubs)
                    pending_cloud = True
                    unavailable_alt = True
                continue
        # Enforce selected-root containment on EVERY candidate (same-directory `fileName`, nested
        # `fileName`, AND prefix-matched fallback alternates) BEFORE calling `stat`, `is_dataless_file`,
        # or opening/hashing the target, while preserving the original entry name for pairing.
        if not _is_symlink_target_within_containment_roots(candidate):
            if matched_entries is not None:
                matched_entries.append(candidate)
            unavailable_alt = True
            escape_exc = ValueError(f"Audio symlink target escapes selected sync root: {candidate}")
            _record_audio_read_error(
                candidate,
                escape_exc,
                reason_override="symlink_outside_sync_root",
            )
            if stats is not None:
                _record_unreadable_file(stats, candidate, escape_exc, seen_unreadable)
            continue
        is_file, file_err = _safe_is_file(candidate)
        if file_err is not None:
            unavailable_alt = True
            _record_audio_read_error(candidate, file_err)
            if stats is not None:
                _record_unreadable_file(stats, candidate, file_err, seen_unreadable)
            continue
        if is_file:
            if is_nested_rel:
                nested_idx = dir_sidecar_indices.get(candidate.parent) if dir_sidecar_indices is not None else None
                if nested_idx is None and dir_sidecar_indices_by_ident is not None:
                    cand_parent_ident = _file_identity(candidate.parent)
                    if cand_parent_ident is not None:
                        nested_idx = dir_sidecar_indices_by_ident.get(cand_parent_ident)
                resolved_candidate = _resolve_enumerated_entry_path(candidate.parent, candidate.name, nested_idx)
            else:
                resolved_candidate = candidate
            if not _is_symlink_target_within_containment_roots(resolved_candidate):
                if matched_entries is not None:
                    matched_entries.append(resolved_candidate)
                unavailable_alt = True
                escape_exc = ValueError(f"Audio symlink target escapes selected sync root: {resolved_candidate}")
                _record_audio_read_error(
                    resolved_candidate,
                    escape_exc,
                    reason_override="symlink_outside_sync_root",
                )
                if stats is not None:
                    _record_unreadable_file(stats, resolved_candidate, escape_exc, seen_unreadable)
                continue
            if is_dataless_file(resolved_candidate):
                if stats is not None and seen_stubs is not None:
                    _record_pending_stub(stats, resolved_candidate, seen_stubs)
                pending_cloud = True
                unavailable_alt = True
                continue
            read_err = _check_file_readable(resolved_candidate)
            if read_err is not None:
                unavailable_alt = True
                _record_audio_read_error(resolved_candidate, read_err)
                if stats is not None:
                    _record_unreadable_file(stats, resolved_candidate, read_err, seen_unreadable)
                continue
            # Record every matched directory entry using its enumerated entry spelling (so APFS
            # NFC/NFD aliases match the walked entry while distinct hard links stay separate),
            # and bind the verified resolved target + `(st_dev, st_ino)` identity for later reads.
            if matched_entries is not None:
                matched_entries.append(resolved_candidate)
            cand_ident = _file_identity(resolved_candidate)
            try:
                cand_resolved_target = resolved_candidate.resolve(strict=False)
            except (OSError, ValueError, RuntimeError):
                cand_resolved_target = resolved_candidate
            cand_norm = _normalize_resolved_path(resolved_candidate) or os.path.normpath(str(resolved_candidate))
            if (cand_ident is not None and cand_ident in seen_cand_idents) or cand_norm in seen_cand_paths:
                continue
            if cand_ident is not None:
                seen_cand_idents.add(cand_ident)
            seen_cand_paths.add(cand_norm)
            if verified_targets is not None:
                verified_targets[resolved_candidate] = (cand_resolved_target, cand_ident)
            readable_candidates.append(resolved_candidate)
            continue
        probe_parent = candidate.parent if is_nested_rel else parent
        probe_name = candidate.name if is_nested_rel else cname
        if is_nested_rel:
            probe_index = None
            cand_parent_ident: tuple[int, int] | None = None
            has_cached_parent = dir_sidecar_indices is not None and probe_parent in dir_sidecar_indices
            if has_cached_parent:
                probe_index = dir_sidecar_indices[probe_parent]
            else:
                if dir_sidecar_indices_by_ident is not None:
                    cand_parent_ident = _file_identity(probe_parent)
                    if cand_parent_ident is not None and cand_parent_ident in dir_sidecar_indices_by_ident:
                        probe_index = dir_sidecar_indices_by_ident[cand_parent_ident]
                        if dir_sidecar_indices is not None:
                            dir_sidecar_indices[probe_parent] = probe_index
                        has_cached_parent = True
                if not has_cached_parent:
                    try:
                        nested_entries = os.listdir(probe_parent)
                        probe_index = _build_dir_sidecar_index(
                            nested_entries,
                            case_insensitive=_is_dir_case_insensitive(probe_parent, nested_entries),
                        )
                    except OSError:
                        probe_index = None
                    if dir_sidecar_indices is not None:
                        dir_sidecar_indices[probe_parent] = probe_index
                    if dir_sidecar_indices_by_ident is not None and probe_index is not None:
                        if cand_parent_ident is None:
                            cand_parent_ident = _file_identity(probe_parent)
                        if cand_parent_ident is not None:
                            dir_sidecar_indices_by_ident[cand_parent_ident] = probe_index
        else:
            probe_index = effective_index
        if probe_index is not None:
            probe_ci = bool(probe_index.get("case_insensitive"))
            lookup_cname = probe_name.lower() if probe_ci else probe_name
            stub_cands = list(probe_index.get("stub_audio_by_logical", {}).get(lookup_cname, ()))
            if not stub_cands and not probe_name.isascii():
                nfc_cname = unicodedata.normalize("NFC", probe_name)
                if probe_ci:
                    nfc_cname = nfc_cname.lower()
                nfc_stub_cands = probe_index.get("stub_audio_by_logical_nfc", {}).get(nfc_cname, ())
                if nfc_stub_cands:
                    lit_stub_id = _lstat_identity(probe_parent / f".{probe_name}.icloud")
                    if lit_stub_id is not None:
                        for sname in nfc_stub_cands:
                            if _lstat_identity(probe_parent / sname) == lit_stub_id:
                                stub_cands.append(sname)
            for sname in stub_cands:
                _probe_audio_stub(probe_parent / sname)
        else:
            _probe_audio_stub(probe_parent / f".{probe_name}.icloud")
    if effective_index is not None:
        lookup_prefix = prefix.lower() if index_ci else prefix
        prefix_stub_cands = list(effective_index.get("stub_audio_by_prefix", {}).get(lookup_prefix, ()))
        if not prefix_stub_cands and not prefix.isascii():
            nfc_prefix = unicodedata.normalize("NFC", prefix)
            if index_ci:
                nfc_prefix = nfc_prefix.lower()
            nfc_pref_stubs = effective_index.get("stub_audio_by_prefix_nfc", {}).get(nfc_prefix, ())
            for sname in nfc_pref_stubs:
                logical_ext = os.path.splitext(sname[1 : -len(".icloud")])[1]
                lit_stub_id = _lstat_identity(parent / f".{prefix}{logical_ext}.icloud")
                if lit_stub_id is not None and _lstat_identity(parent / sname) == lit_stub_id:
                    prefix_stub_cands.append(sname)
        for sname in prefix_stub_cands:
            _probe_audio_stub(parent / sname)
    if readable_candidates:
        return readable_candidates[0], readable_candidates[1:], False, unavailable_alt
    return None, [], pending_cloud, unavailable_alt


def _inspect_broken_path_component(path: Path) -> tuple[str, Path, str] | None:
    """Return `(kind, broken_path, message)` if `path` or any ancestor component is a dangling
    symlink, non-directory blocking traversal, or inaccessible (`EACCES`/`ELOOP`/etc.).
    Returns `None` if `path` is a valid directory or cleanly absent (`ENOENT`)."""
    expanded = path.expanduser()
    parts = expanded.parts
    if not parts:
        return None
    cur = Path(parts[0])
    for idx in range(len(parts)):
        if idx > 0:
            cur = cur / parts[idx]
        try:
            lst = os.lstat(cur)
        except FileNotFoundError:
            return None
        except NotADirectoryError as exc:
            return ("not_a_directory", cur, f"Path component is not a directory: {cur} ({exc})")
        except OSError as exc:
            return (_classify_os_error(exc), cur, str(exc))
        if stat.S_ISLNK(lst.st_mode):
            target_is_dir, target_err = _safe_is_dir(cur)
            if target_err is not None:
                return (_classify_os_error(target_err), cur, str(target_err))
            if not target_is_dir:
                target_is_file, _ = _safe_is_file(cur)
                if target_is_file:
                    return (
                        "not_a_directory",
                        cur,
                        f"Symlink path component resolves to a non-directory: {cur}",
                    )
                return (
                    "dangling_symlink",
                    cur,
                    f"Dangling directory symlink (target unavailable): {cur}",
                )
        elif not stat.S_ISDIR(lst.st_mode):
            return (
                "not_a_directory",
                cur,
                f"Path component exists but is not a directory: {cur}",
            )
    return None


def _inspect_evicted_ancestor_stub(path: Path) -> tuple[Path, OSError | None] | None:
    """Walk `path` from its root and check if any existing ancestor is dataless (`SF_DATALESS`)
    or if the first missing component has an Apple iCloud `.Name.icloud` placeholder (e.g.
    `.Documents.icloud` or `.Recordings.icloud`). Returns `(stub_path, error)` or `None`."""
    expanded = path.expanduser()
    parts = expanded.parts
    if not parts:
        return None
    cur = Path(parts[0])
    for idx in range(len(parts)):
        if idx > 0:
            cur = cur / parts[idx]
        try:
            os.lstat(cur)
        except FileNotFoundError:
            stub = _icloud_stub_for(cur)
            stub_is_file, stub_file_err = _safe_is_file(stub)
            stub_is_dir, stub_dir_err = _safe_is_dir(stub)
            if stub_file_err is not None or stub_dir_err is not None:
                return stub, (stub_file_err or stub_dir_err)
            if stub_is_file or stub_is_dir:
                return stub, None
            return None
        except OSError:
            return None
        if is_dataless_file(cur):
            return cur, None
    return None


def _absolute_path_preserving_symlinks(path: Path) -> str:
    """Anchor `path` to the current working directory without dereferencing symlinks."""
    expanded = path.expanduser()
    raw = str(expanded)
    if os.path.isabs(raw):
        return raw
    if ".." in expanded.parts:
        return os.path.join(os.getcwd(), raw)
    return os.path.abspath(raw)


def discover_groups(
    directories: list[Path],
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> tuple[list[RecordingGroup], dict[str, Any]]:
    """Scan one or more sync directories read-only, deduplicate by (id, sha256), and group sessions."""
    restricted_ids: set[str] = set()
    by_key: dict[tuple[str, str], SegmentRecord] = {}
    hashless_by_id: dict[str, list[tuple[tuple[str, str], SegmentRecord]]] = {}
    disc_fp_cache: dict[tuple[str, str], str | None] = fingerprint_cache if fingerprint_cache is not None else {}
    seen_manifest_entries: set[str] = set()
    seen_audio_candidate_entries: set[str] = set()
    seen_transcript_candidate_entries: set[str] = set()
    seen_stubs: set[str] = set()
    seen_unreadable: set[str] = set()
    seen_dangling_dir_symlinks: set[str] = set()
    seen_skipped_dir_symlinks: set[str] = set()
    skipped_dir_symlinks: list[Path] = []
    walked_dir_identities: set[tuple[int, int]] = set()
    walked_dir_paths: set[str] = set()
    dir_case_insensitive_cache: dict[Path, bool] = {}
    dir_sidecar_indices: dict[Path, dict[str, Any] | None] = {}
    dir_sidecar_indices_by_ident: dict[tuple[int, int], dict[str, Any]] = {}
    roots_with_usable_recordings: set[str] = set()
    roots_with_read_errors: set[str] = set()
    roots_with_pending_sync_orphans: set[str] = set()
    roots_with_cloud_stubs: set[str] = set()
    matched_audio_paths: set[str] = set()
    matched_audio_entry_keys: set[str] = set()
    matched_transcript_entry_keys: set[str] = set()
    matched_pending_tx_stub_paths: set[str] = set()
    matched_manifest_prefixes: set[tuple[str, str]] = set()
    matched_manifest_prefix_idents: set[tuple[tuple[int, int], str]] = set()
    candidate_audio_files: list[Path] = []
    candidate_transcript_files: list[tuple[Path, str]] = []
    pending_audio_stubs: list[Path] = []
    pending_transcript_stubs: list[tuple[Path, str]] = []
    pending_manifest_stubs: list[tuple[Path, str]] = []

    def _track_pending_artifact_stub(logical_path: Path) -> None:
        if logical_path.suffix.lower() in _AUDIO_SUFFIXES:
            pending_audio_stubs.append(logical_path)
            return
        stub_tx_prefix = _extract_recording_transcript_sidecar_prefix(logical_path)
        if stub_tx_prefix is not None:
            pending_transcript_stubs.append((logical_path, stub_tx_prefix))
            return
        stub_mf_prefix = _extract_recording_manifest_prefix(logical_path)
        if stub_mf_prefix is not None:
            pending_manifest_stubs.append((logical_path, stub_mf_prefix))
    def _record_scan_time_root(root_path_str: str) -> None:
        if root_path_str and root_path_str not in stats["scan_time_roots"]:
            stats["scan_time_roots"].append(root_path_str)

    def _record_scanned_dir(expanded_dir: Path, *, resolved_override: str | None = None) -> str:
        resolved_dir = resolved_override or _normalize_resolved_path(expanded_dir) or os.path.abspath(str(expanded_dir))
        if resolved_dir not in stats["scanned_dirs"]:
            stats["scanned_dirs"].append(resolved_dir)
        req_str = str(expanded_dir)
        if req_str != resolved_dir and req_str not in stats["requested_dirs"]:
            stats["requested_dirs"].append(req_str)
        _record_scan_time_root(resolved_dir)
        return resolved_dir

    stats: dict[str, Any] = {
        "scanned_dirs": [],
        "requested_dirs": [],
        "scan_time_roots": [],
        "unavailable_roots": [],
        "walked_roots": [],
        "walked_root_identities": [],
        "empty_roots": [],
        "cloud_only_roots": [],
        "unreadable_only_roots": [],
        "pending_sync_only_roots": [],
        "_pending_stub_paths": [],
        "incomplete_paths": [],
        "_incomplete_paths_set": set(),
        "entry_only_incomplete_paths": [],
        "_entry_only_incomplete_set": set(),
        "unpaired_recording_prefixes": [],
        "_unpaired_prefixes_set": set(),
        "missing_dirs": [],
        "unreadable_dirs": [],
        "unreadable_files": [],
        "unpaired_audio_files": [],
        "unpaired_transcript_files": [],
        "json_manifests_seen": 0,
        "zip_packets_seen": 0,
        "duplicates_merged": 0,
        "icloud_pending_download_stubs": 0,
        "icloud_pending_stub_samples": [],
    }

    # Capture ONE scan-time snapshot (resolved path + `(st_dev, st_ino)` identity together) per
    # requested root BEFORE walking so both `resolved_valid_selected_roots` (for cross-root
    # relative `fileName` containment, e.g. `../audio/clip.m4a` under `--dir /sync/manifests --dir /sync`)
    # and the per-root `os.walk(walk_start)` operate on the exact same pinned resolved targets.
    # A mid-scan mount replacement or symlink swap therefore can never be accepted as the pinned root.
    root_snapshots: list[tuple[Path, str, bool, OSError | None, str | None, tuple[int, int] | None, bool]] = []
    valid_selected_roots: list[Path] = []
    resolved_valid_selected_roots: list[tuple[str, tuple[int, int] | None]] = []
    scan_root_ident_by_path: dict[str, tuple[int, int] | None] = {}
    seen_valid_roots: set[str] = set()
    root_aliases_by_resolved: dict[str, list[Path]] = {}
    for raw_r in directories:
        exp_r = raw_r.expanduser()
        anchored_r = _absolute_path_preserving_symlinks(exp_r)
        r_is_dir, r_dir_err, r_ident = _safe_stat_dir_identity(exp_r)
        r_resolved: str | None = None
        r_dataless = False
        if r_dir_err is None and r_is_dir:
            r_resolved = _normalize_resolved_path(exp_r) or anchored_r
            if r_resolved != str(exp_r):
                res_is_dir, res_dir_err, res_ident = _safe_stat_dir_identity(Path(r_resolved))
                if res_dir_err is not None:
                    r_is_dir, r_dir_err = False, res_dir_err
                elif not res_is_dir:
                    r_is_dir, r_dir_err = False, OSError(
                        errno.ENOTDIR, f"Sync root changed during snapshot: {exp_r}"
                    )
                elif r_ident is not None and res_ident is not None and res_ident != r_ident:
                    r_is_dir, r_dir_err = False, OSError(
                        errno.ESTALE, f"Sync root identity changed during snapshot: {exp_r}"
                    )
                else:
                    r_ident = res_ident if res_ident is not None else r_ident
        if r_dir_err is None and r_is_dir and r_resolved is not None:
            r_dataless = is_dataless_file(Path(r_resolved)) or (
                r_resolved != str(exp_r) and is_dataless_file(exp_r)
            )
            if not r_dataless:
                if r_resolved in seen_valid_roots:
                    prev_ident = scan_root_ident_by_path.get(r_resolved)
                    if prev_ident is not None and r_ident is not None and prev_ident != r_ident:
                        r_is_dir = False
                        r_dir_err = OSError(
                            errno.ESTALE, f"Sync root identity changed during snapshot: {exp_r}"
                        )
                    else:
                        root_aliases_by_resolved.setdefault(r_resolved, []).append(exp_r)
                else:
                    seen_valid_roots.add(r_resolved)
                    root_aliases_by_resolved.setdefault(r_resolved, []).append(exp_r)
                    valid_selected_roots.append(Path(r_resolved))
                    resolved_valid_selected_roots.append((r_resolved, r_ident))
                    scan_root_ident_by_path[r_resolved] = r_ident
        root_snapshots.append((exp_r, anchored_r, r_is_dir, r_dir_err, r_resolved, r_ident, r_dataless))

    for expanded, anchored_root, is_dir, dir_err, root_resolved_at_scan, root_ident_at_scan, root_is_dataless in root_snapshots:
        if dir_err is not None:
            _record_incomplete_path(stats, expanded)
            _record_scan_time_root(anchored_root)
            unavail_entry = {
                "path": anchored_root,
                "kind": _classify_os_error(dir_err),
                "error": str(dir_err),
            }
            stats["unreadable_dirs"].append(unavail_entry)
            stats["unavailable_roots"].append(unavail_entry)
            continue
        if not is_dir:
            broken = _inspect_broken_path_component(expanded)
            if broken is not None:
                b_kind, b_path, b_msg = broken
                _record_incomplete_path(stats, expanded)
                _record_scan_time_root(anchored_root)
                unavail_entry = {
                    "path": anchored_root,
                    "kind": b_kind,
                    "error": b_msg if b_path == expanded else f"{b_msg} (while accessing {expanded})",
                }
                stats["unreadable_dirs"].append(unavail_entry)
                stats["unavailable_roots"].append(unavail_entry)
                continue
            evicted_stub = _inspect_evicted_ancestor_stub(expanded)
            if evicted_stub is not None:
                stub_path, stub_err = evicted_stub
                if stub_err is not None:
                    _record_incomplete_path(stats, stub_path)
                    _record_scan_time_root(anchored_root)
                    unavail_entry = {
                        "path": str(stub_path),
                        "kind": _classify_os_error(stub_err),
                        "error": str(stub_err),
                    }
                    stats["unreadable_dirs"].append(unavail_entry)
                    stats["unavailable_roots"].append(unavail_entry)
                    continue
                _record_scanned_dir(expanded)
                _record_pending_stub(stats, stub_path, seen_stubs)
                stats["unavailable_roots"].append(
                    {
                        "path": anchored_root,
                        "kind": "evicted_cloud_root",
                        "stub_path": str(stub_path),
                        "error": f"Sync root is cloud-only / not downloaded locally ({stub_path})",
                    }
                )
                continue
            _record_incomplete_path(stats, expanded)
            _record_scan_time_root(anchored_root)
            stats["missing_dirs"].append(str(expanded))
            stats["unavailable_roots"].append(
                {
                    "path": anchored_root,
                    "kind": "missing",
                    "error": f"Directory not found: {expanded}",
                }
            )
            continue
        if root_is_dataless:
            _record_scanned_dir(expanded, resolved_override=root_resolved_at_scan)
            _record_pending_stub(stats, expanded, seen_stubs)
            stats["unavailable_roots"].append(
                {
                    "path": anchored_root,
                    "kind": "evicted_cloud_root",
                    "stub_path": str(expanded),
                    "error": f"Sync root is cloud-only / dataless ({expanded})",
                }
            )
            continue

        assert root_resolved_at_scan is not None
        walk_start = Path(root_resolved_at_scan)
        pinned_root_ident = root_ident_at_scan
        discovered_paths: list[Path] = []
        walk_root_denied = False
        walk_root_denied_entry: dict[str, str] | None = None
        root_saw_usable_recording = False
        root_saw_read_error = False
        root_saw_cloud_stub = False

        def _on_walk_error(exc: OSError) -> None:
            nonlocal walk_root_denied, walk_root_denied_entry, root_saw_read_error
            err_path = getattr(exc, "filename", None) or str(walk_start)
            _record_incomplete_path(stats, err_path)
            err_entry = {
                "path": str(err_path),
                "kind": _classify_os_error(exc),
                "error": str(exc),
            }
            stats["unreadable_dirs"].append(err_entry)
            if str(err_path) in (str(walk_start), str(expanded)):
                walk_root_denied = True
                walk_root_denied_entry = err_entry
            else:
                root_saw_read_error = True

        # Verify the pinned root's live binding still matches its snapshot immediately before
        # walking so a replacement mount or symlink swap between snapshot and walk is rejected.
        pre_walk_stale_err: OSError | None = None
        pre_walk_dataless = False
        try:
            pre_lst = os.lstat(walk_start)
            if stat.S_ISLNK(pre_lst.st_mode):
                pre_walk_stale_err = OSError(
                    errno.ESTALE,
                    f"Sync root was replaced by a symlink before walk: {walk_start}",
                    str(walk_start),
                )
            elif not stat.S_ISDIR(pre_lst.st_mode):
                pre_walk_stale_err = OSError(
                    errno.ENOTDIR,
                    f"Sync root is no longer a directory before walk: {walk_start}",
                    str(walk_start),
                )
            elif _stat_is_dataless(pre_lst) or is_dataless_file(walk_start):
                pre_walk_dataless = True
            else:
                pre_ident = (
                    (int(pre_lst.st_dev), int(pre_lst.st_ino)) if int(pre_lst.st_ino) != 0 else None
                )
                if pinned_root_ident is not None and pre_ident != pinned_root_ident:
                    pre_walk_stale_err = OSError(
                        errno.ESTALE,
                        f"Sync root identity changed before walk: {walk_start}",
                        str(walk_start),
                    )
                elif pinned_root_ident is None:
                    live_res = _normalize_resolved_path(walk_start)
                    if live_res and live_res != root_resolved_at_scan:
                        pre_walk_stale_err = OSError(
                            errno.ESTALE,
                            f"Sync root target changed before walk: {walk_start}",
                            str(walk_start),
                        )
        except OSError as exc:
            pre_walk_stale_err = exc

        if pre_walk_dataless:
            _record_scanned_dir(expanded, resolved_override=root_resolved_at_scan)
            _record_pending_stub(stats, expanded, seen_stubs)
            stats["unavailable_roots"].append(
                {
                    "path": anchored_root,
                    "kind": "evicted_cloud_root",
                    "stub_path": str(expanded),
                    "error": f"Sync root is cloud-only / dataless ({expanded})",
                }
            )
            continue
        if pre_walk_stale_err is not None:
            _on_walk_error(pre_walk_stale_err)
            _record_scan_time_root(root_resolved_at_scan)
            if walk_root_denied_entry is not None:
                stats["unavailable_roots"].append(walk_root_denied_entry)
            continue

        for dirpath, dirnames, filenames in os.walk(walk_start, onerror=_on_walk_error):
            parent_dir = Path(dirpath)
            parent_ident = _file_identity(parent_dir)
            if parent_dir == walk_start and pinned_root_ident is not None and parent_ident != pinned_root_ident:
                _on_walk_error(
                    OSError(
                        errno.ESTALE,
                        f"Sync root identity changed during walk startup: {walk_start}",
                        str(walk_start),
                    )
                )
                discovered_paths.clear()
                dirnames[:] = []
                break
            if parent_ident is not None:
                walked_dir_identities.add(parent_ident)
            parent_norm = _normalize_resolved_path(parent_dir)
            if parent_norm:
                walked_dir_paths.add(parent_norm)
            dir_ci = _is_dir_case_insensitive(parent_dir, filenames + dirnames)
            dir_case_insensitive_cache[parent_dir] = dir_ci
            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                child = parent_dir / dname
                if dname.startswith(".") and dname.lower().endswith(".icloud"):
                    _record_pending_stub(stats, child, seen_stubs, case_insensitive=dir_ci)
                    root_saw_cloud_stub = True
                    continue
                if is_dataless_file(child):
                    _record_pending_stub(stats, child, seen_stubs, case_insensitive=dir_ci)
                    root_saw_cloud_stub = True
                    continue
                try:
                    child_lst = os.lstat(child)
                except OSError as exc:
                    _record_incomplete_path(stats, child)
                    stats["unreadable_dirs"].append(
                        {
                            "path": str(child),
                            "kind": _classify_os_error(exc),
                            "error": str(exc),
                        }
                    )
                    root_saw_read_error = True
                    continue
                if stat.S_ISLNK(child_lst.st_mode):
                    # Defer skipped-symlink classification until all selected roots have been
                    # walked so links pointing at an already-walked directory (e.g. `latest -> 2026-12-02`)
                    # are not falsely reported unreadable, marked incomplete, or treated as evidence
                    # of recordings when the target directory is empty.
                    link_key = _dir_entry_dedup_key(child, case_insensitive=dir_ci)
                    if link_key not in seen_skipped_dir_symlinks:
                        seen_skipped_dir_symlinks.add(link_key)
                        skipped_dir_symlinks.append(child)
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs
            built_dir_idx = _build_dir_sidecar_index(
                filenames,
                case_insensitive=dir_ci,
            )
            dir_sidecar_indices[parent_dir] = built_dir_idx
            if parent_ident is not None:
                dir_sidecar_indices_by_ident[parent_ident] = built_dir_idx
            for fname in sorted(filenames):
                discovered_paths.append(parent_dir / fname)

        if walk_root_denied and not discovered_paths:
            _record_scan_time_root(root_resolved_at_scan)
            if walk_root_denied_entry is not None:
                stats["unavailable_roots"].append(walk_root_denied_entry)
            continue
        norm_root = _record_scanned_dir(expanded, resolved_override=root_resolved_at_scan)
        if not walk_root_denied:
            if norm_root and norm_root not in stats["walked_roots"]:
                stats["walked_roots"].append(norm_root)
                pinned_ident = pinned_root_ident
                if pinned_ident is None:
                    pinned_ident = scan_root_ident_by_path.get(root_resolved_at_scan)
                if pinned_ident is None:
                    pinned_ident = scan_root_ident_by_path.get(norm_root)
                stats["walked_root_identities"].append((root_resolved_at_scan, pinned_ident))

        queued_discovery_paths: set[str] = {str(p) for p in discovered_paths}
        before_root_unreadable = len(stats["unreadable_files"])
        before_root_unreadable_dirs = len(stats["unreadable_dirs"])
        disc_idx = 0
        while disc_idx < len(discovered_paths):
            path = discovered_paths[disc_idx]
            disc_idx += 1
            if path.name.startswith("."):
                if path.name.lower().endswith(".icloud"):
                    logical_name = path.name[1 : -len(".icloud")]
                    if not logical_name or logical_name.lower().endswith(".rfa-transcript.json"):
                        continue
                    is_known_artifact_stub = _is_potential_recording_artifact_name(
                        path.name, is_icloud_stub=True
                    )
                    parent_ci = dir_case_insensitive_cache.get(path.parent)
                    # Never follow or open an `.icloud` placeholder symlink whose target escapes
                    # the selected sync roots (e.g. a symlinked `.Meetings.v2.icloud` pointing at
                    # an external file before plist classification).
                    if not _is_symlink_target_within_roots(path, resolved_valid_selected_roots):
                        if is_known_artifact_stub or not _is_known_non_recording_stub_name(logical_name):
                            _record_unreadable_file(
                                stats,
                                path,
                                ValueError(f"iCloud placeholder symlink target escapes selected sync root: {path}"),
                                seen_unreadable,
                            )
                            root_saw_read_error = True
                        continue
                    is_file, file_err = _safe_is_file(path)
                    stub_vanished = False
                    if file_err is not None:
                        if is_known_artifact_stub or not _is_known_non_recording_stub_name(logical_name):
                            _record_unreadable_file(stats, path, file_err, seen_unreadable)
                            root_saw_read_error = True
                    elif is_file:
                        should_track_stub = is_known_artifact_stub
                        if not should_track_stub:
                            if is_dataless_file(path):
                                # Never open a dataless `.icloud` placeholder (doing so can trigger
                                # a provider download or block an offline `check`). Classify known
                                # non-recording suffixes by name only and treat unrecognized names
                                # (e.g. `.Meetings.v2.icloud`) conservatively as pending stubs.
                                should_track_stub = not _is_known_non_recording_stub_name(logical_name)
                            else:
                                # Dotted placeholder names such as `.Meetings.v2.icloud` may represent an
                                # evicted recording directory rather than a regular non-recording file.
                                # Inspect plist metadata when materialized, and treat unrecognized dotted
                                # names conservatively as unresolved stubs so `check` never drops a folder.
                                stub_kind, stub_read_err = _classify_icloud_stub(
                                    path,
                                    resolved_roots=resolved_valid_selected_roots,
                                )
                                if stub_read_err is not None:
                                    if isinstance(stub_read_err, (FileNotFoundError, NotADirectoryError)):
                                        stub_vanished = True
                                    else:
                                        _record_unreadable_file(stats, path, stub_read_err, seen_unreadable)
                                        root_saw_read_error = True
                                        continue
                                elif stub_kind == "directory":
                                    should_track_stub = True
                                elif stub_kind == "regular_file":
                                    should_track_stub = False
                                else:
                                    should_track_stub = not _is_known_non_recording_stub_name(logical_name)
                        if should_track_stub and not stub_vanished:
                            _record_pending_stub(stats, path, seen_stubs, case_insensitive=parent_ci)
                            stub_logical = path.parent / logical_name
                            _track_pending_artifact_stub(stub_logical)
                            root_saw_cloud_stub = True
                    else:
                        stub_vanished = True

                    if stub_vanished:
                        # Placeholder disappeared between `os.walk` listing and `stat`/`open` — most
                        # commonly because iCloud materialized the logical file or directory
                        # mid-scan. Process a newly materialized file, or mark the scan incomplete
                        # if a directory materialized or an expected placeholder vanished.
                        try:
                            plst = os.lstat(path)
                        except OSError:
                            plst = None
                        if plst is not None and stat.S_ISLNK(plst.st_mode):
                            if is_known_artifact_stub or not _is_known_non_recording_stub_name(logical_name):
                                _record_unreadable_file(
                                    stats,
                                    path,
                                    FileNotFoundError(
                                        errno.ENOENT,
                                        "Dangling iCloud placeholder symlink (target unavailable)",
                                        str(path),
                                    ),
                                    seen_unreadable,
                                )
                                root_saw_read_error = True
                            continue
                        logical_path = path.parent / logical_name
                        if not _is_symlink_target_within_roots(logical_path, resolved_valid_selected_roots):
                            if is_known_artifact_stub or not _is_known_non_recording_stub_name(logical_name):
                                _record_unreadable_file(
                                    stats,
                                    logical_path,
                                    ValueError(
                                        f"Materialized placeholder symlink target escapes selected sync root: {logical_path}"
                                    ),
                                    seen_unreadable,
                                )
                                root_saw_read_error = True
                            continue
                        l_is_file, l_file_err = _safe_is_file(logical_path)
                        if l_file_err is not None:
                            if is_known_artifact_stub or not _is_known_non_recording_stub_name(logical_name):
                                _record_unreadable_file(stats, logical_path, l_file_err, seen_unreadable)
                        elif l_is_file:
                            l_lower = logical_path.name.lower()
                            is_artifact = _is_potential_recording_artifact_name(logical_path.name)
                            if is_artifact or l_lower.endswith(".txt"):
                                # Incrementally update the cached directory sidecar index in O(1)
                                # (avoiding an O(N) `os.listdir` rebuild for every materialized file)
                                # so newly materialized sidecars (including plain `<prefix>.txt` phone
                                # transcripts in custom folders) and audio are immediately visible.
                                existing_idx = dir_sidecar_indices.get(path.parent)
                                if existing_idx is not None:
                                    _add_entry_to_dir_sidecar_index(existing_idx, logical_path.name)
                                    _remove_entry_from_dir_sidecar_index(existing_idx, path.name)
                                if is_artifact:
                                    l_str = str(logical_path)
                                    if l_str not in queued_discovery_paths:
                                        queued_discovery_paths.add(l_str)
                                        discovered_paths.append(logical_path)
                        else:
                            l_is_dir, l_dir_err = _safe_is_dir(logical_path)
                            if l_dir_err is not None:
                                _record_incomplete_path(stats, logical_path)
                                stats["unreadable_dirs"].append(
                                    {
                                        "path": str(logical_path),
                                        "kind": _classify_os_error(l_dir_err),
                                        "error": str(l_dir_err),
                                    }
                                )
                            elif l_is_dir:
                                dir_ident = _file_identity(logical_path)
                                dir_norm = _normalize_resolved_path(logical_path)
                                already_walked = (
                                    (dir_ident is not None and dir_ident in walked_dir_identities)
                                    or (dir_norm is not None and dir_norm in walked_dir_paths)
                                )
                                if not already_walked:
                                    _record_incomplete_path(stats, logical_path)
                                    stats["unreadable_dirs"].append(
                                        {
                                            "path": str(logical_path),
                                            "kind": "materialized_during_scan",
                                            "error": (
                                                "Directory materialized from iCloud placeholder during "
                                                f"discovery scan; re-run check: {logical_path}"
                                            ),
                                        }
                                    )
                            elif is_known_artifact_stub or not _is_known_non_recording_stub_name(logical_name):
                                _record_unreadable_file(
                                    stats,
                                    path,
                                    FileNotFoundError(
                                        errno.ENOENT,
                                        "iCloud placeholder disappeared during discovery scan",
                                        str(path),
                                    ),
                                    seen_unreadable,
                                )
                continue
            if not _is_potential_recording_artifact_name(path.name):
                # `os.walk` reports dangling or looping symlinks (including disconnected custom
                # directory links such as `Interviews -> /Volumes/Recorder/Interviews` as well as
                # date folders like `2026-12-02 -> /Volumes/OfflineDrive/2026-12-02`) in `filenames`,
                # not `dirnames`. Detect ANY unresolved symlink whose target type is unknown before
                # filtering by artifact suffix so `check` never reports a complete inventory that
                # silently omits a disconnected folder.
                is_expected_dir_name = bool(_DATE_DIR_RE.match(path.name) or path.name == "Recordings")
                try:
                    dlst = os.lstat(path)
                except (FileNotFoundError, NotADirectoryError):
                    if is_expected_dir_name:
                        stub = _icloud_stub_for(path)
                        stub_is_file, stub_err = _safe_is_file(stub)
                        if stub_err is not None:
                            _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                        elif stub_is_file:
                            _record_pending_stub(stats, stub, seen_stubs)
                except OSError as exc:
                    if is_expected_dir_name or not _is_known_non_recording_stub_name(path.name):
                        dkey = _dir_entry_dedup_key(path, case_insensitive=dir_case_insensitive_cache.get(path.parent))
                        if dkey not in seen_dangling_dir_symlinks:
                            seen_dangling_dir_symlinks.add(dkey)
                            _record_incomplete_path(stats, path)
                            stats["unreadable_dirs"].append(
                                {
                                    "path": str(path),
                                    "kind": _classify_os_error(exc),
                                    "error": str(exc),
                                }
                            )
                else:
                    if stat.S_ISLNK(dlst.st_mode):
                        is_d, d_err = _safe_is_dir(path)
                        is_f, f_err = _safe_is_file(path)
                        if d_err is not None or f_err is not None:
                            err = d_err or f_err
                            assert err is not None
                            dkey = _dir_entry_dedup_key(path, case_insensitive=dir_case_insensitive_cache.get(path.parent))
                            if dkey not in seen_dangling_dir_symlinks:
                                seen_dangling_dir_symlinks.add(dkey)
                                _record_incomplete_path(stats, path)
                                stats["unreadable_dirs"].append(
                                    {
                                        "path": str(path),
                                        "kind": _classify_os_error(err),
                                        "error": str(err),
                                    }
                                )
                        elif is_d:
                            dkey = _dir_entry_dedup_key(path, case_insensitive=dir_case_insensitive_cache.get(path.parent))
                            if dkey not in seen_dangling_dir_symlinks:
                                seen_dangling_dir_symlinks.add(dkey)
                                _record_incomplete_path(stats, path)
                                stats["unreadable_dirs"].append(
                                    {
                                        "path": str(path),
                                        "kind": "symlink_skipped",
                                        "error": f"Skipped symlinked directory during discovery: {path}",
                                    }
                                )
                        elif not is_f:
                            dkey = _dir_entry_dedup_key(path, case_insensitive=dir_case_insensitive_cache.get(path.parent))
                            if dkey not in seen_dangling_dir_symlinks:
                                seen_dangling_dir_symlinks.add(dkey)
                                _record_incomplete_path(stats, path)
                                stats["unreadable_dirs"].append(
                                    {
                                        "path": str(path),
                                        "kind": "dangling_symlink",
                                        "error": f"Dangling symlink (target unavailable): {path}",
                                    }
                                )
                continue
            is_file, file_err = _safe_is_file(path)
            if file_err is not None:
                _record_unreadable_file(stats, path, file_err, seen_unreadable)
                continue
            if not is_file:
                try:
                    lst = os.lstat(path)
                except (FileNotFoundError, NotADirectoryError):
                    lst = None
                except OSError as exc:
                    _record_unreadable_file(stats, path, exc, seen_unreadable)
                    continue
                if lst is not None:
                    if stat.S_ISLNK(lst.st_mode):
                        _record_unreadable_file(
                            stats,
                            path,
                            FileNotFoundError(
                                errno.ENOENT,
                                "Dangling recording artifact symlink (target unavailable)",
                                str(path),
                            ),
                            seen_unreadable,
                        )
                    continue
                # Enumerated recording artifact disappeared between `os.walk` listing and `stat`
                # (e.g. iCloud evicted a `.ctxaudio.zip`, manifest, or audio file to its `.icloud`
                # stub mid-scan). Recheck its `.icloud` stub or mark the listed artifact unavailable
                # so `check` never reports a complete inventory that silently omitted a session.
                stub = _icloud_stub_for(path)
                stub_is_file, stub_err = _safe_is_file(stub)
                if stub_err is not None:
                    _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                elif stub_is_file:
                    _record_pending_stub(stats, stub, seen_stubs)
                    _track_pending_artifact_stub(path)
                    root_saw_cloud_stub = True
                else:
                    _record_unreadable_file(
                        stats,
                        path,
                        FileNotFoundError(
                            errno.ENOENT,
                            "Recording artifact disappeared during discovery scan",
                            str(path),
                        ),
                        seen_unreadable,
                    )
                continue
            if is_dataless_file(path):
                _record_pending_stub(stats, path, seen_stubs)
                _track_pending_artifact_stub(path)
                root_saw_cloud_stub = True
                continue

            lower = path.name.lower()
            path_ci = dir_case_insensitive_cache.get(path.parent)
            if path_ci is None:
                path_ci = _is_dir_case_insensitive(path.parent)
                dir_case_insensitive_cache[path.parent] = path_ci
            seg: SegmentRecord | None = None

            if lower.endswith(_AUDIO_SUFFIXES):
                audio_entry_key = _dir_entry_dedup_key(path, case_insensitive=path_ci)
                if audio_entry_key in seen_audio_candidate_entries:
                    continue
                seen_audio_candidate_entries.add(audio_entry_key)
                candidate_audio_files.append(path)
                continue

            tx_sidecar_prefix = _extract_recording_transcript_sidecar_prefix(path)
            if tx_sidecar_prefix is not None:
                tx_entry_key = _dir_entry_dedup_key(path, case_insensitive=path_ci)
                if tx_entry_key in seen_transcript_candidate_entries:
                    continue
                seen_transcript_candidate_entries.add(tx_entry_key)
                candidate_transcript_files.append((path, tx_sidecar_prefix))
                continue

            if lower.endswith(".ctxaudio.zip"):
                manifest_entry_key = _dir_entry_dedup_key(path, case_insensitive=path_ci)
                if manifest_entry_key in seen_manifest_entries:
                    continue
                seen_manifest_entries.add(manifest_entry_key)
                if not _is_symlink_target_within_roots(path, resolved_valid_selected_roots):
                    _record_unreadable_file(
                        stats,
                        path,
                        ValueError(f"ZIP recording packet symlink target escapes selected sync root: {path}"),
                        seen_unreadable,
                    )
                    root_saw_read_error = True
                    continue
                stats["zip_packets_seen"] += 1
                zfd = -1
                zfp_opened: Any = None
                try:
                    if _supports_dir_fd_open():
                        zfd = _open_contained_readonly_fd(
                            path,
                            resolved_valid_selected_roots,
                            os.O_RDONLY,
                            allow_external_leaf_symlink=False,
                        )
                        zip_st_before = os.fstat(zfd)
                        zip_ident: tuple[int, int] | None = (
                            (int(zip_st_before.st_dev), int(zip_st_before.st_ino))
                            if int(zip_st_before.st_ino) != 0
                            else None
                        )
                        zip_stamp_before = _file_fingerprint_stamp(zip_st_before)
                        resolved_zip_path = path.resolve(strict=True)
                        if not _is_symlink_target_within_roots(path, resolved_valid_selected_roots):
                            raise _SidecarEscapeError(
                                f"ZIP recording packet symlink target escapes selected sync root: {path}"
                            )
                        res_lst = os.lstat(resolved_zip_path)
                        if (
                            stat.S_ISLNK(res_lst.st_mode)
                            or not stat.S_ISREG(res_lst.st_mode)
                            or (zip_ident is not None and (int(res_lst.st_dev), int(res_lst.st_ino)) != zip_ident)
                            or _file_fingerprint_stamp(res_lst) != zip_stamp_before
                        ):
                            _record_unreadable_file(
                                stats,
                                path,
                                ValueError(f"ZIP recording packet changed during discovery: {path}"),
                                seen_unreadable,
                            )
                            continue
                        zfp_opened = os.fdopen(zfd, "rb")
                        zfd = -1  # Ownership transferred to zfp_opened.
                        zip_source: Any = zfp_opened
                    else:
                        resolved_zip_path = path.resolve(strict=True)
                        if (
                            not _is_symlink_target_within_roots(path, resolved_valid_selected_roots)
                            or _match_resolved_dir_to_pinned_root(
                                resolved_zip_path.parent, resolved_valid_selected_roots
                            ) is None
                        ):
                            raise _SidecarEscapeError(
                                f"ZIP recording packet symlink target escapes selected sync root: {path}"
                            )
                        zip_st_before = os.lstat(resolved_zip_path)
                        if stat.S_ISLNK(zip_st_before.st_mode) or not stat.S_ISREG(zip_st_before.st_mode):
                            raise ValueError(f"ZIP recording packet is not a regular file: {path}")
                        if _stat_is_dataless(zip_st_before):
                            raise _SidecarDatalessError(
                                errno.EAGAIN, "ZIP recording packet is cloud-only (dataless)", str(path)
                            )
                        zip_ident = (
                            (int(zip_st_before.st_dev), int(zip_st_before.st_ino))
                            if int(zip_st_before.st_ino) != 0
                            else None
                        )
                        zip_stamp_before = _file_fingerprint_stamp(zip_st_before)
                        zip_source = resolved_zip_path
                    with zipfile.ZipFile(zip_source, "r") as zf:
                        if zfp_opened is not None:
                            zf.filename = str(resolved_zip_path)
                        zfp_live = getattr(zf, "fp", None)
                        if zfp_live is not None and hasattr(zfp_live, "fileno"):
                            zf_st = os.fstat(zfp_live.fileno())
                            if _stat_is_dataless(zf_st):
                                raise _SidecarDatalessError(
                                    errno.EAGAIN, "ZIP recording packet is cloud-only (dataless)", str(path)
                                )
                            if (
                                (zip_ident is not None and (int(zf_st.st_dev), int(zf_st.st_ino)) != zip_ident)
                                or _file_fingerprint_stamp(zf_st) != zip_stamp_before
                            ):
                                _record_unreadable_file(
                                    stats,
                                    path,
                                    ValueError(f"ZIP recording packet changed during discovery: {path}"),
                                    seen_unreadable,
                                )
                                continue
                        if not _supports_dir_fd_open() and (
                            not _is_symlink_target_within_roots(path, resolved_valid_selected_roots)
                            or path.resolve(strict=True) != resolved_zip_path
                        ):
                            raise _SidecarEscapeError(
                                f"ZIP recording packet symlink target changed during discovery: {path}"
                            )
                        names = zf.namelist()
                        manifest_name = next((n for n in names if n.endswith("manifest.json")), None)
                        audio_name = next(
                            (n for n in names if n.lower().endswith((".m4a", ".caf", ".wav"))),
                            None,
                        )
                        if not manifest_name:
                            _record_unreadable_file(
                                stats,
                                path,
                                ValueError("ZIP recording packet missing manifest.json"),
                                seen_unreadable,
                            )
                            continue
                        zip_unreadable_errors: list[dict[str, str]] = []
                        zip_attributed_errors: list[str] = []
                        if not audio_name:
                            missing_audio_msg = (
                                "ZIP recording packet missing supported audio member; replace or resync this packet"
                            )
                            _record_unreadable_file(
                                stats,
                                path,
                                ValueError(missing_audio_msg),
                                seen_unreadable,
                            )
                            zip_unreadable_errors.append(
                                {
                                    "path": str(path),
                                    "reason": "zip_missing_audio_member",
                                    "error": missing_audio_msg,
                                }
                            )
                            zip_attributed_errors.append(str(path))
                        data = _read_bounded_zip_manifest_json(zf, manifest_name)
                        restricted = _restricted_segment_id(data)
                        if restricted is not None:
                            restricted_ids.add(restricted)
                            continue
                        seg = _parse_manifest_dict(
                            data,
                            manifest_path=path,
                            zip_packet_path=path,
                            zip_audio_member=audio_name,
                            unreadable_audio_errors=zip_unreadable_errors,
                            attributed_error_paths=zip_attributed_errors,
                        )
                        if seg is None:
                            _record_unreadable_file(
                                stats,
                                path,
                                ValueError("ZIP manifest.json missing valid 'id' or parseable 'startedAt'"),
                                seen_unreadable,
                            )
                            continue
                        norm_zip_entry = _normalize_entry_path(path)
                        if norm_zip_entry:
                            seg.observed_manifest_texts_by_path[norm_zip_entry] = _extract_manifest_transcript_text(data)
                        seg.zip_verified_targets[path] = (
                            resolved_zip_path,
                            zip_ident,
                            zip_stamp_before,
                            (
                                seg.segment_id,
                                seg.group_id,
                                seg.started_at_ms,
                                seg.sequence if seg.has_explicit_sequence else None,
                                seg.sha256,
                            ),
                        )
                except _SidecarDatalessError:
                    _record_pending_stub(stats, path, seen_stubs, case_insensitive=path_ci)
                    continue
                except _SidecarEscapeError as exc:
                    _record_unreadable_file(stats, path, exc, seen_unreadable)
                    root_saw_read_error = True
                    continue
                except Exception as exc:
                    _record_unreadable_file(stats, path, exc, seen_unreadable)
                    continue
                finally:
                    if zfp_opened is not None:
                        try:
                            zfp_opened.close()
                        except OSError:
                            pass
                    if zfd >= 0:
                        try:
                            os.close(zfd)
                        except OSError:
                            pass

            elif lower.endswith(".json") and not lower.endswith(".rfa-transcript.json") and ".transcript-" not in lower:
                manifest_entry_key = _dir_entry_dedup_key(path, case_insensitive=path_ci)
                if manifest_entry_key in seen_manifest_entries:
                    continue
                seen_manifest_entries.add(manifest_entry_key)
                is_named_manifest = lower.endswith(".manifest.json")
                is_native_manifest = bool(
                    _NATIVE_AUDIO_STEM_RE.match(path.stem)
                    or _UUID_STEM_RE.match(path.stem)
                    or _DRIVE_STEM_RE.match(path.stem)
                )
                manifest_prefix = path.name[: -len(".manifest.json")] if is_named_manifest else path.stem
                parent_idx = dir_sidecar_indices.get(path.parent)
                has_paired_sibling = False
                has_plain_txt_sibling = False
                if parent_idx is not None:
                    idx_ci_m = bool(parent_idx.get("case_insensitive"))
                    p_key = manifest_prefix.lower() if idx_ci_m else manifest_prefix
                    p_nfc = unicodedata.normalize("NFC", manifest_prefix)
                    if idx_ci_m:
                        p_nfc = p_nfc.lower()
                    has_paired_sibling = any(
                        bool(parent_idx.get(b, {}).get(k))
                        for b, k in (
                            ("audio_by_prefix", p_key),
                            ("audio_by_prefix_nfc", p_nfc),
                            ("stub_audio_by_prefix", p_key),
                            ("stub_audio_by_prefix_nfc", p_nfc),
                            ("tx_tr_txt", p_key),
                            ("tx_tr_txt_nfc", p_nfc),
                            ("tx_tr_json", p_key),
                            ("tx_tr_json_nfc", p_nfc),
                            ("stub_tr_txt", p_key),
                            ("stub_tr_txt_nfc", p_nfc),
                            ("stub_tr_json", p_key),
                            ("stub_tr_json_nfc", p_nfc),
                        )
                    )
                    has_plain_txt_sibling = any(
                        bool(parent_idx.get(b, {}).get(k))
                        for b, k in (
                            ("tx_plain_txt", p_key),
                            ("tx_plain_txt_nfc", p_nfc),
                            ("stub_plain_txt", p_key),
                            ("stub_plain_txt_nfc", p_nfc),
                        )
                    )
                raw_manifest_text: str | None = None
                try:
                    raw_manifest_text = _read_contained_text_file(
                        path,
                        resolved_valid_selected_roots,
                        allow_external_leaf_symlink=True,
                    )
                    data = json.loads(raw_manifest_text)
                except _SidecarDatalessError:
                    _record_pending_stub(stats, path, seen_stubs, case_insensitive=path_ci)
                    continue
                except Exception as exc:
                    # Record unreadable/malformed JSON for `check` diagnostics, while tagging
                    # parse-only failures on unidentifiable, unpaired JSON files (such as a user's
                    # `settings.json` in a custom folder) so `transcribe` does not fail healthy batches.
                    # Include plain `.txt` / `.txt.icloud` siblings here so a truncated manifest
                    # paired with a synced plain transcript (before audio arrives) is never ignored.
                    looks_like_recording_text = bool(
                        raw_manifest_text
                        and any(
                            tok in raw_manifest_text
                            for tok in ('"startedAt"', '"recordingGroupID"', '"recordingGroup"', '"audioFormat"')
                        )
                    )
                    is_parse_only_err = isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError))
                    is_unrelated_json_err = (
                        is_parse_only_err
                        and not is_named_manifest
                        and not is_native_manifest
                        and not has_paired_sibling
                        and not has_plain_txt_sibling
                        and not looks_like_recording_text
                    )
                    _record_unreadable_file(
                        stats,
                        path,
                        exc,
                        seen_unreadable,
                        is_unrelated_json=is_unrelated_json_err,
                    )
                    continue
                has_manifest_keys = isinstance(data, dict) and (
                    ("startedAt" in data and "id" in data)
                    or "recordingGroupID" in data
                    or "recordingGroup" in data
                    or ("sessionID" in data and "audioFormat" in data)
                )
                has_plain_txt_recording_hint = (
                    has_plain_txt_sibling
                    and isinstance(data, dict)
                    and (
                        any(
                            k in data
                            for k in (
                                "startedAt",
                                "endedAt",
                                "recordingGroupID",
                                "recordingGroup",
                                "sessionID",
                                "audioFormat",
                                "fileName",
                                "sha256",
                                "byteCount",
                                "sequence",
                                "timeZoneIdentifier",
                                "transcript",
                                "biometrics",
                                "markers",
                            )
                        )
                        or (isinstance(data.get("id"), str) and bool(_UUID_STEM_RE.match(data["id"].strip())))
                    )
                )
                restricted = _restricted_segment_id(data)
                if restricted is not None:
                    restricted_ids.add(restricted)
                if not isinstance(data, dict) or "startedAt" not in data or "id" not in data:
                    if (
                        is_named_manifest
                        or is_native_manifest
                        or has_manifest_keys
                        or has_paired_sibling
                        or has_plain_txt_recording_hint
                    ):
                        _record_unreadable_file(
                            stats,
                            path,
                            ValueError("Recording manifest missing required 'id' or 'startedAt' field"),
                            seen_unreadable,
                        )
                    continue
                stats["json_manifests_seen"] += 1
                prefix = manifest_prefix
                parent_ci = dir_case_insensitive_cache.get(path.parent)
                if parent_ci is None:
                    parent_ci = _is_dir_case_insensitive(path.parent)
                    dir_case_insensitive_cache[path.parent] = parent_ci
                norm_prefix = prefix.casefold() if parent_ci else prefix
                parent_norm_m = _normalize_resolved_path(path.parent) or os.path.normpath(str(path.parent))
                matched_manifest_prefixes.add((parent_norm_m, norm_prefix))
                parent_ident_m = _file_identity(path.parent)
                if parent_ident_m is not None:
                    matched_manifest_prefix_idents.add((parent_ident_m, norm_prefix))
                matched_audio_entries: list[Path] = []
                audio_unreadable_errors: list[dict[str, str]] = []
                audio_verified_targets: dict[Path, tuple[Path, tuple[int, int] | None]] = {}
                audio_path, extra_audio_paths, audio_pending, audio_unavail_alt = _find_matching_audio(
                    path.parent,
                    prefix,
                    data.get("fileName") if isinstance(data.get("fileName"), str) else None,
                    stats,
                    seen_stubs,
                    seen_unreadable,
                    manifest_path=path,
                    matched_entries=matched_audio_entries,
                    dir_sidecar_index=dir_sidecar_indices.get(path.parent),
                    allowed_root=walk_start,
                    allowed_roots=valid_selected_roots,
                    resolved_allowed_roots=resolved_valid_selected_roots,
                    dir_sidecar_indices=dir_sidecar_indices,
                    dir_sidecar_indices_by_ident=dir_sidecar_indices_by_ident,
                    unreadable_audio_errors=audio_unreadable_errors,
                    verified_targets=audio_verified_targets,
                )
                for matched_cand in matched_audio_entries:
                    matched_audio_paths.add(os.path.normpath(str(matched_cand)))
                    cand_ci = dir_case_insensitive_cache.get(matched_cand.parent)
                    if cand_ci is None:
                        cand_ci = _is_dir_case_insensitive(matched_cand.parent)
                        dir_case_insensitive_cache[matched_cand.parent] = cand_ci
                    matched_audio_entry_keys.add(
                        _audio_entry_match_key(
                            matched_cand,
                            case_insensitive=cand_ci,
                        )
                    )
                if restricted is not None:
                    # Register matching filenames above, but never read private transcript sidecars.
                    continue
                matched_tx_entries: list[Path] = []
                matched_tx_stub_logicals: list[Path] = []
                matched_tx_error_paths: list[str] = []
                ext_tx, ext_tx_path, tx_pending, tx_unreadable = _find_matching_external_transcript(
                    path.parent,
                    prefix,
                    stats,
                    seen_stubs,
                    seen_unreadable,
                    dir_sidecar_index=dir_sidecar_indices.get(path.parent),
                    matched_entries=matched_tx_entries,
                    matched_stub_logicals=matched_tx_stub_logicals,
                    matched_error_paths=matched_tx_error_paths,
                    allowed_root=walk_start,
                    allowed_roots=valid_selected_roots,
                    resolved_allowed_roots=resolved_valid_selected_roots,
                )
                for matched_tx in matched_tx_entries:
                    matched_transcript_entry_keys.add(
                        _dir_entry_dedup_key(
                            matched_tx,
                            case_insensitive=dir_case_insensitive_cache.get(matched_tx.parent),
                        )
                    )
                if ext_tx_path is not None:
                    matched_transcript_entry_keys.add(
                        _dir_entry_dedup_key(
                            ext_tx_path,
                            case_insensitive=dir_case_insensitive_cache.get(ext_tx_path.parent),
                        )
                    )
                for matched_stub_logical in matched_tx_stub_logicals:
                    matched_pending_tx_stub_paths.add(os.path.normpath(str(matched_stub_logical)))
                seg_attributed_tx_errors: list[str] = [str(p) for p in matched_tx_entries]
                seg_attributed_tx_errors.extend(matched_tx_error_paths)
                seg_attributed_errors: list[str] = list(seg_attributed_tx_errors)
                seg_attributed_errors.extend(str(p) for p in matched_audio_entries)
                seg_attributed_errors.extend(
                    str(item["path"])
                    for item in audio_unreadable_errors
                    if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]
                )
                seg = _parse_manifest_dict(
                    data,
                    manifest_path=path,
                    audio_path=audio_path,
                    alternate_audio_paths=extra_audio_paths,
                    audio_pending_download=audio_pending,
                    has_unavailable_audio_alternative=audio_unavail_alt,
                    unreadable_audio_errors=audio_unreadable_errors,
                    external_transcript=ext_tx,
                    external_transcript_path=ext_tx_path,
                    transcript_pending_download=tx_pending,
                    transcript_unreadable=tx_unreadable,
                    attributed_error_paths=seg_attributed_errors,
                    audio_verified_targets=audio_verified_targets,
                    allowed_audio_roots=resolved_valid_selected_roots,
                )
                if seg is not None and seg_attributed_tx_errors:
                    seg.attributed_transcript_error_paths = seg_attributed_tx_errors
                if seg is None:
                    _record_unreadable_file(
                        stats,
                        path,
                        ValueError("Recording manifest has invalid 'id' or unparseable 'startedAt'"),
                        seen_unreadable,
                    )
                    continue
                norm_manifest_entry = _normalize_entry_path(path)
                if norm_manifest_entry:
                    seg.observed_manifest_texts_by_path[norm_manifest_entry] = _extract_manifest_transcript_text(data)

            if seg is None:
                continue
            if not seg.allowed_audio_roots and resolved_valid_selected_roots:
                seg.allowed_audio_roots = list(resolved_valid_selected_roots)
            root_saw_usable_recording = True

            if seg.sha256:
                dedup_key = (seg.segment_id, seg.sha256)
                existing = by_key.get(dedup_key)
            else:
                # Hashless manifests (`sha256 == ""`) from different roots must NOT be merged
                # unless both copies have matching materialized audio content SHA-256s; otherwise
                # keep them separate (and record an explicit conflict when their audio bytes differ)
                # so one root's phone text or manifest path can never cross-pollinate another.
                # Also report conflicting local audio candidates attached to a single hashless
                # manifest (e.g. `fileName` vs prefix-matched alternate with different bytes).
                local_audio_cand_count = (
                    (1 if seg.audio_path is not None else 0)
                    + len(seg.alternate_audio_paths)
                    + (1 if (seg.zip_packet_path is not None and seg.zip_audio_member) else 0)
                    + len(seg.alternate_zip_sources)
                )
                if local_audio_cand_count > 1:
                    _, has_single_manifest_conflict = _single_verified_audio_content_sha256(
                        seg, fingerprint_cache=disc_fp_cache
                    )
                    if has_single_manifest_conflict:
                        conflict_path = seg.manifest_path or seg.audio_path or Path(seg.segment_id)
                        _record_unreadable_file(
                            stats,
                            conflict_path,
                            ValueError(
                                f"Conflicting local audio candidates for hashless segment {seg.segment_id}"
                            ),
                            seen_unreadable,
                        )
                        stats.setdefault("hashless_conflict_groups", {}).setdefault(seg.group_id, []).append(
                            {
                                "segment_id": seg.segment_id,
                                "sha256": seg.sha256,
                                "sequence": seg.sequence,
                                "path": str(conflict_path),
                                "reason": "conflicting_hashless_audio",
                            }
                        )
                prior_hashless = hashless_by_id.get(seg.segment_id, [])
                existing = None
                dedup_key = (seg.segment_id, f"hashless:{len(prior_hashless)}")
                if prior_hashless:
                    seg_cshas = _all_audio_content_sha256s_for_seg(seg, fingerprint_cache=disc_fp_cache)
                    conflict_recorded = False
                    for prev_key, prev_seg in prior_hashless:
                        prev_cshas = _all_audio_content_sha256s_for_seg(prev_seg, fingerprint_cache=disc_fp_cache)
                        if len(prev_cshas) == 1 and prev_cshas == seg_cshas:
                            existing = prev_seg
                            dedup_key = prev_key
                            break
                        if prev_cshas and seg_cshas and prev_cshas != seg_cshas and not conflict_recorded:
                            conflict_path = seg.manifest_path or seg.audio_path or Path(seg.segment_id)
                            _record_unreadable_file(
                                stats,
                                conflict_path,
                                ValueError(
                                    f"Conflicting hashless audio content for segment {seg.segment_id} across sync roots"
                                ),
                                seen_unreadable,
                            )
                            for affected_seg in (seg, prev_seg):
                                stats.setdefault("hashless_conflict_groups", {}).setdefault(affected_seg.group_id, []).append(
                                    {
                                        "segment_id": affected_seg.segment_id,
                                        "sha256": affected_seg.sha256,
                                        "sequence": affected_seg.sequence,
                                        "path": str(affected_seg.manifest_path or affected_seg.audio_path or conflict_path),
                                        "reason": "conflicting_duplicate_segment_signature",
                                    }
                                )
                            conflict_recorded = True
                    if existing is None and not conflict_recorded:
                        conflict_path = seg.manifest_path or seg.audio_path or Path(seg.segment_id)
                        _record_unreadable_file(
                            stats,
                            conflict_path,
                            ValueError(
                                f"Unresolved duplicate hashless segment {seg.segment_id} across sync roots "
                                "(audio unavailable to verify identity; sync audio or select a single --dir)"
                            ),
                            seen_unreadable,
                        )
                        for _, prev_seg in prior_hashless:
                            for affected_seg in (seg, prev_seg):
                                stats.setdefault("hashless_conflict_groups", {}).setdefault(affected_seg.group_id, []).append(
                                    {
                                        "segment_id": affected_seg.segment_id,
                                        "sha256": affected_seg.sha256,
                                        "sequence": affected_seg.sequence,
                                        "path": str(affected_seg.manifest_path or affected_seg.audio_path or conflict_path),
                                        "reason": "conflicting_duplicate_segment_signature",
                                    }
                                )
            if existing is None:
                by_key[dedup_key] = seg
                if not seg.sha256:
                    hashless_by_id.setdefault(seg.segment_id, []).append((dedup_key, seg))
            else:
                stats["duplicates_merged"] += 1
                if seg.manifest_path is not None:
                    if existing.manifest_path is None:
                        existing.manifest_path = seg.manifest_path
                    elif (
                        seg.manifest_path != existing.manifest_path
                        and seg.manifest_path not in existing.alternate_manifest_paths
                    ):
                        existing.alternate_manifest_paths.append(seg.manifest_path)
                if existing.byte_count <= 0 and seg.byte_count > 0:
                    existing.byte_count = seg.byte_count
                if existing.has_conflicting_explicit_sequence or seg.has_conflicting_explicit_sequence:
                    existing.has_conflicting_explicit_sequence = True
                    if existing.has_explicit_sequence:
                        existing.conflicting_explicit_sequences.add(existing.sequence)
                    if seg.has_explicit_sequence:
                        existing.conflicting_explicit_sequences.add(seg.sequence)
                    existing.conflicting_explicit_sequences.update(seg.conflicting_explicit_sequences)
                    existing.has_explicit_sequence = False
                    existing.sequence = 0
                elif existing.has_explicit_sequence and seg.has_explicit_sequence:
                    if existing.sequence != seg.sequence:
                        existing.has_conflicting_explicit_sequence = True
                        existing.conflicting_explicit_sequences.update((existing.sequence, seg.sequence))
                        existing.has_explicit_sequence = False
                        existing.sequence = 0
                elif not existing.has_explicit_sequence and seg.has_explicit_sequence:
                    existing.sequence = seg.sequence
                    existing.has_explicit_sequence = True
                if seg.group_first_sequence is not None:
                    if existing.group_first_sequence is None:
                        existing.group_first_sequence = seg.group_first_sequence
                    elif existing.group_first_sequence != seg.group_first_sequence:
                        existing.group_first_sequence = -1
                all_seg_audios = ([seg.audio_path] if seg.audio_path is not None else []) + list(
                    seg.alternate_audio_paths
                )
                if seg.has_unavailable_audio_alternative:
                    existing.has_unavailable_audio_alternative = True
                if seg.unreadable_audio_errors:
                    existing_err_keys = {
                        (str(item.get("path") or ""), str(item.get("reason") or ""))
                        for item in existing.unreadable_audio_errors
                    }
                    for err_item in seg.unreadable_audio_errors:
                        ek = (str(err_item.get("path") or ""), str(err_item.get("reason") or ""))
                        if ek not in existing_err_keys:
                            existing_err_keys.add(ek)
                            existing.unreadable_audio_errors.append(dict(err_item))
                if all_seg_audios:
                    for cand_audio in all_seg_audios:
                        if cand_audio in seg.audio_verified_targets and cand_audio not in existing.audio_verified_targets:
                            existing.audio_verified_targets[cand_audio] = seg.audio_verified_targets[cand_audio]
                        cand_bytes = seg.audio_expected_bytes.get(cand_audio, seg.byte_count)
                        cand_set = existing.audio_expected_byte_candidates.setdefault(cand_audio, set())
                        if cand_audio in existing.audio_expected_bytes and existing.audio_expected_bytes[cand_audio] > 0:
                            cand_set.add(existing.audio_expected_bytes[cand_audio])
                        if cand_bytes is not None and cand_bytes > 0:
                            cand_set.add(cand_bytes)
                        if cand_audio not in existing.audio_expected_bytes:
                            existing.audio_expected_bytes[cand_audio] = cand_bytes
                        elif existing.audio_expected_bytes[cand_audio] <= 0 and cand_bytes > 0:
                            existing.audio_expected_bytes[cand_audio] = cand_bytes
                        if existing.audio_path is None:
                            existing.audio_path = cand_audio
                            if existing.audio_pending_download:
                                existing.has_unavailable_audio_alternative = True
                                existing.audio_pending_download = False
                        elif (
                            cand_audio != existing.audio_path
                            and cand_audio not in existing.alternate_audio_paths
                        ):
                            existing.alternate_audio_paths.append(cand_audio)
                elif seg.audio_pending_download:
                    if (
                        existing.audio_path is None
                        and (existing.zip_packet_path is None or not existing.zip_audio_member)
                    ):
                        existing.audio_pending_download = True
                    else:
                        existing.has_unavailable_audio_alternative = True
                if seg.zip_packet_path is not None and seg.zip_audio_member:
                    if seg.zip_packet_path in seg.zip_verified_targets and seg.zip_packet_path not in existing.zip_verified_targets:
                        existing.zip_verified_targets[seg.zip_packet_path] = seg.zip_verified_targets[seg.zip_packet_path]
                    zpair = (seg.zip_packet_path, seg.zip_audio_member)
                    zip_cand_bytes = seg.zip_expected_bytes.get(zpair, seg.byte_count)
                    zip_cand_set = existing.zip_expected_byte_candidates.setdefault(zpair, set())
                    if zpair in existing.zip_expected_bytes and existing.zip_expected_bytes[zpair] > 0:
                        zip_cand_set.add(existing.zip_expected_bytes[zpair])
                    if zip_cand_bytes is not None and zip_cand_bytes > 0:
                        zip_cand_set.add(zip_cand_bytes)
                    if zpair not in existing.zip_expected_bytes:
                        existing.zip_expected_bytes[zpair] = zip_cand_bytes
                    elif existing.zip_expected_bytes[zpair] <= 0 and zip_cand_bytes > 0:
                        existing.zip_expected_bytes[zpair] = zip_cand_bytes
                    if existing.zip_packet_path is None or not existing.zip_audio_member:
                        existing.zip_packet_path = seg.zip_packet_path
                        existing.zip_audio_member = seg.zip_audio_member
                        if existing.audio_pending_download:
                            existing.has_unavailable_audio_alternative = True
                            existing.audio_pending_download = False
                    elif (
                        zpair != (existing.zip_packet_path, existing.zip_audio_member)
                        and zpair not in existing.alternate_zip_sources
                    ):
                        existing.alternate_zip_sources.append(zpair)
                if not existing.existing_transcript and seg.existing_transcript:
                    existing.existing_transcript = seg.existing_transcript
                    existing.transcript_source_path = seg.transcript_source_path
                    existing.transcript_pending_download = False
                    existing.transcript_unreadable = False
                elif not existing.existing_transcript:
                    if seg.transcript_pending_download:
                        existing.transcript_pending_download = True
                    if seg.transcript_unreadable:
                        existing.transcript_unreadable = True
                if existing.biometrics is None and seg.biometrics is not None:
                    existing.biometrics = seg.biometrics
                if not existing.markers and seg.markers:
                    existing.markers = seg.markers
                if seg.observed_manifest_texts_by_path:
                    for obs_p, obs_tx in seg.observed_manifest_texts_by_path.items():
                        if obs_p not in existing.observed_manifest_texts_by_path:
                            existing.observed_manifest_texts_by_path[obs_p] = obs_tx
                if seg.attributed_error_paths:
                    existing_attr = set(existing.attributed_error_paths)
                    for attr_p in seg.attributed_error_paths:
                        if attr_p not in existing_attr:
                            existing.attributed_error_paths.append(attr_p)
                            existing_attr.add(attr_p)
                if seg.attributed_transcript_error_paths:
                    existing_tx_attr = set(existing.attributed_transcript_error_paths)
                    for attr_p in seg.attributed_transcript_error_paths:
                        if attr_p not in existing_tx_attr:
                            existing.attributed_transcript_error_paths.append(attr_p)
                            existing_tx_attr.add(attr_p)

        if root_saw_usable_recording:
            roots_with_usable_recordings.add(norm_root)
        if (
            root_saw_read_error
            or len(stats["unreadable_files"]) > before_root_unreadable
            or len(stats["unreadable_dirs"]) > before_root_unreadable_dirs
        ):
            roots_with_read_errors.add(norm_root)
        if root_saw_cloud_stub:
            roots_with_cloud_stubs.add(norm_root)

    if restricted_ids:
        # All delivery channels refer to the same physical segment. A stale shareable copy
        # (even a different codec/hash) must not bring a withdrawn segment back into a group.
        by_key = {k: seg for k, seg in by_key.items() if seg.segment_id.lower() not in restricted_ids}
        stats["restricted_segments_excluded"] = len(restricted_ids)

    for link_path in skipped_dir_symlinks:
        target_ident = _file_identity(link_path)
        target_norm = _normalize_resolved_path(link_path)
        if (target_ident is not None and target_ident in walked_dir_identities) or (
            target_norm is not None and target_norm in walked_dir_paths
        ):
            continue
        target_is_ancestor_of_walked = bool(
            target_norm
            and any(
                w != target_norm and w.startswith(target_norm.rstrip(os.sep) + os.sep)
                for w in walked_dir_paths
            )
        )
        _record_incomplete_path(stats, link_path, include_resolved=not target_is_ancestor_of_walked)
        stats["unreadable_dirs"].append(
            {
                "path": str(link_path),
                "kind": "symlink_skipped",
                "error": f"Skipped directory symlink during discovery scan: {link_path}",
            }
        )

    for audio_file in candidate_audio_files:
        if os.path.normpath(str(audio_file)) in matched_audio_paths:
            continue
        if str(audio_file) in seen_unreadable:
            continue
        entry_key = _audio_entry_match_key(
            audio_file,
            case_insensitive=dir_case_insensitive_cache.get(audio_file.parent),
        )
        if entry_key in matched_audio_entry_keys:
            continue
        if _looks_like_recording_audio(audio_file):
            audio_ci = dir_case_insensitive_cache.get(audio_file.parent)
            # Never open or follow an unpaired audio symlink whose target escapes selected roots.
            if not _is_symlink_target_within_roots(audio_file, resolved_valid_selected_roots):
                _record_unreadable_file(
                    stats,
                    audio_file,
                    ValueError(f"Audio symlink target escapes selected sync root: {audio_file}"),
                    seen_unreadable,
                )
                _record_incomplete_path(stats, audio_file)
                continue
            if is_dataless_file(audio_file):
                _record_pending_stub(stats, audio_file, seen_stubs, case_insensitive=audio_ci)
                pending_audio_stubs.append(audio_file)
                _record_incomplete_path(stats, audio_file)
                continue
            audio_stub = audio_file.parent / f".{audio_file.name}.icloud"
            if not _safe_is_file(audio_file)[0] and _safe_is_file(audio_stub)[0]:
                _record_pending_stub(stats, audio_stub, seen_stubs, case_insensitive=audio_ci)
                pending_audio_stubs.append(audio_file)
                _record_incomplete_path(stats, audio_file)
                continue
            read_err = _check_file_readable(audio_file)
            if read_err is not None:
                _record_unreadable_file(stats, audio_file, read_err, seen_unreadable)
            stats["unpaired_audio_files"].append(str(audio_file))
            # Mark the unpaired audio, its recording prefix (for versioned `.transcript-*.txt`/`.json`
            # sidecars), and its expected sibling manifest/transcript sidecars incomplete while syncing
            # so another root without phone text cannot treat not-yet-arrived metadata as deleted.
            _record_incomplete_path(stats, audio_file)
            stem_base = audio_file.parent / audio_file.stem
            _record_unpaired_recording_prefix(stats, stem_base)
            _record_incomplete_path(stats, Path(f"{stem_base}.json"))
            _record_incomplete_path(stats, Path(f"{stem_base}.manifest.json"))
            _record_incomplete_path(stats, Path(f"{stem_base}.txt"))

    for tx_file, tx_prefix in candidate_transcript_files:
        if str(tx_file) in seen_unreadable:
            continue
        tx_parent = tx_file.parent
        tx_ci = dir_case_insensitive_cache.get(tx_parent)
        if tx_ci is None:
            tx_ci = _is_dir_case_insensitive(tx_parent)
            dir_case_insensitive_cache[tx_parent] = tx_ci
        if _dir_entry_dedup_key(tx_file, case_insensitive=tx_ci) in matched_transcript_entry_keys:
            continue
        norm_tx_prefix = tx_prefix.casefold() if tx_ci else tx_prefix
        tx_parent_norm = _normalize_resolved_path(tx_parent) or os.path.normpath(str(tx_parent))
        tx_parent_ident = _file_identity(tx_parent)
        if (tx_parent_norm, norm_tx_prefix) in matched_manifest_prefixes or (
            tx_parent_ident is not None and (tx_parent_ident, norm_tx_prefix) in matched_manifest_prefix_idents
        ):
            continue
        if not _is_symlink_target_within_roots(tx_file, resolved_valid_selected_roots):
            _record_unreadable_file(
                stats,
                tx_file,
                ValueError(f"Transcript sidecar symlink target escapes selected sync root: {tx_file}"),
                seen_unreadable,
            )
            _record_incomplete_path(stats, tx_file)
            continue
        if is_dataless_file(tx_file):
            _record_pending_stub(stats, tx_file, seen_stubs, case_insensitive=tx_ci)
            pending_transcript_stubs.append((tx_file, tx_prefix))
            _record_incomplete_path(stats, tx_file)
            continue
        tx_stub = tx_parent / f".{tx_file.name}.icloud"
        if not _safe_is_file(tx_file)[0] and _safe_is_file(tx_stub)[0]:
            _record_pending_stub(stats, tx_stub, seen_stubs, case_insensitive=tx_ci)
            pending_transcript_stubs.append((tx_file, tx_prefix))
            _record_incomplete_path(stats, tx_file)
            continue
        read_err = _check_file_readable(tx_file)
        if read_err is not None:
            _record_unreadable_file(stats, tx_file, read_err, seen_unreadable)
        stats["unpaired_transcript_files"].append(str(tx_file))
        _record_incomplete_path(stats, tx_file)
        stem_base = tx_parent / tx_prefix
        _record_unpaired_recording_prefix(stats, stem_base)
        _record_incomplete_path(stats, Path(f"{stem_base}.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.manifest.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.txt"))

    # Cloud-only orphan audio / transcript stubs (`.icloud` or dataless) whose sibling manifest has
    # not arrived yet must also protect their recording prefix so another root without phone text
    # cannot treat not-yet-synced transcripts in this root as confirmed deleted.
    for pending_audio_logical in pending_audio_stubs:
        p_parent = pending_audio_logical.parent
        p_ci = dir_case_insensitive_cache.get(p_parent)
        if p_ci is None:
            p_ci = _is_dir_case_insensitive(p_parent)
            dir_case_insensitive_cache[p_parent] = p_ci
        norm_p_stem = pending_audio_logical.stem.casefold() if p_ci else pending_audio_logical.stem
        p_parent_norm = _normalize_resolved_path(p_parent) or os.path.normpath(str(p_parent))
        p_parent_ident = _file_identity(p_parent)
        if (p_parent_norm, norm_p_stem) in matched_manifest_prefixes or (
            p_parent_ident is not None and (p_parent_ident, norm_p_stem) in matched_manifest_prefix_idents
        ):
            continue
        stem_base = p_parent / pending_audio_logical.stem
        _record_unpaired_recording_prefix(stats, stem_base)
        _record_incomplete_path(stats, Path(f"{stem_base}.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.manifest.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.txt"))

    for pending_tx_logical, pending_tx_prefix in pending_transcript_stubs:
        if os.path.normpath(str(pending_tx_logical)) in matched_pending_tx_stub_paths:
            continue
        p_parent = pending_tx_logical.parent
        p_ci = dir_case_insensitive_cache.get(p_parent)
        if p_ci is None:
            p_ci = _is_dir_case_insensitive(p_parent)
            dir_case_insensitive_cache[p_parent] = p_ci
        norm_p_prefix = pending_tx_prefix.casefold() if p_ci else pending_tx_prefix
        p_parent_norm = _normalize_resolved_path(p_parent) or os.path.normpath(str(p_parent))
        p_parent_ident = _file_identity(p_parent)
        if (p_parent_norm, norm_p_prefix) in matched_manifest_prefixes or (
            p_parent_ident is not None and (p_parent_ident, norm_p_prefix) in matched_manifest_prefix_idents
        ):
            continue
        stem_base = p_parent / pending_tx_prefix
        _record_unpaired_recording_prefix(stats, stem_base)
        _record_incomplete_path(stats, Path(f"{stem_base}.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.manifest.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.txt"))

    for pending_mf_logical, pending_mf_prefix in pending_manifest_stubs:
        p_parent = pending_mf_logical.parent
        p_ci = dir_case_insensitive_cache.get(p_parent)
        if p_ci is None:
            p_ci = _is_dir_case_insensitive(p_parent)
            dir_case_insensitive_cache[p_parent] = p_ci
        norm_p_prefix = pending_mf_prefix.casefold() if p_ci else pending_mf_prefix
        p_parent_norm = _normalize_resolved_path(p_parent) or os.path.normpath(str(p_parent))
        p_parent_ident = _file_identity(p_parent)
        if (p_parent_norm, norm_p_prefix) in matched_manifest_prefixes or (
            p_parent_ident is not None and (p_parent_ident, norm_p_prefix) in matched_manifest_prefix_idents
        ):
            continue
        stem_base = p_parent / pending_mf_prefix
        _record_unpaired_recording_prefix(stats, stem_base)
        _record_incomplete_path(stats, Path(f"{stem_base}.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.manifest.json"))
        _record_incomplete_path(stats, Path(f"{stem_base}.txt"))

    # Classify each walked root cleanly using filesystem-identity-aware containment (so case-alias
    # paths to the same APFS directory never split usable recordings across aliases):
    # 1. Usable recordings (`roots_with_usable_recordings`): supplied at least one parsed segment
    #    artifact (including audio-only sibling roots referenced via relative `fileName`).
    # 2. Unreadable-only roots (`stats["unreadable_only_roots"]`): zero usable recordings, with
    #    unreadable recording files or directory traversal errors (e.g. corrupt `.ctxaudio.zip`).
    # 3. Pending-sync-only roots (`stats["pending_sync_only_roots"]`): zero usable recordings and
    #    zero read errors, with readable unpaired audio or transcript files whose matching `.json`
    #    manifests have not finished syncing yet.
    # 4. Cloud-only roots (`stats["cloud_only_roots"]`): zero usable recordings, zero read errors,
    #    and zero unpaired local artifacts, with pending `.icloud`/dataless cloud placeholders.
    # 5. Empty roots (`stats["empty_roots"]`): none of the above.
    if stats["walked_roots"]:
        def _mark_roots_matching_paths(
            candidate_roots: list[str],
            paths: Iterable[str],
            target_set: set[str],
        ) -> None:
            remaining: dict[str, tuple[str, _NormalizedPathSet]] = {
                w: (w.rstrip(os.sep) + os.sep, _NormalizedPathSet([w]))
                for w in candidate_roots
                if w not in target_set
            }
            if not remaining:
                return
            for raw_p in paths:
                if not raw_p or not remaining:
                    break
                norm_p = _normalize_entry_path(raw_p) or raw_p
                matched_now: list[str] = []
                for w_root, (w_pref, w_set) in remaining.items():
                    if (
                        raw_p == w_root
                        or raw_p.startswith(w_pref)
                        or norm_p == w_root
                        or norm_p.startswith(w_pref)
                        or _is_normalized_path_within_set(norm_p, w_set)
                    ):
                        target_set.add(w_root)
                        matched_now.append(w_root)
                for m in matched_now:
                    remaining.pop(m, None)

        unreadable_file_path_set = {
            str(item.get("path") or "")
            for item in stats["unreadable_files"]
            if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]
        }
        usable_paths: list[str] = []
        for seg in by_key.values():
            for ref_p in (
                seg.manifest_path,
                *seg.alternate_manifest_paths,
                seg.audio_path,
                *seg.alternate_audio_paths,
                seg.zip_packet_path,
                *(zp for zp, _ in seg.alternate_zip_sources),
                seg.transcript_source_path,
            ):
                if ref_p is not None:
                    usable_paths.append(str(ref_p))
        _mark_roots_matching_paths(stats["walked_roots"], usable_paths, roots_with_usable_recordings)

        non_usable_roots = [w for w in stats["walked_roots"] if w not in roots_with_usable_recordings]
        if non_usable_roots:
            error_paths: list[str] = list(unreadable_file_path_set)
            for item in stats["unreadable_dirs"]:
                if isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"]:
                    error_paths.append(item["path"])
            _mark_roots_matching_paths(non_usable_roots, error_paths, roots_with_read_errors)

            non_error_roots = [w for w in non_usable_roots if w not in roots_with_read_errors]
            if non_error_roots:
                orphan_paths: list[str] = []
                for p_str in stats["unpaired_audio_files"]:
                    if p_str not in unreadable_file_path_set:
                        orphan_paths.append(p_str)
                for p_str in stats["unpaired_transcript_files"]:
                    if p_str not in unreadable_file_path_set:
                        orphan_paths.append(p_str)
                _mark_roots_matching_paths(non_error_roots, orphan_paths, roots_with_pending_sync_orphans)

                non_orphan_roots = [w for w in non_error_roots if w not in roots_with_pending_sync_orphans]
                if non_orphan_roots:
                    referenced_stub_paths: list[str] = list(stats.get("_pending_stub_paths") or ())
                    referenced_stub_paths.extend(str(p) for p in pending_audio_stubs)
                    referenced_stub_paths.extend(str(p) for p, _ in pending_transcript_stubs)
                    referenced_stub_paths.extend(str(p) for p, _ in pending_manifest_stubs)
                    _mark_roots_matching_paths(non_orphan_roots, referenced_stub_paths, roots_with_cloud_stubs)

        stats["unreadable_only_roots"] = [
            w for w in stats["walked_roots"]
            if w not in roots_with_usable_recordings and w in roots_with_read_errors
        ]
        stats["pending_sync_only_roots"] = [
            w for w in stats["walked_roots"]
            if w not in roots_with_usable_recordings
            and w not in roots_with_read_errors
            and w in roots_with_pending_sync_orphans
        ]
        stats["cloud_only_roots"] = [
            w for w in stats["walked_roots"]
            if w not in roots_with_usable_recordings
            and w not in roots_with_read_errors
            and w not in roots_with_pending_sync_orphans
            and w in roots_with_cloud_stubs
        ]
        stats["empty_roots"] = [
            w for w in stats["walked_roots"]
            if w not in roots_with_usable_recordings
            and w not in roots_with_read_errors
            and w not in roots_with_pending_sync_orphans
            and w not in roots_with_cloud_stubs
        ]
        for incomplete_root in (
            stats["empty_roots"]
            + stats["cloud_only_roots"]
            + stats["pending_sync_only_roots"]
            + stats["unreadable_only_roots"]
        ):
            _record_incomplete_path(stats, incomplete_root)
            for req_alias in root_aliases_by_resolved.get(incomplete_root, ()):
                _record_incomplete_path(stats, req_alias)

    # Preflight O(1) size verification: reject empty (0-byte) audio files even when a manifest
    # omits `byteCount`, and when a manifest declares a positive `byteCount`, require at least one
    # materialized local audio copy to match it so `check` reports `inventory_complete: false`.
    for seg in by_key.values():
        loose_cands = ([seg.audio_path] if seg.audio_path is not None else []) + list(seg.alternate_audio_paths)
        zip_cands = (
            [(seg.zip_packet_path, seg.zip_audio_member)]
            if (seg.zip_packet_path is not None and seg.zip_audio_member)
            else []
        ) + list(seg.alternate_zip_sources)
        if not loose_cands and not zip_cands:
            continue
        has_size_valid_copy = False
        first_mismatch: tuple[Path, int, int] | None = None
        first_access_error: tuple[Path, Exception] | None = None
        evicted_loose: set[Path] = set()
        vanished_loose: set[Path] = set()
        evicted_zips: set[tuple[Path, str]] = set()
        vanished_zips: set[tuple[Path, str]] = set()
        for cand_p in loose_cands:
            read_p, bind_err = _resolve_verified_loose_audio_read_target(seg, cand_p)
            if bind_err is not None:
                if first_access_error is None:
                    first_access_error = (cand_p, ValueError(str(bind_err.get("error") or bind_err.get("reason"))))
                continue
            if read_p is None:
                stub = _icloud_stub_for(cand_p)
                stub_is_file, stub_err = _safe_is_file(stub)
                if stub_err is not None:
                    _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                elif stub_is_file:
                    _record_pending_stub(stats, stub, seen_stubs)
                    evicted_loose.add(cand_p)
                    continue
                vanished_loose.add(cand_p)
                if first_access_error is None:
                    first_access_error = (
                        cand_p,
                        FileNotFoundError(
                            errno.ENOENT,
                            "Audio file disappeared during discovery",
                            str(cand_p),
                        ),
                    )
                continue
            if is_dataless_file(read_p):
                _record_pending_stub(stats, cand_p, seen_stubs)
                evicted_loose.add(cand_p)
                continue
            exp_set = _expected_byte_set_for_loose(seg, cand_p)
            exp_b_report = min(exp_set) if exp_set else 0
            try:
                st = os.stat(read_p)
            except OSError as exc:
                stub = _icloud_stub_for(cand_p)
                stub_is_file, stub_err = _safe_is_file(stub)
                if stub_err is not None:
                    _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                elif stub_is_file:
                    _record_pending_stub(stats, stub, seen_stubs)
                    evicted_loose.add(cand_p)
                    continue
                if isinstance(exc, FileNotFoundError):
                    vanished_loose.add(cand_p)
                if first_access_error is None:
                    first_access_error = (cand_p, exc)
                continue
            if _stat_is_dataless(st):
                _record_pending_stub(stats, cand_p, seen_stubs)
                evicted_loose.add(cand_p)
                continue
            post_p, post_err = _resolve_verified_loose_audio_read_target(seg, cand_p)
            if post_err is not None or post_p != read_p:
                if first_access_error is None:
                    err_msg = (
                        str(post_err.get("error") or post_err.get("reason"))
                        if isinstance(post_err, dict)
                        else f"Audio target changed during preflight: {cand_p}"
                    )
                    first_access_error = (cand_p, ValueError(err_msg))
                continue
            actual_b = st.st_size
            if actual_b <= 0:
                if first_mismatch is None:
                    first_mismatch = (cand_p, exp_b_report, actual_b)
                continue
            if not exp_set or actual_b in exp_set:
                has_size_valid_copy = True
                break
            if first_mismatch is None:
                first_mismatch = (cand_p, exp_b_report, actual_b)
        if not has_size_valid_copy:
            for zpath, zmember in zip_cands:
                read_zpath, z_bind_err = _resolve_verified_zip_read_target(seg, zpath)
                if z_bind_err is not None:
                    if first_access_error is None:
                        first_access_error = (zpath, ValueError(str(z_bind_err.get("error") or z_bind_err.get("reason"))))
                    continue
                if read_zpath is None:
                    stub = _icloud_stub_for(zpath)
                    stub_is_file, stub_err = _safe_is_file(stub)
                    if stub_err is not None:
                        _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                    elif stub_is_file:
                        _record_pending_stub(stats, stub, seen_stubs)
                        evicted_zips.add((zpath, zmember))
                        continue
                    vanished_zips.add((zpath, zmember))
                    if first_access_error is None:
                        first_access_error = (
                            zpath,
                            FileNotFoundError(
                                errno.ENOENT,
                                "ZIP recording packet disappeared during discovery",
                                str(zpath),
                            ),
                        )
                    continue
                if is_dataless_file(read_zpath):
                    _record_pending_stub(stats, zpath, seen_stubs)
                    evicted_zips.add((zpath, zmember))
                    continue
                exp_set = _expected_byte_set_for_zip(seg, zpath, zmember)
                exp_b_report = min(exp_set) if exp_set else 0
                binding = seg.zip_verified_targets.get(zpath)
                verified_ident = binding[1] if binding is not None else None
                verified_stamp = binding[2] if binding is not None else None
                zfd = -1
                zfp_pre: Any = None
                try:
                    nonblock_flag = getattr(os, "O_NONBLOCK", 0)
                    if resolved_valid_selected_roots and _supports_dir_fd_open():
                        zfd = _open_contained_readonly_fd(
                            zpath,
                            resolved_valid_selected_roots,
                            os.O_RDONLY | nonblock_flag,
                            allow_external_leaf_symlink=False,
                        )
                    else:
                        open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | nonblock_flag
                        if binding is not None and hasattr(os, "O_NOFOLLOW"):
                            open_flags |= os.O_NOFOLLOW
                        zfd = os.open(str(read_zpath), open_flags)
                    zf_st = os.fstat(zfd)
                    if not stat.S_ISREG(zf_st.st_mode):
                        raise ValueError(f"ZIP recording packet is not a regular file: {zpath}")
                    if _stat_is_dataless(zf_st):
                        raise _SidecarDatalessError(
                            errno.EAGAIN, "ZIP recording packet is cloud-only (dataless)", str(zpath)
                        )
                    if verified_ident is not None and (int(zf_st.st_dev), int(zf_st.st_ino)) != verified_ident:
                        raise ValueError(f"Opened ZIP descriptor inode changed after discovery: {zpath}")
                    if verified_stamp is not None and _file_fingerprint_stamp(zf_st) != verified_stamp:
                        raise ValueError(f"Opened ZIP descriptor fingerprint changed after discovery: {zpath}")
                    zfp_pre = os.fdopen(zfd, "rb")
                    zfd = -1  # Ownership transferred to zfp_pre.
                    with zipfile.ZipFile(zfp_pre, "r") as zf:
                        zf.filename = str(read_zpath)
                        val_err = _validate_open_zip_manifest_for_segment(zf, seg, zpath)
                        if val_err is not None:
                            if first_access_error is None:
                                first_access_error = (zpath, ValueError(str(val_err.get("error") or val_err.get("reason"))))
                            continue
                        actual_b = zf.getinfo(zmember).file_size
                except _SidecarDatalessError:
                    _record_pending_stub(stats, zpath, seen_stubs)
                    evicted_zips.add((zpath, zmember))
                    continue
                except Exception as exc:
                    if is_dataless_file(zpath):
                        _record_pending_stub(stats, zpath, seen_stubs)
                        evicted_zips.add((zpath, zmember))
                        continue
                    stub = _icloud_stub_for(zpath)
                    stub_is_file, stub_err = _safe_is_file(stub)
                    if stub_err is not None:
                        _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                    elif stub_is_file:
                        _record_pending_stub(stats, stub, seen_stubs)
                        evicted_zips.add((zpath, zmember))
                        continue
                    if isinstance(exc, FileNotFoundError):
                        vanished_zips.add((zpath, zmember))
                    if first_access_error is None:
                        first_access_error = (zpath, exc)
                    continue
                finally:
                    if zfp_pre is not None:
                        try:
                            zfp_pre.close()
                        except OSError:
                            pass
                    if zfd >= 0:
                        try:
                            os.close(zfd)
                        except OSError:
                            pass
                if actual_b <= 0:
                    if first_mismatch is None:
                        first_mismatch = (zpath, exp_b_report, actual_b)
                    continue
                if not exp_set or actual_b in exp_set:
                    has_size_valid_copy = True
                    break
                if first_mismatch is None:
                    first_mismatch = (zpath, exp_b_report, actual_b)
        if evicted_loose or vanished_loose:
            dropped_loose = evicted_loose | vanished_loose
            remaining_loose = [p for p in loose_cands if p not in dropped_loose]
            seg.audio_path = remaining_loose[0] if remaining_loose else None
            seg.alternate_audio_paths = remaining_loose[1:] if len(remaining_loose) > 1 else []
            if evicted_loose:
                seg.audio_pending_download = True
            seg.has_unavailable_audio_alternative = True
        if evicted_zips or vanished_zips:
            dropped_zips = evicted_zips | vanished_zips
            remaining_zips = [z for z in zip_cands if z not in dropped_zips]
            if remaining_zips:
                seg.zip_packet_path, seg.zip_audio_member = remaining_zips[0]
                seg.alternate_zip_sources = remaining_zips[1:]
            else:
                seg.zip_packet_path = None
                seg.zip_audio_member = None
                seg.alternate_zip_sources = []
            if evicted_zips:
                seg.audio_pending_download = True
            seg.has_unavailable_audio_alternative = True
        if not has_size_valid_copy:
            if first_mismatch is not None:
                bad_p, exp_b, act_b = first_mismatch
                err_msg = (
                    f"Audio byteCount mismatch for segment {seg.segment_id}: expected {exp_b} bytes, got {act_b} bytes"
                    if exp_b > 0
                    else f"Empty audio file ({act_b} bytes) for segment {seg.segment_id}"
                )
                _record_unreadable_file(
                    stats,
                    bad_p,
                    ValueError(err_msg),
                    seen_unreadable,
                )
            elif first_access_error is not None:
                bad_p, acc_exc = first_access_error
                stub = _icloud_stub_for(bad_p)
                stub_is_file, stub_err = _safe_is_file(stub)
                if stub_err is not None:
                    _record_unreadable_file(stats, stub, stub_err, seen_unreadable)
                elif stub_is_file:
                    _record_pending_stub(stats, stub, seen_stubs)
                else:
                    _record_unreadable_file(stats, bad_p, acc_exc, seen_unreadable)

    raw_pending_stub_paths: list[str] = list(stats.get("_pending_stub_paths") or ())
    if raw_pending_stub_paths:
        # Retain one representative affected path per selected root (and per unmatched parent)
        # separately from the 5-item display sample cap so multi-root download guidance never
        # misses another cloud provider after the first 5 stubs.
        affected_pending_paths: list[str] = []
        seen_affected_buckets: set[str] = set()
        root_prefixes: list[tuple[str, str, str]] = []
        for r_dir, (r_res, _r_ident) in zip(valid_selected_roots, resolved_valid_selected_roots):
            r_str = str(r_dir)
            root_prefixes.append((r_str, r_str.rstrip(os.sep) + os.sep, r_res.rstrip(os.sep) + os.sep))
        for p_str in raw_pending_stub_paths:
            bucket: str | None = None
            for r_str, r_pref, r_res_pref in root_prefixes:
                if p_str == r_str or p_str.startswith(r_pref) or p_str.startswith(r_res_pref):
                    bucket = f"root:{r_str}"
                    break
            if bucket is None:
                bucket = f"other:{'icloud' if _is_icloud_drive_path(p_str) else os.path.dirname(p_str)}"
            if bucket not in seen_affected_buckets:
                seen_affected_buckets.add(bucket)
                affected_pending_paths.append(p_str)
        stats["pending_download_affected_paths"] = affected_pending_paths
    stats.pop("_incomplete_paths_set", None)
    stats.pop("_entry_only_incomplete_set", None)
    stats.pop("_unpaired_prefixes_set", None)
    stats.pop("_pending_stub_paths", None)

    all_protected_source_roots: list[str] = []
    seen_protected_roots: set[str] = set()

    def _add_protected_root(raw_root: Any) -> None:
        if not raw_root:
            return
        try:
            p_raw = Path(raw_root)
            for cand in (str(p_raw), str(p_raw.expanduser())):
                if cand and cand not in seen_protected_roots:
                    seen_protected_roots.add(cand)
                    all_protected_source_roots.append(cand)
            norm_r = _normalize_resolved_path(p_raw)
            if norm_r and norm_r not in seen_protected_roots:
                seen_protected_roots.add(norm_r)
                all_protected_source_roots.append(norm_r)
        except Exception:
            s_val = str(raw_root)
            if s_val and s_val not in seen_protected_roots:
                seen_protected_roots.add(s_val)
                all_protected_source_roots.append(s_val)

    for req_d in directories:
        _add_protected_root(req_d)
    for key_r in ("scan_time_roots", "scanned_dirs", "requested_dirs", "missing_dirs"):
        for r_item in (stats.get(key_r) or ()):
            _add_protected_root(r_item)
    for item_u in (stats.get("unreadable_dirs") or ()):
        if isinstance(item_u, dict) and item_u.get("path"):
            _add_protected_root(item_u["path"])
    for item_unavail in (stats.get("unavailable_roots") or ()):
        if isinstance(item_unavail, dict) and item_unavail.get("path"):
            _add_protected_root(item_unavail["path"])

    grouped: dict[str, list[SegmentRecord]] = {}
    for seg in by_key.values():
        if all_protected_source_roots:
            seg.protected_source_roots = list(all_protected_source_roots)
        grouped.setdefault(seg.group_id, []).append(seg)

    groups: list[RecordingGroup] = []
    for gid, segs in grouped.items():
        groups.append(RecordingGroup(group_id=gid, segments=_order_group_segments(segs)))
    groups.sort(key=lambda g: g.started_at_ms)
    return groups, stats


# ---------------------------------------------------------------------------
# Model Resolution & Zero-API Download
# ---------------------------------------------------------------------------


def default_models_dir() -> Path:
    if env := os.environ.get("RFA_MODELS_DIR"):
        return Path(env).expanduser()
    return DEFAULT_CACHE_ROOT / "models"


def default_transcript_cache_dir() -> Path:
    if env := os.environ.get("RFA_TRANSCRIPTS_DIR"):
        return Path(env).expanduser()
    return DEFAULT_CACHE_ROOT / "transcripts"


def default_voiceprints_path() -> Path:
    if env := os.environ.get("RFA_VOICEPRINTS_PATH"):
        return Path(env).expanduser()
    return DEFAULT_CACHE_ROOT / "voiceprints.json"


def resolve_model_paths(models_dir: Path | None = None) -> dict[str, Any]:
    primary = (models_dir or default_models_dir()).expanduser()
    search_roots = [primary]
    if CONTEXT_HUB_MODELS_DIR != primary and CONTEXT_HUB_MODELS_DIR.is_dir():
        search_roots.append(CONTEXT_HUB_MODELS_DIR)

    sv_model: Path | None = None
    sv_tokens: Path | None = None
    vad_path: Path | None = None
    embed_model: Path | None = None

    for root in search_roots:
        if sv_model is None:
            for dname in SENSEVOICE_FALLBACK_DIRS:
                cand = root / dname
                tokens = cand / "tokens.txt"
                model = cand / "model.int8.onnx"
                if not model.is_file():
                    model = cand / "model.onnx"
                if model.is_file() and tokens.is_file():
                    sv_model, sv_tokens = model, tokens
                    break
        if vad_path is None and (root / "silero_vad.onnx").is_file():
            vad_path = root / "silero_vad.onnx"
        if embed_model is None:
            cand = root / SPEAKER_EMBED_NAME
            if cand.is_file():
                embed_model = cand

    return {
        "models_dir": str(primary),
        "sensevoice_ready": sv_model is not None and sv_tokens is not None,
        "sensevoice_model": str(sv_model) if sv_model else None,
        "sensevoice_tokens": str(sv_tokens) if sv_tokens else None,
        "silero_vad_ready": vad_path is not None,
        "silero_vad_path": str(vad_path) if vad_path else None,
        "diarization_ready": embed_model is not None,
        "embedding_model": str(embed_model) if embed_model else None,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(256 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> None:
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected_sha256}, got {actual}. "
            "Refusing to load unverified model artifact."
        )


def _download_file(url: str, destination: Path, *, expected_sha256: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "record-for-agent-skill/0.2"})
    print(f"Downloading {url} -> {destination.name} ...", file=sys.stderr, flush=True)
    try:
        hasher = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(256 * 1024):
                hasher.update(chunk)
                out.write(chunk)
        actual = hasher.hexdigest()
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"SHA-256 mismatch for {destination.name}: expected {expected_sha256}, got {actual}. "
                "Download rejected."
            )
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def _safe_extract_tar_bz2(archive_path: Path, root: Path) -> None:
    resolved_root = root.resolve()
    with tarfile.open(archive_path, "r:bz2") as tar:
        members = []
        for member in tar.getmembers():
            target = (root / member.name).resolve()
            if not target.is_relative_to(resolved_root):
                raise ValueError(f"Unsafe tar member path: {member.name}")
            members.append(member)
        if sys.version_info >= (3, 12):
            tar.extractall(root, members=members, filter="data")
        else:
            tar.extractall(root, members=members)


def download_models(models_dir: Path | None = None, *, include_diarization: bool = True) -> dict[str, Any]:
    root = (models_dir or default_models_dir()).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    status = resolve_model_paths(root)

    if not status["sensevoice_ready"]:
        archive = root / f"{SENSEVOICE_DIR_NAME}.tar.bz2"
        _download_file(SENSEVOICE_URL, archive, expected_sha256=SENSEVOICE_SHA256)
        try:
            _safe_extract_tar_bz2(archive, root)
        finally:
            archive.unlink(missing_ok=True)

    if not status["silero_vad_ready"]:
        _download_file(SILERO_VAD_URL, root / "silero_vad.onnx", expected_sha256=SILERO_VAD_SHA256)

    if include_diarization and not status["diarization_ready"]:
        _download_file(SPEAKER_EMBED_URL, root / SPEAKER_EMBED_NAME, expected_sha256=SPEAKER_EMBED_SHA256)

    return resolve_model_paths(root)


# ---------------------------------------------------------------------------
# Voiceprint Clustering & Cross-Day Voiceprint Registry (Pure NumPy)
# ---------------------------------------------------------------------------


def speaker_index_to_label(index: int) -> str:
    if 0 <= index < 26:
        return f"Speaker {chr(ord('A') + index)}"
    return f"Speaker {index + 1}"


def _l2_normalize(vec: Any) -> Any:
    import numpy as np

    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None
    return arr / norm


def load_voiceprints(path: Path | None = None) -> dict[str, dict[str, Any]]:
    vp_path = (path or default_voiceprints_path()).expanduser()
    if not vp_path.is_file():
        return {}
    try:
        data = json.loads(vp_path.read_text(encoding="utf-8"))
        speakers = data.get("speakers") if isinstance(data, dict) else None
        return speakers if isinstance(speakers, dict) else {}
    except Exception:
        return {}


def save_voiceprints(speakers: dict[str, dict[str, Any]], path: Path | None = None) -> Path:
    vp_path = (path or default_voiceprints_path()).expanduser()
    vp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = vp_path.with_suffix(".json.tmp")
    payload = {"schema_version": 1, "speakers": speakers}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(vp_path)
    return vp_path


def cluster_utterance_embeddings(
    utterances: list[dict[str, Any]],
    embeddings: list[Any],
    *,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    num_speakers: int | None = None,
    min_cluster_duration: float = MIN_CLUSTER_DURATION_S,
    voiceprints: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Dual-Factor-friendly Average-Linkage Cosine Clustering on 3D-Speaker embeddings.

    1. Excludes `<|BGM|>` / non-speech events and short `<1.2s` interjections from cluster
       formation so background ads and brief "嗯/对" replies never fragment speakers.
    2. Clusters clean speech embeddings via exact average-linkage cosine similarity
       (either automatically down to `sim_threshold`, or constrained to LLM-estimated `num_speakers`).
    3. Backfills short turns by nearest cluster centroid (cos_sim >= 0.25) or adjacent turn.
    4. Emits rich acoustic evidence (`cluster_similarity_matrix`, `voiceprint_matches`,
       per-utterance `sim_to_prev` & `speaker_confidence`) so an LLM combines voiceprint +
       conversational semantics rather than blindly trusting acoustics alone.
    """
    import numpy as np

    n = len(utterances)
    if n == 0:
        return {
            "speaker_count": 0,
            "diarized": False,
            "sim_threshold": sim_threshold,
            "forced_num_speakers": num_speakers,
            "speakers": {},
            "cluster_similarity_matrix": {},
            "utterances": [],
        }

    norm_embs: list[Any] = [
        _l2_normalize(embeddings[i]) if i < len(embeddings) and embeddings[i] is not None else None
        for i in range(n)
    ]

    # Select clean speech utterances for cluster formation
    seed_indices: list[int] = []
    for i, utt in enumerate(utterances):
        dur = float(utt.get("end", 0.0)) - float(utt.get("start", 0.0))
        event = str(utt.get("event") or "Speech")
        if norm_embs[i] is not None and dur >= min_cluster_duration and event not in NON_SPEECH_EVENTS:
            seed_indices.append(i)

    # Relax duration threshold if entire recording is made of brief turns
    if not seed_indices:
        for i, utt in enumerate(utterances):
            event = str(utt.get("event") or "Speech")
            if norm_embs[i] is not None and event not in NON_SPEECH_EVENTS:
                seed_indices.append(i)

    if not seed_indices:
        cleaned = [dict(u, speaker=None, speaker_confidence=None, sim_to_prev=None) for u in utterances]
        return {
            "speaker_count": 0,
            "diarized": False,
            "sim_threshold": sim_threshold,
            "forced_num_speakers": num_speakers,
            "speakers": {},
            "cluster_similarity_matrix": {},
            "utterances": cleaned,
        }

    # Build pairwise cosine similarity matrix across seed utterances
    m = len(seed_indices)
    mat = np.stack([norm_embs[i] for i in seed_indices], axis=0)
    sim_matrix = mat @ mat.T  # shape (m, m), values in [-1, 1]

    # Average-linkage agglomerative clustering
    clusters: list[list[int]] = [[k] for k in range(m)]
    target_k = max(1, int(num_speakers)) if num_speakers is not None and num_speakers > 0 else None

    if target_k == 1:
        clusters = [list(range(m))]
    else:
        while len(clusters) > 1:
            best_pair: tuple[int, int] | None = None
            best_sim = -2.0
            c_count = len(clusters)
            for a in range(c_count):
                idx_a = clusters[a]
                for b in range(a + 1, c_count):
                    idx_b = clusters[b]
                    avg_sim = float(sim_matrix[np.ix_(idx_a, idx_b)].mean())
                    if avg_sim > best_sim:
                        best_sim = avg_sim
                        best_pair = (a, b)
            if best_pair is None:
                break
            if target_k is not None:
                if len(clusters) <= target_k:
                    break
            else:
                if best_sim < sim_threshold:
                    break
            a, b = best_pair
            clusters[a] = clusters[a] + clusters[b]
            clusters.pop(b)

        # Secondary centroid-linkage pass in auto mode:
        # Averaging noisy phone utterances into centroids cancels channel noise, so merge any two
        # clusters whose L2-normalized centroids still have cosine similarity >= sim_threshold + 0.05
        # (or absorb tiny <=2-utterance fragments into a major cluster if centroid sim >= 0.28).
        if target_k is None and len(clusters) > 1:
            def _centroid(member_ks: list[int]) -> Any:
                return _l2_normalize(np.stack([norm_embs[seed_indices[k]] for k in member_ks], axis=0).mean(axis=0))

            changed = True
            while changed and len(clusters) > 1:
                changed = False
                c_vecs = [_centroid(c) for c in clusters]
                best_pair = None
                best_sim = -2.0
                for a in range(len(clusters)):
                    for b in range(a + 1, len(clusters)):
                        if c_vecs[a] is None or c_vecs[b] is None:
                            continue
                        s = float(np.dot(c_vecs[a], c_vecs[b]))
                        is_tiny_vs_major = (len(clusters[a]) <= 2 and len(clusters[b]) >= 4) or (
                            len(clusters[b]) <= 2 and len(clusters[a]) >= 4
                        )
                        cutoff = max(0.26, sim_threshold - 0.07) if is_tiny_vs_major else (sim_threshold + 0.05)
                        if s >= cutoff and s > best_sim:
                            best_sim = s
                            best_pair = (a, b)
                if best_pair is not None:
                    a, b = best_pair
                    clusters[a] = clusters[a] + clusters[b]
                    clusters.pop(b)
                    changed = True

    # Sort clusters by earliest appearance in the session
    clusters.sort(key=lambda c: min(seed_indices[k] for k in c))

    # Compute L2-normalized cluster centroids
    centroids: list[Any] = []
    seed_cluster_map: dict[int, int] = {}
    for cid, member_ks in enumerate(clusters):
        vecs = np.stack([norm_embs[seed_indices[k]] for k in member_ks], axis=0)
        c_vec = _l2_normalize(vecs.mean(axis=0))
        centroids.append(c_vec)
        for k in member_ks:
            seed_cluster_map[seed_indices[k]] = cid

    # Assign all utterances (seed turns keep their cluster; short turns backfill by centroid or neighbor)
    assigned_cid: list[int | None] = [None] * n
    assigned_conf: list[float | None] = [None] * n
    for i, utt in enumerate(utterances):
        event = str(utt.get("event") or "Speech")
        if event in NON_SPEECH_EVENTS:
            continue
        if i in seed_cluster_map:
            cid = seed_cluster_map[i]
            assigned_cid[i] = cid
            if norm_embs[i] is not None and centroids[cid] is not None:
                assigned_conf[i] = round(float(np.dot(norm_embs[i], centroids[cid])), 3)
        elif norm_embs[i] is not None:
            sims = [float(np.dot(norm_embs[i], c)) if c is not None else -1.0 for c in centroids]
            best_cid = int(np.argmax(sims))
            best_sim = sims[best_cid]
            if best_sim >= 0.25 or len(centroids) == 1:
                assigned_cid[i] = best_cid
                assigned_conf[i] = round(best_sim, 3)

    # Neighbor fallback for ultra-short speech turns without reliable embedding match
    for i, utt in enumerate(utterances):
        event = str(utt.get("event") or "Speech")
        if event in NON_SPEECH_EVENTS or assigned_cid[i] is not None or utt.get("source") == "existing":
            continue
        nearest_cid = None
        nearest_gap = 4.0
        start_i = float(utt.get("start", 0.0))
        for j in range(n):
            if assigned_cid[j] is None:
                continue
            gap = abs(float(utterances[j].get("start", 0.0)) - start_i)
            if gap < nearest_gap:
                nearest_gap = gap
                nearest_cid = assigned_cid[j]
        if nearest_cid is not None:
            assigned_cid[i] = nearest_cid
            assigned_conf[i] = None

    # Pairwise cluster similarity matrix (for LLM cross-checking)
    cluster_sim: dict[str, dict[str, float]] = {}
    for a in range(len(centroids)):
        la = speaker_index_to_label(a)
        cluster_sim[la] = {}
        for b in range(len(centroids)):
            lb = speaker_index_to_label(b)
            if centroids[a] is not None and centroids[b] is not None:
                cluster_sim[la][lb] = round(float(np.dot(centroids[a], centroids[b])), 3)

    # Match cluster centroids against enrolled cross-day voiceprints
    vp_db = voiceprints if voiceprints is not None else load_voiceprints()
    vp_vecs: dict[str, Any] = {}
    for name, info in vp_db.items():
        if isinstance(info, dict) and isinstance(info.get("embedding"), list):
            v = _l2_normalize(info["embedding"])
            if v is not None:
                vp_vecs[name] = v

    speakers_summary: dict[str, dict[str, Any]] = {}
    for cid, c_vec in enumerate(centroids):
        label = speaker_index_to_label(cid)
        member_indices = [i for i in range(n) if assigned_cid[i] == cid]
        total_dur = sum(float(utterances[i].get("end", 0.0)) - float(utterances[i].get("start", 0.0)) for i in member_indices)
        # Representative quote: longest clean utterance from this cluster
        rep_quote = None
        if member_indices:
            best_i = max(member_indices, key=lambda i: len(str(utterances[i].get("text") or "")))
            rep_quote = {
                "start": utterances[best_i].get("start"),
                "text": str(utterances[best_i].get("text") or "")[:120],
            }

        matches: list[dict[str, Any]] = []
        suggested_name = None
        if c_vec is not None and vp_vecs:
            scored = sorted(
                ((name, float(np.dot(c_vec, v))) for name, v in vp_vecs.items() if v.shape == c_vec.shape),
                key=lambda kv: kv[1],
                reverse=True,
            )
            if scored:
                matches = [{"name": name, "similarity": round(score, 3)} for name, score in scored[:3]]
                top_name, top_score = scored[0]
                second_score = scored[1][1] if len(scored) > 1 else -1.0
                if top_score >= VOICEPRINT_MATCH_THRESHOLD and (top_score - second_score) >= VOICEPRINT_MATCH_MARGIN:
                    suggested_name = top_name

        speakers_summary[label] = {
            "utterance_count": len(member_indices),
            "duration_seconds": round(total_dur, 1),
            "suggested_name": suggested_name,
            "voiceprint_matches": matches,
            "representative_quote": rep_quote,
        }

    # Attach final labels + consecutive similarity cue (`sim_to_prev`) to each utterance
    enriched: list[dict[str, Any]] = []
    prev_emb = None
    for i, utt in enumerate(utterances):
        item = dict(utt)
        cid = assigned_cid[i]
        event = str(utt.get("event") or "Speech")
        if event in NON_SPEECH_EVENTS:
            item["speaker"] = None
            item["speaker_confidence"] = None
            item["sim_to_prev"] = None
        else:
            item["speaker"] = speaker_index_to_label(cid) if cid is not None else None
            item["speaker_confidence"] = assigned_conf[i]
            if norm_embs[i] is not None and prev_emb is not None:
                item["sim_to_prev"] = round(float(np.dot(norm_embs[i], prev_emb)), 3)
            else:
                item["sim_to_prev"] = None
            prev_emb = norm_embs[i]
        enriched.append(item)

    return {
        "speaker_count": len(centroids),
        "diarized": True,
        "sim_threshold": sim_threshold,
        "forced_num_speakers": target_k,
        "speakers": speakers_summary,
        "cluster_similarity_matrix": cluster_sim,
        "utterances": enriched,
    }


# ---------------------------------------------------------------------------
# Audio Decode & Original-Language ASR + 3D-Speaker Embedding Pipeline
# ---------------------------------------------------------------------------


class LocalDecodeEnvironmentError(RuntimeError):
    """Raised for host/environment decode failures (missing decoder, full/unwritable temp volume,
    resource exhaustion) that must abort the run rather than blaming the source recording."""


class AudioDecodeTimeoutError(RuntimeError):
    """Raised when an audio decoder times out (e.g. slow network/WebDAV storage) so callers
    treat the failure as transient/retryable rather than corrupt source audio."""


def _wav_has_unknown_data_length(audio_path: Path) -> bool:
    """Return True when a RIFF WAVE file uses the `0xffffffff` unknown-length streaming sentinel on its `data` chunk."""
    try:
        with audio_path.open("rb") as f:
            riff_hdr = f.read(12)
            if len(riff_hdr) < 12 or riff_hdr[0:4] != b"RIFF" or riff_hdr[8:12] != b"WAVE":
                return False
            for _ in range(128):
                ch_hdr = f.read(8)
                if len(ch_hdr) < 8:
                    return False
                ch_id = ch_hdr[0:4]
                ch_size = int.from_bytes(ch_hdr[4:8], "little")
                if ch_id == b"data":
                    return ch_size == 0xFFFFFFFF
                # RIFF chunks are word-aligned (padded by 1 byte if odd size).
                skip = ch_size + (ch_size & 1)
                f.seek(skip, os.SEEK_CUR)
    except OSError:
        return False
    return False


def _is_local_decoder_stderr_resource_error(stderr_text: str, temp_wav_path: Path) -> bool:
    lower = stderr_text.lower()
    if any(
        needle in lower
        for needle in (
            "no space left on device",
            "read-only file system",
            "disk quota exceeded",
            "cannot allocate memory",
            "too many open files",
            "not enough space",
        )
    ):
        return True
    temp_str = str(temp_wav_path).lower()
    if temp_str and temp_str in lower and any(
        needle in lower for needle in ("permission denied", "operation not permitted", "no such file or directory")
    ):
        return True
    return False


def _has_riff_wave_header(audio_path: Path) -> bool:
    try:
        with open(audio_path, "rb") as f:
            head = f.read(12)
        return len(head) == 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    except OSError:
        return False


def _is_dir_at_or_within_source_dirs(
    cand_dir: Path,
    source_dirs: Iterable[Path | str],
) -> Path | None:
    """Return the first source directory `src` such that `cand_dir` is AT or INSIDE `src`
    (including across symlinks, case-insensitive aliases, and not-yet-created subdirectories),
    else `None`. A strict ancestor of `src` (e.g. system `/tmp` when a source lives at
    `/tmp/test/sync`) is allowed because flat temp files created directly inside `cand_dir`
    never enter `src`."""
    cand_real, cand_anc, _cand_deep_id, _cand_deep_path, _cand_tail = _path_ancestors_and_missing_tail(cand_dir)
    for src in source_dirs:
        src_path = Path(src).expanduser()
        src_real, _src_anc, src_deep_id, src_deep_path, src_tail = _path_ancestors_and_missing_tail(src_path)
        try:
            common = os.path.commonpath([cand_real, src_real])
        except ValueError:
            common = None
        if common is not None and common == src_real:
            return src_path
        if src_deep_id is not None and src_deep_id in cand_anc:
            if not src_tail:
                return src_path
            _, cand_rel_below = cand_anc[src_deep_id]
            ci = _is_dir_case_insensitive(src_deep_path) if src_deep_path is not None else False
            c_cmp = tuple(p.casefold() for p in cand_rel_below) if ci else cand_rel_below
            s_cmp = tuple(p.casefold() for p in src_tail) if ci else src_tail
            if c_cmp[: len(s_cmp)] == s_cmp:
                return src_path
    return None


def _resolve_safe_decode_scratch_dir(
    protected_roots: Iterable[Path | str] | None = None,
) -> Path:
    """Return an existing writable directory verified NOT to be at or inside any protected
    recording source root so temporary audio snapshots and decoded PCM outputs never write into
    a synced recording folder even when `TMPDIR` points inside one."""
    all_protected: list[Path | str] = [DEFAULT_ICLOUD_DRIVE_DIR, DEFAULT_LEGACY_INBOX_DIR]
    if protected_roots:
        for r in protected_roots:
            if r:
                all_protected.append(r)

    candidates: list[tuple[Path, bool]] = []
    # Never call `tempfile.gettempdir()` before checking containment: on a fresh process
    # (`tempfile.tempdir is None`), stdlib `gettempdir()` writes and deletes a probe file inside
    # `TMPDIR`, which would violate the read-only source guarantee if `TMPDIR` points into a
    # recording folder. Inspect env/cached paths read-only first, then verify writability only
    # after confirming the directory lies outside every protected source root.
    if tempfile.tempdir is not None:
        try:
            candidates.append((Path(os.fsdecode(tempfile.tempdir)), False))
        except Exception:
            pass
    else:
        for env_key in ("TMPDIR", "TEMP", "TMP"):
            env_val = os.environ.get(env_key)
            if env_val:
                candidates.append((Path(env_val), False))
    try:
        candidates.append((default_transcript_cache_dir() / ".tmp-decode", True))
    except Exception:
        pass
    if os.name == "posix":
        for fb_str in ("/tmp", "/var/tmp", "/usr/tmp"):
            candidates.append((Path(fb_str), False))
    elif os.name == "nt":
        for env_key in ("LOCALAPPDATA", "USERPROFILE"):
            env_val = os.environ.get(env_key)
            if env_val:
                candidates.append((Path(env_val) / "Temp", False))

    for cand, needs_mkdir in candidates:
        try:
            if _is_dir_at_or_within_source_dirs(cand, all_protected) is not None:
                continue
            if needs_mkdir:
                cand.mkdir(parents=True, exist_ok=True, mode=0o700)
            elif not cand.is_dir():
                continue
            if _is_dir_at_or_within_source_dirs(cand, all_protected) is not None:
                continue
            if not os.access(cand, os.W_OK | os.X_OK):
                continue
            return cand
        except OSError:
            continue
    raise LocalDecodeEnvironmentError(
        "Temporary decode directory overlaps a protected recording source directory; "
        "set TMPDIR or RFA_TRANSCRIPTS_DIR outside recording sources."
    )


_DECODE_PROTECTED_ROOTS_LOCAL = threading.local()


def _current_decode_protected_roots() -> list[Path | str] | None:
    stack = getattr(_DECODE_PROTECTED_ROOTS_LOCAL, "stack", None)
    if stack:
        return list(stack[-1])
    return None


def decode_audio_to_pcm16k(
    audio_path: Path,
    *,
    format_hint: str | None = None,
    protected_roots: Iterable[Path | str] | None = None,
) -> tuple[Any, int]:
    """Decode `.m4a`/`.caf`/`.wav`/`.aac` into 16 kHz mono float32 numpy array."""
    import numpy as np

    is_wav_candidate = (
        audio_path.suffix.lower() == ".wav"
        or (isinstance(format_hint, str) and format_hint.lower() == ".wav")
        or _has_riff_wave_header(audio_path)
    )
    if is_wav_candidate:
        unknown_length_stream = _wav_has_unknown_data_length(audio_path)
        try:
            with wave.open(str(audio_path), "rb") as wf:
                expected_frames = wf.getnframes()
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate()
                frame_size = channels * sampwidth
                expected_bytes = expected_frames * frame_size
                if channels == 1 and sampwidth == 2 and rate == 16000:
                    chunks: list[bytes] = []
                    read_bytes = 0
                    chunk_frames = max(1, (256 * 1024) // frame_size)
                    if unknown_length_stream:
                        while True:
                            chunk = wf.readframes(chunk_frames)
                            if not chunk:
                                break
                            chunks.append(chunk)
                            read_bytes += len(chunk)
                        if read_bytes % frame_size != 0:
                            raise RuntimeError(
                                f"Truncated WAV audio (partial trailing sample in {read_bytes} PCM bytes): {audio_path.name}"
                            )
                    else:
                        remaining = expected_frames
                        while remaining > 0:
                            chunk = wf.readframes(min(chunk_frames, remaining))
                            if not chunk:
                                break
                            chunks.append(chunk)
                            read_bytes += len(chunk)
                            frames_read = len(chunk) // frame_size
                            if frames_read <= 0:
                                break
                            remaining -= frames_read
                        if expected_frames > 0 and read_bytes < expected_bytes:
                            raise RuntimeError(
                                f"Truncated WAV audio ({read_bytes} of {expected_bytes} PCM bytes): {audio_path.name}"
                            )
                    raw = b"".join(chunks)
                    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, 16000
                # Validate non-native WAV completeness in bounded 256 KB chunks so large
                # multi-channel/high-rate WAVs are never buffered entirely in memory.
                # Unknown-length (`0xffffffff`) streaming WAVs are forwarded cleanly to the decoder.
                if not unknown_length_stream and expected_frames > 0 and frame_size > 0:
                    read_bytes = 0
                    chunk_frames = max(1, (256 * 1024) // frame_size)
                    remaining = expected_frames
                    while remaining > 0:
                        chunk = wf.readframes(min(chunk_frames, remaining))
                        if not chunk:
                            break
                        read_bytes += len(chunk)
                        frames_read = len(chunk) // frame_size
                        if frames_read <= 0:
                            break
                        remaining -= frames_read
                    if read_bytes < expected_bytes:
                        raise RuntimeError(
                            f"Truncated WAV audio ({read_bytes} of {expected_bytes} PCM bytes): {audio_path.name}"
                        )
        except wave.Error:
            pass

    active_protected = (
        list(protected_roots)
        if protected_roots is not None
        else _current_decode_protected_roots()
    )
    eff_protected = active_protected if active_protected is not None else [audio_path.parent]
    scratch_dir = _resolve_safe_decode_scratch_dir(eff_protected)
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".wav",
            prefix="rfa-pcm-",
            dir=str(scratch_dir),
            delete=False,
        ) as tmp:
            wav_path = Path(tmp.name)
    except OSError as exc:
        raise LocalDecodeEnvironmentError(
            f"Local temporary storage error while preparing audio decode: {exc}"
        ) from exc

    try:
        afconvert = shutil.which("afconvert")
        ffmpeg = shutil.which("ffmpeg")
        if afconvert:
            cmd = [afconvert, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(audio_path), str(wav_path)]
        elif ffmpeg:
            cmd = [ffmpeg, "-y", "-v", "error", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav_path)]
        else:
            raise LocalDecodeEnvironmentError("Neither macOS `afconvert` nor `ffmpeg` is available to decode audio.")

        sub_env = dict(os.environ)
        sub_env["TMPDIR"] = str(scratch_dir)
        sub_env["TEMP"] = str(scratch_dir)
        sub_env["TMP"] = str(scratch_dir)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=sub_env)
        except OSError as exc:
            raise LocalDecodeEnvironmentError(
                f"Failed to launch local audio decoder `{cmd[0]}`: {exc}"
            ) from exc
        if proc.returncode != 0:
            err_excerpt = proc.stderr.strip()[:240]
            if _is_local_decoder_stderr_resource_error(proc.stderr, wav_path):
                raise LocalDecodeEnvironmentError(
                    f"Local decoder storage/resource failure ({proc.returncode}): {err_excerpt}"
                )
            raise RuntimeError(f"Audio decode failed ({proc.returncode}): {err_excerpt}")

        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
            return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, sr
    finally:
        wav_path.unlink(missing_ok=True)


def _is_environment_decode_error(exc: BaseException) -> bool:
    if isinstance(exc, (LocalDecodeEnvironmentError, MemoryError)):
        return True
    if isinstance(exc, RuntimeError) and "Neither macOS `afconvert` nor `ffmpeg`" in str(exc):
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (
        errno.ENOSPC,
        errno.EDQUOT,
        errno.EROFS,
        errno.EMFILE,
        errno.ENFILE,
        errno.ENOMEM,
    ):
        return True
    return False


def _snapshot_and_hash_loose_audio_fd(
    src_fd: int,
    dst_path: Path,
    *,
    source_path: Path,
    max_bytes: int | None = None,
) -> tuple[str, int]:
    """Stream bytes once from an already-open verified loose-audio FD into a private temporary
    snapshot file, returning `(sha256_hex_lower, bytes_copied)` for the exact bytes written."""
    hasher = hashlib.sha256()
    total_copied = 0
    try:
        dst = open(dst_path, "wb")
    except OSError as exc:
        raise LocalDecodeEnvironmentError(
            f"Local temporary storage error snapshotting {source_path.name}: {exc}"
        ) from exc
    try:
        while True:
            chunk = os.read(src_fd, 256 * 1024)
            if not chunk:
                break
            try:
                dst.write(chunk)
            except OSError as exc:
                raise LocalDecodeEnvironmentError(
                    f"Local temporary storage error snapshotting {source_path.name}: {exc}"
                ) from exc
            hasher.update(chunk)
            total_copied += len(chunk)
            if max_bytes is not None and total_copied > max_bytes:
                break
    finally:
        try:
            dst.close()
        except OSError as exc:
            raise LocalDecodeEnvironmentError(
                f"Local temporary storage error closing snapshot for {source_path.name}: {exc}"
            ) from exc
    return hasher.hexdigest().lower(), total_copied


def decode_segment_audio(seg: SegmentRecord) -> tuple[Any, int] | None:
    expected_sha = (seg.sha256 or "").strip().lower()
    env_decode_error: BaseException | None = None
    timeout_decode_error: AudioDecodeTimeoutError | None = None
    last_decode_error: RuntimeError | None = None
    integrity_error: dict[str, Any] | None = None
    setattr(seg, "_last_integrity_error", None)

    def _expected_bytes_for_loose(cand: Path) -> set[int]:
        return _expected_byte_set_for_loose(seg, cand)

    def _expected_bytes_for_zip(zpath: Path, member: str) -> set[int]:
        return _expected_byte_set_for_zip(seg, zpath, member)

    # 1. Try every discovered loose audio copy (across all selected roots) before falling back to ZIP.
    loose_candidates: list[Path] = []
    if seg.audio_path is not None:
        loose_candidates.append(seg.audio_path)
    loose_candidates.extend(seg.alternate_audio_paths)

    for cand_path in loose_candidates:
        read_path, bind_err = _resolve_verified_loose_audio_read_target(seg, cand_path)
        if bind_err is not None:
            if integrity_error is None:
                integrity_error = bind_err
            continue
        if read_path is None:
            continue
        binding = seg.audio_verified_targets.get(cand_path)
        has_binding = binding is not None
        verified_ident = binding[1] if binding is not None else None
        is_file_ok, is_file_err = _safe_is_file(read_path)
        if is_file_err is not None:
            if _is_environment_decode_error(is_file_err):
                env_decode_error = LocalDecodeEnvironmentError(
                    f"Local environment error accessing {cand_path.name}: {is_file_err}"
                )
            elif integrity_error is None:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": _classify_os_error(is_file_err),
                    "error": str(is_file_err),
                }
            continue
        if not is_file_ok or is_dataless_file(read_path):
            continue

        # Open once (with `O_NOFOLLOW` when bound), verify FD identity/dataless/size, stream into a
        # private owner-only temporary snapshot while computing SHA-256, and decode that EXACT
        # snapshot so a concurrent parent-directory swap can never feed different bytes to the
        # decoder than the bytes that passed SHA-256 verification.
        open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        if has_binding and hasattr(os, "O_NOFOLLOW"):
            open_flags |= os.O_NOFOLLOW
        cand_expected_bytes = _expected_bytes_for_loose(cand_path)
        cand_max_expected = max(cand_expected_bytes) if cand_expected_bytes else None
        snapshot_path: Path | None = None
        src_fd = -1
        try:
            try:
                src_fd = os.open(str(read_path), open_flags)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(cand_path),
                        "reason": "audio_identity_changed_after_discovery",
                        "error": f"Audio file became a symlink during open: {read_path}",
                    }
                elif _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error opening {cand_path.name}: {exc}"
                    )
                elif not (isinstance(exc, FileNotFoundError) and _safe_is_file(_icloud_stub_for(cand_path))[0]):
                    if integrity_error is None:
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": str(cand_path),
                            "reason": _classify_os_error(exc),
                            "error": str(exc),
                        }
                continue

            try:
                st_before = os.fstat(src_fd)
            except OSError as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error stat'ing {cand_path.name}: {exc}"
                    )
                elif integrity_error is None:
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(cand_path),
                        "reason": _classify_os_error(exc),
                        "error": str(exc),
                    }
                continue

            if not stat.S_ISREG(st_before.st_mode):
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "audio_identity_changed_after_discovery",
                    "error": f"Audio file is not a regular file: {read_path}",
                }
                continue
            if _stat_is_dataless(st_before):
                continue
            if verified_ident is not None and (int(st_before.st_dev), int(st_before.st_ino)) != verified_ident:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "audio_identity_changed_after_discovery",
                    "error": f"Verified audio file identity changed before decode: {read_path}",
                }
                continue
            if cand_expected_bytes and st_before.st_size not in cand_expected_bytes:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "byte_count_mismatch",
                    "expected_bytes": min(cand_expected_bytes),
                    "actual_bytes": st_before.st_size,
                }
                continue

            seg_protected_roots: list[Path | str] = [r for r, _ in seg.allowed_audio_roots]
            seg_protected_roots.extend(seg.protected_source_roots)
            ambient_protected = _current_decode_protected_roots()
            if ambient_protected:
                seg_protected_roots.extend(ambient_protected)
            for p_ref in (
                seg.manifest_path,
                seg.audio_path,
                seg.zip_packet_path,
                cand_path,
                read_path,
                *seg.alternate_manifest_paths,
                *seg.alternate_audio_paths,
                *(zp for zp, _ in seg.alternate_zip_sources),
            ):
                if p_ref is not None:
                    seg_protected_roots.append(p_ref.parent)
            suffix = cand_path.suffix or read_path.suffix or ".m4a"
            try:
                scratch_dir = _resolve_safe_decode_scratch_dir(seg_protected_roots)
                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    prefix="rfa-loose-",
                    dir=str(scratch_dir),
                    delete=False,
                ) as tmp:
                    snapshot_path = Path(tmp.name)
            except LocalDecodeEnvironmentError as exc:
                env_decode_error = exc
                continue
            except OSError as exc:
                env_decode_error = LocalDecodeEnvironmentError(
                    f"Local temporary storage error snapshotting {cand_path.name}: {exc}"
                )
                continue

            try:
                actual_sha, actual_len = _snapshot_and_hash_loose_audio_fd(
                    src_fd,
                    snapshot_path,
                    source_path=cand_path,
                    max_bytes=cand_max_expected,
                )
            except LocalDecodeEnvironmentError as exc:
                env_decode_error = exc
                continue
            except MemoryError as exc:
                env_decode_error = exc
                continue
            except OSError as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error hashing {cand_path.name}: {exc}"
                    )
                elif not (isinstance(exc, FileNotFoundError) and _safe_is_file(_icloud_stub_for(cand_path))[0]):
                    if integrity_error is None:
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": str(cand_path),
                            "reason": _classify_os_error(exc),
                            "error": str(exc),
                        }
                continue

            try:
                st_after_snap = os.fstat(src_fd)
            except OSError as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error verifying {cand_path.name}: {exc}"
                    )
                elif integrity_error is None:
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(cand_path),
                        "reason": _classify_os_error(exc),
                        "error": str(exc),
                    }
                continue
            finally:
                try:
                    os.close(src_fd)
                except OSError:
                    pass
                src_fd = -1

            if _file_fingerprint_stamp(st_after_snap) != _file_fingerprint_stamp(st_before):
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "file_changed_during_decode",
                }
                continue
            if actual_len != st_before.st_size or (cand_expected_bytes and actual_len not in cand_expected_bytes):
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "byte_count_mismatch",
                    "expected_bytes": min(cand_expected_bytes) if cand_expected_bytes else st_before.st_size,
                    "actual_bytes": actual_len,
                }
                continue
            if expected_sha and actual_sha != expected_sha:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "sha256_mismatch",
                    "expected_sha256": expected_sha,
                    "actual_sha256": actual_sha,
                }
                continue
            try:
                stack = getattr(_DECODE_PROTECTED_ROOTS_LOCAL, "stack", None)
                if stack is None:
                    stack = []
                    _DECODE_PROTECTED_ROOTS_LOCAL.stack = stack
                stack.append(seg_protected_roots)
                try:
                    decoded = decode_audio_to_pcm16k(snapshot_path)
                finally:
                    stack.pop()
            except RuntimeError as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = exc
                elif "Truncated WAV audio" in str(exc):
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(cand_path),
                        "reason": "truncated_audio",
                        "detail": str(exc),
                    }
                else:
                    last_decode_error = exc
                continue
            except subprocess.TimeoutExpired as exc:
                timeout_decode_error = AudioDecodeTimeoutError(
                    f"Audio decode timed out for {cand_path.name}: {exc}"
                )
                continue
            except (OSError, wave.Error, EOFError) as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment decode error for {cand_path.name}: {exc}"
                    )
                else:
                    last_decode_error = RuntimeError(f"Audio decode failed for {cand_path.name}: {exc}")
                continue
            # Guard against concurrent replacement or symlink retargeting of the loose file mid-decode:
            # reject decoded PCM if the file mutated or its verified binding changed while reading.
            post_read_path, post_bind_err = _resolve_verified_loose_audio_read_target(seg, cand_path)
            if post_bind_err is not None or post_read_path != read_path:
                integrity_error = post_bind_err or {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "file_changed_during_decode",
                }
                continue
            try:
                st_after = os.lstat(read_path) if has_binding else read_path.stat()
            except OSError as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error verifying {cand_path.name}: {exc}"
                    )
                elif not (isinstance(exc, FileNotFoundError) and _safe_is_file(_icloud_stub_for(cand_path))[0]):
                    if integrity_error is None:
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": str(cand_path),
                            "reason": _classify_os_error(exc),
                            "error": str(exc),
                        }
                continue
            if _file_fingerprint_stamp(st_after) != _file_fingerprint_stamp(st_before):
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(cand_path),
                    "reason": "file_changed_during_decode",
                }
                continue
            setattr(seg, "_last_decoded_sha256", actual_sha)
            setattr(seg, "_last_integrity_error", None)
            return decoded
        finally:
            if src_fd >= 0:
                try:
                    os.close(src_fd)
                except OSError:
                    pass
            if snapshot_path is not None:
                try:
                    snapshot_path.unlink(missing_ok=True)
                except OSError:
                    pass

    # 2. Try every discovered `.ctxaudio.zip` packet copy (verifying declared size & SHA-256).
    zip_candidates: list[tuple[Path, str]] = []
    if seg.zip_packet_path is not None and seg.zip_audio_member:
        zip_candidates.append((seg.zip_packet_path, seg.zip_audio_member))
    zip_candidates.extend(seg.alternate_zip_sources)

    for zip_path, audio_member in zip_candidates:
        read_zip_path, zip_bind_err = _resolve_verified_zip_read_target(seg, zip_path)
        if zip_bind_err is not None:
            if integrity_error is None:
                integrity_error = zip_bind_err
            continue
        if read_zip_path is None:
            continue
        zip_binding = seg.zip_verified_targets.get(zip_path)
        zip_has_binding = zip_binding is not None
        zip_verified_ident = zip_binding[1] if zip_binding is not None else None
        zip_verified_stamp = zip_binding[2] if zip_binding is not None else None
        zip_ok, zip_err = _safe_is_file(read_zip_path)
        if zip_err is not None:
            if _is_environment_decode_error(zip_err):
                env_decode_error = LocalDecodeEnvironmentError(
                    f"Local environment error accessing {zip_path.name}: {zip_err}"
                )
            elif integrity_error is None:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": _classify_os_error(zip_err),
                    "error": str(zip_err),
                }
            continue
        if not zip_ok or is_dataless_file(read_zip_path):
            continue
        zip_open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        if zip_has_binding and hasattr(os, "O_NOFOLLOW"):
            zip_open_flags |= os.O_NOFOLLOW
        zip_expected_bytes = _expected_bytes_for_zip(zip_path, audio_member)
        zip_max_expected = max(zip_expected_bytes) if zip_expected_bytes else None
        actual_zip_sha: str | None = None
        extracted: Path | None = None
        verified_ok = False
        zfd = -1
        try:
            try:
                zfd = os.open(str(read_zip_path), zip_open_flags)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(zip_path),
                        "reason": "zip_identity_changed_after_discovery",
                        "error": f"ZIP packet became a symlink during open: {read_zip_path}",
                    }
                elif _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error opening {zip_path.name}: {exc}"
                    )
                elif integrity_error is None:
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(zip_path),
                        "reason": _classify_os_error(exc),
                        "error": str(exc),
                    }
                continue
            try:
                zip_st_before = os.fstat(zfd)
            except OSError as exc:
                if _is_environment_decode_error(exc):
                    env_decode_error = LocalDecodeEnvironmentError(
                        f"Local environment error accessing {zip_path.name}: {exc}"
                    )
                elif integrity_error is None:
                    integrity_error = {
                        "segment_id": seg.segment_id,
                        "path": str(zip_path),
                        "reason": _classify_os_error(exc),
                        "error": str(exc),
                    }
                continue
            if not stat.S_ISREG(zip_st_before.st_mode):
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": "zip_identity_changed_after_discovery",
                    "error": f"ZIP packet is not a regular file: {read_zip_path}",
                }
                continue
            if _stat_is_dataless(zip_st_before):
                continue
            if zip_verified_ident is not None and (int(zip_st_before.st_dev), int(zip_st_before.st_ino)) != zip_verified_ident:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": "zip_identity_changed_after_discovery",
                    "error": f"ZIP packet identity changed before decode: {read_zip_path}",
                }
                continue
            if zip_verified_stamp is not None and _file_fingerprint_stamp(zip_st_before) != zip_verified_stamp:
                integrity_error = {
                    "segment_id": seg.segment_id,
                    "path": str(zip_path),
                    "reason": "zip_identity_changed_after_discovery",
                    "error": f"ZIP packet content changed before decode: {read_zip_path}",
                }
                continue
            try:
                zfp = os.fdopen(zfd, "rb")
                zfd = -1  # Ownership transferred to zfp.
                with zfp, zipfile.ZipFile(zfp, "r") as zf:
                    zf.filename = str(read_zip_path)
                    manifest_bind_err = _validate_open_zip_manifest_for_segment(zf, seg, zip_path)
                    if manifest_bind_err is not None:
                        integrity_error = manifest_bind_err
                        continue
                    info = zf.getinfo(audio_member)
                    if zip_expected_bytes and info.file_size not in zip_expected_bytes:
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": f"{zip_path}::{audio_member}",
                            "reason": "byte_count_mismatch",
                            "expected_bytes": min(zip_expected_bytes),
                            "actual_bytes": info.file_size,
                        }
                        continue
                    zip_protected_roots: list[Path | str] = [r for r, _ in seg.allowed_audio_roots]
                    zip_protected_roots.extend(seg.protected_source_roots)
                    ambient_zip_protected = _current_decode_protected_roots()
                    if ambient_zip_protected:
                        zip_protected_roots.extend(ambient_zip_protected)
                    for p_ref in (
                        seg.manifest_path,
                        seg.audio_path,
                        seg.zip_packet_path,
                        zip_path,
                        read_zip_path,
                        *seg.alternate_manifest_paths,
                        *seg.alternate_audio_paths,
                        *(zp for zp, _ in seg.alternate_zip_sources),
                    ):
                        if p_ref is not None:
                            zip_protected_roots.append(p_ref.parent)
                    suffix = Path(audio_member).suffix or ".m4a"
                    try:
                        zip_scratch_dir = _resolve_safe_decode_scratch_dir(zip_protected_roots)
                        with tempfile.NamedTemporaryFile(
                            suffix=suffix,
                            prefix="rfa-zip-",
                            dir=str(zip_scratch_dir),
                            delete=False,
                        ) as tmp:
                            extracted = Path(tmp.name)
                    except OSError as exc:
                        raise LocalDecodeEnvironmentError(
                            f"Local temporary storage error extracting {zip_path.name}::{audio_member}: {exc}"
                        ) from exc
                    hasher = hashlib.sha256()
                    actual_len = 0
                    with zf.open(info, "r") as zsrc:
                        try:
                            dst = open(extracted, "wb")
                        except OSError as exc:
                            raise LocalDecodeEnvironmentError(
                                f"Local temporary storage error extracting {zip_path.name}::{audio_member}: {exc}"
                            ) from exc
                        try:
                            while True:
                                chunk = zsrc.read(65536)
                                if not chunk:
                                    break
                                try:
                                    dst.write(chunk)
                                except OSError as exc:
                                    raise LocalDecodeEnvironmentError(
                                        f"Local temporary storage error extracting {zip_path.name}::{audio_member}: {exc}"
                                    ) from exc
                                hasher.update(chunk)
                                actual_len += len(chunk)
                                if zip_max_expected is not None and actual_len > zip_max_expected:
                                    break
                        finally:
                            try:
                                dst.close()
                            except OSError as exc:
                                raise LocalDecodeEnvironmentError(
                                    f"Local temporary storage error closing {zip_path.name}::{audio_member}: {exc}"
                                ) from exc
                    if zip_expected_bytes and actual_len not in zip_expected_bytes:
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": f"{zip_path}::{audio_member}",
                            "reason": "byte_count_mismatch",
                            "expected_bytes": min(zip_expected_bytes),
                            "actual_bytes": actual_len,
                        }
                        continue
                    actual_zip_sha = hasher.hexdigest().lower()
                    if expected_sha and actual_zip_sha != expected_sha:
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": f"{zip_path}::{audio_member}",
                            "reason": "sha256_mismatch",
                            "expected_sha256": expected_sha,
                            "actual_sha256": actual_zip_sha,
                        }
                        continue
                    post_zip_path, post_zip_err = _resolve_verified_zip_read_target(seg, zip_path)
                    if post_zip_err is not None or post_zip_path != read_zip_path:
                        integrity_error = post_zip_err or {
                            "segment_id": seg.segment_id,
                            "path": str(zip_path),
                            "reason": "file_changed_during_decode",
                        }
                        continue
                    zip_st_after = os.stat(read_zip_path)
                    if _file_fingerprint_stamp(zip_st_after) != _file_fingerprint_stamp(zip_st_before):
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": str(zip_path),
                            "reason": "file_changed_during_decode",
                        }
                        continue
                    verified_ok = True
            except Exception as exc:
                if _is_environment_decode_error(exc):
                    raise
                last_decode_error = RuntimeError(f"ZIP audio extraction failed for {zip_path.name}: {exc}")
                continue
            if verified_ok and extracted is not None:
                try:
                    stack = getattr(_DECODE_PROTECTED_ROOTS_LOCAL, "stack", None)
                    if stack is None:
                        stack = []
                        _DECODE_PROTECTED_ROOTS_LOCAL.stack = stack
                    stack.append(zip_protected_roots)
                    try:
                        decoded_zip = decode_audio_to_pcm16k(extracted)
                    finally:
                        stack.pop()
                    if actual_zip_sha:
                        setattr(seg, "_last_decoded_sha256", actual_zip_sha)
                    setattr(seg, "_last_integrity_error", None)
                    return decoded_zip
                except RuntimeError as exc:
                    if _is_environment_decode_error(exc):
                        env_decode_error = exc
                    elif "Truncated WAV audio" in str(exc):
                        integrity_error = {
                            "segment_id": seg.segment_id,
                            "path": f"{zip_path}::{audio_member}",
                            "reason": "truncated_audio",
                            "detail": str(exc),
                        }
                    else:
                        last_decode_error = exc
                    continue
                except subprocess.TimeoutExpired as exc:
                    timeout_decode_error = AudioDecodeTimeoutError(
                        f"Audio decode timed out for {zip_path.name}::{audio_member}: {exc}"
                    )
                    continue
                except (OSError, wave.Error, EOFError) as exc:
                    if _is_environment_decode_error(exc):
                        env_decode_error = LocalDecodeEnvironmentError(
                            f"Local environment decode error for {audio_member}: {exc}"
                        )
                    else:
                        last_decode_error = RuntimeError(f"Audio decode failed for {audio_member}: {exc}")
                    continue
        finally:
            if zfd >= 0:
                try:
                    os.close(zfd)
                except OSError:
                    pass
            if extracted is not None:
                try:
                    extracted.unlink(missing_ok=True)
                except OSError:
                    pass

    if env_decode_error is not None:
        raise env_decode_error
    if timeout_decode_error is not None:
        raise timeout_decode_error
    if last_decode_error is not None:
        raise last_decode_error
    if integrity_error is not None:
        setattr(seg, "_last_integrity_error", integrity_error)
    return None


class LocalAudioPipeline:
    """Runs SenseVoice-Small (auto spoken language + event tags) + Silero-VAD + 3D-Speaker embeddings."""

    def __init__(
        self,
        models_dir: Path | None = None,
        *,
        enable_diarization: bool = True,
        num_threads: int = 4,
        sim_threshold: float = DEFAULT_SIM_THRESHOLD,
        num_speakers: int | None = None,
    ):
        self.models_dir = models_dir
        self.enable_diarization = enable_diarization
        self.num_threads = max(1, num_threads)
        self.sim_threshold = sim_threshold
        self.num_speakers = num_speakers
        self._recognizer: Any = None
        self._vad_config: Any = None
        self._embedder: Any = None

    def _ensure_loaded(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx

        status = resolve_model_paths(self.models_dir)
        if not status["sensevoice_ready"]:
            raise FileNotFoundError(
                f"Local ASR models not found under {status['models_dir']}. Run `python3 scripts/rfa_context.py setup` first."
            )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=status["sensevoice_model"],
            tokens=status["sensevoice_tokens"],
            num_threads=self.num_threads,
            sample_rate=16000,
            language="",  # Auto-detect real spoken language; never force translation
            use_itn=True,
            provider="cpu",
        )
        if status["silero_vad_ready"]:
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = status["silero_vad_path"]
            cfg.silero_vad.threshold = 0.45
            cfg.silero_vad.min_silence_duration = 0.35
            cfg.silero_vad.min_speech_duration = 0.25
            cfg.silero_vad.max_speech_duration = 12.0
            cfg.silero_vad.window_size = 512
            cfg.sample_rate = 16000
            cfg.num_threads = 1
            self._vad_config = cfg

        if self.enable_diarization and status["diarization_ready"]:
            emb_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=status["embedding_model"],
                num_threads=self.num_threads,
                provider="cpu",
            )
            self._embedder = sherpa_onnx.SpeakerEmbeddingExtractor(emb_cfg)

    def _vad_chunks(self, samples: Any, sr: int) -> list[tuple[float, float, Any]]:
        import numpy as np

        if self._vad_config is None:
            win = 12 * sr
            return [
                (i / sr, min(len(samples), i + win) / sr, samples[i : i + win])
                for i in range(0, len(samples), win)
                if len(samples[i : i + win]) >= sr // 4
            ]

        import sherpa_onnx

        vad = sherpa_onnx.VoiceActivityDetector(self._vad_config, buffer_size_in_seconds=120)
        window = self._vad_config.silero_vad.window_size
        out: list[tuple[float, float, Any]] = []
        for idx in range(0, len(samples), window):
            chunk = samples[idx : idx + window]
            if len(chunk) < window:
                padded = np.zeros(window, dtype=np.float32)
                padded[: len(chunk)] = chunk
                vad.accept_waveform(padded)
            else:
                vad.accept_waveform(chunk)
            while not vad.empty():
                seg = vad.front
                out.append((seg.start / sr, (seg.start + len(seg.samples)) / sr, seg.samples))
                vad.pop()
        vad.flush()
        while not vad.empty():
            seg = vad.front
            out.append((seg.start / sr, (seg.start + len(seg.samples)) / sr, seg.samples))
            vad.pop()
        return out

    def _extract_embedding(self, samples: Any) -> Any:
        if self._embedder is None or len(samples) < 6400:  # < 0.4s too noisy
            return None
        stream = self._embedder.create_stream()
        stream.accept_waveform(16000, samples)
        stream.input_finished()
        if not self._embedder.is_ready(stream):
            return None
        return _l2_normalize(self._embedder.compute(stream))

    def transcribe_group(
        self,
        group: RecordingGroup,
        *,
        include_existing: bool = True,
        fallback_existing_texts: dict[tuple[str, str, int], str] | None = None,
        fallback_existing_source_paths: dict[tuple[str, str, int], str] | None = None,
        fallback_audio_durations: dict[tuple[str, str, int], tuple[float, str | None]] | None = None,
        force_asr_signatures: set[tuple[str, str, int]] | None = None,
        num_speakers: int | None = None,
        sim_threshold: float | None = None,
        scanned_dirs: list[str] | None = None,
        requested_dirs: list[str] | None = None,
    ) -> tuple[dict[str, Any], list[Any]]:
        import numpy as np

        t0 = time.perf_counter()
        forced_asr_sigs = set(force_asr_signatures or ())
        effective_num_speakers = num_speakers if num_speakers is not None else self.num_speakers
        effective_sim_threshold = sim_threshold if sim_threshold is not None else self.sim_threshold

        source_segments = _group_segment_signature(group)
        source_segments_by_sig: dict[tuple[str, str, int], dict[str, Any]] = {}
        for src_entry in source_segments:
            sig_k = (src_entry["segment_id"], src_entry["sha256"], src_entry["sequence"])
            source_segments_by_sig.setdefault(sig_k, src_entry)
        pending_audio_ids = list(
            group.pending_audio_ids_for(
                include_existing=include_existing,
                fallback_existing_texts=fallback_existing_texts,
                force_asr_signatures=forced_asr_sigs,
            )
        )
        missing_audio_ids = list(
            group.missing_audio_ids_for(
                include_existing=include_existing,
                fallback_existing_texts=fallback_existing_texts,
                force_asr_signatures=forced_asr_sigs,
            )
        )
        corrupted_audio_segments: list[dict[str, Any]] = []
        dup_group_sigs = _duplicate_signatures_in_group(group)
        hashless_id_counts_tr: dict[str, int] = {}
        for seg in group.segments:
            if not seg.sha256:
                hashless_id_counts_tr[seg.segment_id] = hashless_id_counts_tr.get(seg.segment_id, 0) + 1
        dup_hashless_ids_tr = {sid for sid, cnt in hashless_id_counts_tr.items() if cnt > 1}
        if dup_group_sigs or dup_hashless_ids_tr:
            for seg in group.segments:
                if (seg.segment_id, seg.sha256, seg.sequence) in dup_group_sigs or (
                    not seg.sha256 and seg.segment_id in dup_hashless_ids_tr
                ):
                    corrupted_audio_segments.append(
                        {
                            "segment_id": seg.segment_id,
                            "path": str(seg.manifest_path or seg.audio_path or seg.segment_id),
                            "reason": "conflicting_duplicate_segment_signature",
                        }
                    )
            meta_err: dict[str, Any] = {
                "source_segments": source_segments,
                "timeline_segments": [],
                "include_existing": bool(include_existing),
                "reused_existing_segments": [],
                "reused_existing_signatures": [],
                "reused_existing_hashes": {},
                "reused_existing_hashes_by_sig": {},
            }
            if scanned_dirs:
                norm_scanned = sorted(
                    {p for p in (_normalize_resolved_path(d) for d in scanned_dirs) if p}
                )
                if norm_scanned:
                    meta_err["scanned_dirs"] = norm_scanned
            return (
                {
                    "schema_version": 2,
                    "group_id": group.group_id,
                    "engine": "sensevoice-small",
                    "diarized": False,
                    "speaker_count": 0,
                    "languages": [],
                    "speakers": {},
                    "cluster_similarity_matrix": {},
                    "utterances": [],
                    **meta_err,
                    "incomplete": True,
                    "pending_audio_segments": pending_audio_ids,
                    "missing_audio_segments": missing_audio_ids,
                    "corrupted_audio_segments": corrupted_audio_segments,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                },
                [],
            )
        timeline_segments: list[dict[str, Any]] = []
        timed_out_audio_segments: list[dict[str, Any]] = []
        reused_existing_segments: list[str] = []
        reused_existing_signatures: list[dict[str, Any]] = []
        reused_existing_hashes: dict[str, str] = {}
        reused_existing_hashes_by_sig: dict[str, str] = {}
        asr_override_signatures: list[dict[str, Any]] = []
        raw_utterances: list[dict[str, Any]] = []
        raw_embeddings: list[Any] = []
        languages: set[str] = set()
        models_loaded = False
        timeline_offsets_uncertain = False

        def _effective_existing_text(seg: SegmentRecord) -> str:
            local = (seg.existing_transcript or "").strip()
            if local:
                return local
            if fallback_existing_texts:
                return (fallback_existing_texts.get((seg.segment_id, seg.sha256, seg.sequence)) or "").strip()
            return ""

        # Partition segments into reused on-device text vs contiguous ASR runs.
        # Split ASR runs at sequence gaps (including inferred native filename slots and
        # unresolved sparse gaps) so VAD never joins non-adjacent clips across missing audio.
        _, _, _, _, _, _, exact_slots_for_asr, unresolved_gap_ids_for_asr = _match_unnumbered_segments_to_gaps(
            group.segments
        )
        runs: list[tuple[str, list[SegmentRecord]]] = []
        for seg in group.segments:
            sig = (seg.segment_id, seg.sha256, seg.sequence)
            has_ex_text = bool(_effective_existing_text(seg))
            reuse_seg = (not include_existing) and (sig not in forced_asr_sigs) and has_ex_text
            if (not include_existing) and (sig in forced_asr_sigs):
                asr_override_signatures.append(
                    {"segment_id": seg.segment_id, "sha256": seg.sha256, "sequence": seg.sequence}
                )
            kind = "existing" if reuse_seg else "asr"
            prev_seg = runs[-1][1][-1] if (runs and runs[-1][0] == "asr") else None
            can_join_prev_asr = (
                kind == "asr"
                and prev_seg is not None
                and _can_join_asr_clips(
                    prev_seg,
                    seg,
                    exact_slots=exact_slots_for_asr,
                    unresolved_gap_seg_ids=unresolved_gap_ids_for_asr,
                )
            )
            if can_join_prev_asr:
                runs[-1][1].append(seg)
            else:
                runs.append((kind, [seg]))

        cursor_s = 0.0
        asr_run_counter = 0
        for kind, run_segs in runs:
            if kind == "existing":
                seg = run_segs[0]
                text = _effective_existing_text(seg)
                seg_start = cursor_s
                dur = seg.duration_seconds
                duration_source = "manifest"
                duration_unknown = False
                duration_probe_failed = False
                duration_probe_missing_decoder = False
                duration_probe_timed_out = False
                probe_failed_stamp: dict[str, int] | None = None
                probe_failed_stamps: list[dict[str, Any]] = []
                probed_content_sha: str | None = None
                pre_checked_csha: str | None = None
                multi_audio_cands = (not seg.sha256) and (_local_audio_candidate_count(seg) > 1)
                if multi_audio_cands:
                    # Verify all materialized local audio copies agree BEFORE probing duration or
                    # saving a content fingerprint, so conflicting candidates never yield a complete
                    # cache with one recording's duration/digest.
                    sole_csha, has_hashless_conflict = _single_verified_audio_content_sha256(seg)
                    if has_hashless_conflict:
                        if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                            corrupted_audio_segments.append(
                                {
                                    "segment_id": seg.segment_id,
                                    "path": str(seg.audio_path or seg.manifest_path or seg.segment_id),
                                    "reason": "conflicting_hashless_audio",
                                }
                            )
                        cursor_s += seg.duration_seconds
                        continue
                    pre_checked_csha = sole_csha
                audio_changed_during_probe = False
                if dur <= 0:
                    # Manifest lacked `endedAt`: use decoded local audio duration when available;
                    # handle probe failures gracefully so corrupt/partial audio never aborts a
                    # phone-transcribed segment, and mark subsequent offsets uncertain instead.
                    probe_audio_target = _local_audio_target(seg)
                    probe_failed_stamps = _all_local_audio_stamps(seg)
                    if probe_audio_target is not None or probe_failed_stamps:
                        probe_failed_stamp = _audio_file_stamp(probe_audio_target) if probe_audio_target is not None else None
                        setattr(seg, "_last_decoded_sha256", None)
                        try:
                            decoded_probe = decode_segment_audio(seg)
                        except AudioDecodeTimeoutError:
                            decoded_probe = None
                            duration_probe_failed = True
                            duration_probe_timed_out = True
                        except Exception as exc:
                            if _is_environment_decode_error(exc) and "Neither macOS `afconvert` nor `ffmpeg`" not in str(exc):
                                raise
                            decoded_probe = None
                            duration_probe_failed = True
                            if _is_environment_decode_error(exc):
                                duration_probe_missing_decoder = True
                        if decoded_probe is not None:
                            probe_samples, probe_sr = decoded_probe
                            if probe_sr > 0 and len(probe_samples) > 0:
                                decoded_sha = getattr(seg, "_last_decoded_sha256", None)
                                if not seg.sha256 and pre_checked_csha and decoded_sha and decoded_sha != pre_checked_csha:
                                    audio_changed_during_probe = True
                                else:
                                    dur = len(probe_samples) / float(probe_sr)
                                    duration_source = "audio"
                                    if not seg.sha256:
                                        probed_content_sha = decoded_sha or pre_checked_csha
                            else:
                                duration_probe_failed = True
                        elif not duration_probe_failed:
                            duration_probe_failed = True
                    if audio_changed_during_probe:
                        if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                            corrupted_audio_segments.append(
                                {
                                    "segment_id": seg.segment_id,
                                    "path": str(seg.audio_path or seg.manifest_path or seg.segment_id),
                                    "reason": "audio_changed_during_probe",
                                }
                            )
                        cursor_s += seg.duration_seconds
                        continue
                    if dur <= 0 and fallback_audio_durations:
                        fb_dur_entry = fallback_audio_durations.get((seg.segment_id, seg.sha256, seg.sequence))
                        if fb_dur_entry is not None and fb_dur_entry[0] > 0:
                            # `fallback_audio_durations` has already verified audio provenance
                            # (matching declared `seg.sha256`, matching hashless content SHA, or
                            # unchanged evicted phone-text provenance), so preserve the known
                            # duration even if a local probe failed on a truncated/unreadable copy.
                            dur = float(fb_dur_entry[0])
                            duration_source = "audio"
                            duration_probe_failed = False
                            duration_probe_missing_decoder = False
                            duration_probe_timed_out = False
                            if not seg.sha256 and not probed_content_sha and fb_dur_entry[1]:
                                probed_content_sha = fb_dur_entry[1]
                    if dur <= 0:
                        duration_unknown = True
                        duration_source = "unknown"
                        timeline_offsets_uncertain = True
                if not seg.sha256 and not probed_content_sha:
                    if pre_checked_csha:
                        probed_content_sha = pre_checked_csha
                    else:
                        sole_csha, has_hashless_conflict = _single_verified_audio_content_sha256(seg)
                        if has_hashless_conflict:
                            if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                                corrupted_audio_segments.append(
                                    {
                                        "segment_id": seg.segment_id,
                                        "path": str(seg.audio_path or seg.manifest_path or seg.segment_id),
                                        "reason": "conflicting_hashless_audio",
                                    }
                                )
                            cursor_s += seg.duration_seconds
                            continue
                        probed_content_sha = sole_csha
                seg_end = seg_start + dur
                cursor_s = seg_end
                text_hash = _text_sha256_short(text)
                if seg.segment_id not in reused_existing_segments:
                    reused_existing_segments.append(seg.segment_id)
                reused_existing_signatures.append(
                    {"segment_id": seg.segment_id, "sha256": seg.sha256, "sequence": seg.sequence}
                )
                reused_existing_hashes[seg.segment_id] = text_hash
                reused_existing_hashes_by_sig[_sig_key(seg.segment_id, seg.sha256, seg.sequence)] = text_hash
                tl_item: dict[str, Any] = {
                    "segment_id": seg.segment_id,
                    "sha256": seg.sha256,
                    "sequence": seg.sequence,
                    "started_at_ms": seg.started_at_ms,
                    "ended_at_ms": seg.ended_at_ms,
                    "offset_start": round(seg_start, 3),
                    "offset_end": round(seg_end, 3),
                    "duration_seconds": round(dur, 3),
                    "duration_source": duration_source,
                    "source": "existing",
                    "existing_text_sha256": text_hash,
                }
                sig_tuple = (seg.segment_id, seg.sha256, seg.sequence)
                if probed_content_sha:
                    tl_item["audio_content_sha256"] = probed_content_sha
                    src_entry = source_segments_by_sig.get(sig_tuple)
                    if src_entry is not None:
                        src_entry["audio_content_sha256"] = probed_content_sha
                tx_source = _normalize_entry_path(seg.transcript_source_path) or (
                    fallback_existing_source_paths.get(sig_tuple) if fallback_existing_source_paths else None
                )
                if tx_source:
                    tl_item["existing_text_source_path"] = tx_source
                if duration_unknown:
                    tl_item["duration_unknown"] = True
                if duration_probe_failed:
                    tl_item["duration_probe_failed"] = True
                    if duration_probe_missing_decoder:
                        tl_item["duration_probe_failed_reason"] = "missing_decoder"
                    elif duration_probe_timed_out:
                        tl_item["duration_probe_failed_reason"] = "timeout"
                    if probe_failed_stamp is not None:
                        tl_item["duration_probe_failed_stamp"] = probe_failed_stamp
                    if probe_failed_stamps:
                        tl_item["duration_probe_failed_stamps"] = probe_failed_stamps
                timeline_segments.append(tl_item)
                raw_utterances.append(
                    {
                        "start": round(seg_start, 2),
                        "end": round(seg_end, 2),
                        "lang": None,
                        "event": "Speech",
                        "emotion": None,
                        "segment_id": seg.segment_id,
                        "segment_sha256": seg.sha256,
                        "segment_sequence": seg.sequence,
                        "source": "existing",
                        "text": text,
                    }
                )
                raw_embeddings.append(None)
                continue

            cur_asr_run_id = asr_run_counter
            asr_run_counter += 1
            run_start_s = cursor_s
            run_pcm_parts: list[Any] = []
            run_spans: list[tuple[SegmentRecord, float, float]] = []
            for seg in run_segs:
                pre_asr_csha: str | None = None
                if not seg.sha256 and _local_audio_candidate_count(seg) > 1:
                    sole_csha, has_hashless_conflict = _single_verified_audio_content_sha256(seg)
                    if has_hashless_conflict:
                        if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                            corrupted_audio_segments.append(
                                {
                                    "segment_id": seg.segment_id,
                                    "path": str(seg.audio_path or seg.manifest_path or seg.segment_id),
                                    "reason": "conflicting_hashless_audio",
                                }
                            )
                        cursor_s += seg.duration_seconds
                        continue
                    pre_asr_csha = sole_csha
                setattr(seg, "_last_decoded_sha256", None)
                setattr(seg, "_last_integrity_error", None)
                try:
                    decoded = decode_segment_audio(seg)
                except AudioDecodeTimeoutError as exc:
                    if not any(c.get("segment_id") == seg.segment_id for c in timed_out_audio_segments):
                        timed_out_audio_segments.append(
                            {
                                "segment_id": seg.segment_id,
                                "path": str(seg.audio_path or seg.zip_packet_path or seg.manifest_path or seg.segment_id),
                                "reason": "audio_decode_timeout",
                                "error": str(exc),
                            }
                        )
                    cursor_s += seg.duration_seconds
                    continue
                except Exception as exc:
                    if _is_environment_decode_error(exc):
                        raise
                    if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                        corrupted_audio_segments.append(
                            {
                                "segment_id": seg.segment_id,
                                "path": str(seg.audio_path or seg.zip_packet_path or seg.manifest_path or seg.segment_id),
                                "reason": "audio_decode_failed",
                                "error": str(exc),
                            }
                        )
                    cursor_s += seg.duration_seconds
                    continue
                if decoded is None:
                    integrity_err = getattr(seg, "_last_integrity_error", None)
                    if isinstance(integrity_err, dict):
                        if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                            corrupted_audio_segments.append(integrity_err)
                    elif seg.audio_pending_download or (
                        (seg.audio_path is not None and is_dataless_file(seg.audio_path))
                        or (seg.zip_packet_path is not None and is_dataless_file(seg.zip_packet_path))
                    ):
                        if seg.segment_id not in pending_audio_ids:
                            pending_audio_ids.append(seg.segment_id)
                    elif seg.unreadable_audio_errors:
                        for err_item in seg.unreadable_audio_errors:
                            entry = {
                                "segment_id": seg.segment_id,
                                "path": str(err_item.get("path") or ""),
                                "reason": str(err_item.get("reason") or "io_error"),
                                "error": str(err_item.get("error") or ""),
                            }
                            if entry not in corrupted_audio_segments:
                                corrupted_audio_segments.append(entry)
                        missing_audio_ids = [sid for sid in missing_audio_ids if sid != seg.segment_id]
                    elif seg.segment_id not in missing_audio_ids:
                        missing_audio_ids.append(seg.segment_id)
                    cursor_s += seg.duration_seconds
                    continue
                if not seg.sha256 and pre_asr_csha:
                    post_decoded_sha = getattr(seg, "_last_decoded_sha256", None)
                    if post_decoded_sha and post_decoded_sha != pre_asr_csha:
                        if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                            corrupted_audio_segments.append(
                                {
                                    "segment_id": seg.segment_id,
                                    "path": str(seg.audio_path or seg.manifest_path or seg.segment_id),
                                    "reason": "audio_changed_during_probe",
                                }
                            )
                        cursor_s += seg.duration_seconds
                        continue
                samples, sr = decoded
                if sr != 16000 or len(samples) == 0:
                    if not any(c.get("segment_id") == seg.segment_id for c in corrupted_audio_segments):
                        corrupted_audio_segments.append(
                            {
                                "segment_id": seg.segment_id,
                                "path": str(seg.audio_path or seg.zip_packet_path or seg.manifest_path or seg.segment_id),
                                "reason": "empty_decoded_audio" if len(samples) == 0 else f"invalid_sample_rate_{sr}",
                            }
                        )
                    cursor_s += seg.duration_seconds
                    continue
                dur = len(samples) / 16000.0
                seg_start = cursor_s
                seg_end = seg_start + dur
                cursor_s = seg_end
                run_pcm_parts.append(samples)
                run_spans.append((seg, seg_start, seg_end))
                asr_tl_item: dict[str, Any] = {
                    "segment_id": seg.segment_id,
                    "sha256": seg.sha256,
                    "sequence": seg.sequence,
                    "started_at_ms": seg.started_at_ms,
                    "ended_at_ms": seg.ended_at_ms,
                    "offset_start": round(seg_start, 3),
                    "offset_end": round(seg_end, 3),
                    "duration_seconds": round(dur, 3),
                    "source": "asr",
                    "asr_run_id": cur_asr_run_id,
                }
                if not seg.sha256:
                    decoded_sha = getattr(seg, "_last_decoded_sha256", None)
                    if not decoded_sha:
                        c_hashes = sorted(_all_audio_content_sha256s_for_seg(seg))
                        if len(c_hashes) == 1:
                            decoded_sha = c_hashes[0]
                    if decoded_sha:
                        asr_tl_item["audio_content_sha256"] = decoded_sha
                        src_entry = source_segments_by_sig.get((seg.segment_id, seg.sha256, seg.sequence))
                        if src_entry is not None:
                            src_entry["audio_content_sha256"] = decoded_sha
                timeline_segments.append(asr_tl_item)

            if (
                not run_pcm_parts
                or pending_audio_ids
                or missing_audio_ids
                or corrupted_audio_segments
                or timed_out_audio_segments
            ):
                continue
            run_pcm = np.concatenate(run_pcm_parts)
            peak = float(max(abs(run_pcm.min()), abs(run_pcm.max()))) if len(run_pcm) else 0.0
            if len(run_pcm) < 3200 or peak < 1e-4:
                continue

            if not models_loaded:
                self._ensure_loaded()
                models_loaded = True

            for local_start_s, local_end_s, chunk in self._vad_chunks(run_pcm, 16000):
                stream = self._recognizer.create_stream()
                stream.accept_waveform(16000, chunk)
                self._recognizer.decode_stream(stream)
                text = (stream.result.text or "").strip()
                if not text:
                    continue
                lang = (getattr(stream.result, "lang", "") or "").strip().strip("<|>")
                event = (getattr(stream.result, "event", "") or "").strip().strip("<|>") or "Speech"
                emotion = (getattr(stream.result, "emotion", "") or "").strip().strip("<|>")
                if lang and event not in NON_SPEECH_EVENTS:
                    languages.add(lang)

                start_s = run_start_s + local_start_s
                end_s = run_start_s + local_end_s
                mid = 0.5 * (start_s + end_s)
                owner_seg = run_spans[0][0]
                for seg, seg_start, seg_end in run_spans:
                    if seg_start <= mid <= seg_end:
                        owner_seg = seg
                        break

                sample_eligible_for_embedding = len(chunk) >= 6400
                rounded_start = round(start_s, 2)
                rounded_end = round(end_s, 2)
                emb = self._extract_embedding(chunk) if event not in NON_SPEECH_EVENTS else None
                utt_item: dict[str, Any] = {
                    "start": rounded_start,
                    "end": rounded_end,
                    "lang": lang or None,
                    "event": event,
                    "emotion": emotion if emotion and emotion != "EMO_UNKNOWN" else None,
                    "segment_id": owner_seg.segment_id,
                    "segment_sha256": owner_seg.sha256,
                    "segment_sequence": owner_seg.sequence,
                    "source": "asr",
                    "text": text,
                }
                if event not in NON_SPEECH_EVENTS:
                    if not sample_eligible_for_embedding:
                        utt_item["embedding_eligible"] = False
                    elif (rounded_end - rounded_start) < 0.4:
                        utt_item["embedding_eligible"] = True
                raw_utterances.append(utt_item)
                raw_embeddings.append(emb)

        common_meta: dict[str, Any] = {
            "source_segments": source_segments,
            "timeline_segments": timeline_segments,
            "include_existing": bool(include_existing),
            "reused_existing_segments": reused_existing_segments,
            "reused_existing_signatures": reused_existing_signatures,
            "reused_existing_hashes": reused_existing_hashes,
            "reused_existing_hashes_by_sig": reused_existing_hashes_by_sig,
        }
        if asr_override_signatures:
            common_meta["asr_override_signatures"] = asr_override_signatures
        if timeline_offsets_uncertain:
            common_meta["timeline_offsets_uncertain"] = True
        norm_scanned_list: list[str] = []
        if scanned_dirs:
            norm_scanned_list = (
                sorted(scanned_dirs)
                if isinstance(scanned_dirs, _NormalizedPathSet)
                else sorted({p for p in (_normalize_resolved_path(d) for d in scanned_dirs) if p})
            )
            if norm_scanned_list:
                common_meta["scanned_dirs"] = norm_scanned_list
        if requested_dirs:
            # Preserve scan-time root mapping verbatim (including trailing spaces in POSIX dir names).
            norm_requested_list: list[str] = []
            seen_req: set[str] = set()
            for d in requested_dirs:
                p = str(d)
                if p and p not in seen_req:
                    seen_req.add(p)
                    norm_requested_list.append(p)
            if norm_requested_list and norm_requested_list != norm_scanned_list:
                common_meta["requested_dirs"] = norm_requested_list

        is_incomplete = bool(
            pending_audio_ids or missing_audio_ids or corrupted_audio_segments or timed_out_audio_segments
        )
        if is_incomplete:
            incomplete_payload: dict[str, Any] = {
                "schema_version": 2,
                "group_id": group.group_id,
                "engine": "sensevoice-small",
                "diarized": False,
                "speaker_count": 0,
                "languages": sorted(languages),
                "speakers": {},
                "cluster_similarity_matrix": {},
                "utterances": [],
                **common_meta,
                "incomplete": True,
                "pending_audio_segments": pending_audio_ids,
                "missing_audio_segments": missing_audio_ids,
                "corrupted_audio_segments": corrupted_audio_segments,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            }
            if timed_out_audio_segments:
                incomplete_payload["timed_out_audio_segments"] = timed_out_audio_segments
            return incomplete_payload, []

        if not raw_utterances:
            return (
                {
                    "schema_version": 2,
                    "group_id": group.group_id,
                    "engine": "sensevoice-small",
                    "diarized": False,
                    "speaker_count": 0,
                    "languages": [],
                    "speakers": {},
                    "cluster_similarity_matrix": {},
                    "utterances": [],
                    **common_meta,
                    "incomplete": False,
                    "pending_audio_segments": pending_audio_ids,
                    "missing_audio_segments": missing_audio_ids,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                },
                [],
            )

        has_any_embedding = any(e is not None for e in raw_embeddings)
        if self._embedder is not None and has_any_embedding:
            clustered = cluster_utterance_embeddings(
                raw_utterances,
                raw_embeddings,
                sim_threshold=effective_sim_threshold,
                num_speakers=effective_num_speakers,
            )
            payload = {
                "schema_version": 2,
                "group_id": group.group_id,
                "engine": "sensevoice-small",
                "diarized": clustered["diarized"],
                "speaker_count": clustered["speaker_count"],
                "sim_threshold": clustered["sim_threshold"],
                "forced_num_speakers": clustered["forced_num_speakers"],
                "languages": sorted(languages),
                "speakers": clustered["speakers"],
                "cluster_similarity_matrix": clustered["cluster_similarity_matrix"],
                "utterances": clustered["utterances"],
                **common_meta,
                "incomplete": False,
                "pending_audio_segments": pending_audio_ids,
                "missing_audio_segments": missing_audio_ids,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            }
        else:
            has_asr_speech = any(
                u.get("source") != "existing" and str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
                for u in raw_utterances
            )
            all_existing_only = (
                bool(timeline_segments)
                and all(t.get("source") == "existing" for t in timeline_segments)
                and all(u.get("source") == "existing" for u in raw_utterances)
            )
            fallback_speaker_count = 1 if (self._embedder is None and has_asr_speech) else 0
            payload = {
                "schema_version": 2,
                "group_id": group.group_id,
                "engine": "on-device-existing" if all_existing_only else "sensevoice-small",
                "diarized": False,
                "speaker_count": fallback_speaker_count,
                "languages": sorted(languages),
                "speakers": {},
                "cluster_similarity_matrix": {},
                "utterances": [dict(u, speaker=None) for u in raw_utterances],
                **common_meta,
                "incomplete": False,
                "pending_audio_segments": pending_audio_ids,
                "missing_audio_segments": missing_audio_ids,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            }
        return payload, raw_embeddings


# ---------------------------------------------------------------------------
# Cache (Transcript JSON + Compact Float16 Embeddings Sidecar) & Rendering
# ---------------------------------------------------------------------------


_SAFE_CACHE_STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _cache_stem_for_group_id(group_id: str) -> str:
    """Return a single-segment, path-traversal-safe filename stem for a recording group ID.

    Standard UUID/alphanumeric IDs map unchanged for backwards compatibility with existing
    cache files; any ID containing path separators, traversal tokens, leading dots/dashes,
    spaces, or shell/glob metacharacters maps deterministically into the `_gid-...` namespace
    (which cannot collide with direct stems because direct stems start with `[A-Za-z0-9]`).
    """
    if _SAFE_CACHE_STEM_RE.fullmatch(group_id) and ".." not in group_id:
        return group_id
    digest = hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:24]
    safe_prefix = re.sub(r"[^A-Za-z0-9_-]+", "_", group_id).strip("_-")[:32]
    return f"_gid-{safe_prefix}-{digest}" if safe_prefix else f"_gid-{digest}"


def _legacy_single_component_cache_path(cache_dir: Path, group_id: str, suffix: str) -> Path | None:
    """Return a containment-checked legacy `{group_id}{suffix}` path for safe single-component IDs
    (such as pre-upgrade group IDs containing spaces or interior `..` like `meeting..v2`) without
    allowing path traversal, symlink escape, or collisions with the reserved `_gid-` cache namespace."""
    if (
        not group_id
        or group_id in {".", ".."}
        or group_id.startswith(".")
        or group_id.startswith("_gid-")
        or "/" in group_id
        or "\\" in group_id
        or "\x00" in group_id
    ):
        return None
    filename = f"{group_id}{suffix}"
    if Path(filename).name != filename or Path(filename).parts != (filename,) or len(filename.encode("utf-8")) > 255:
        return None
    cand = cache_dir / filename
    try:
        cache_root = cache_dir.resolve()
        if cand.parent.resolve() != cache_root:
            return None
        try:
            st = os.lstat(cand)
            if stat.S_ISLNK(st.st_mode):
                return None
        except FileNotFoundError:
            pass
    except OSError:
        return None
    return cand


def _looks_like_recording_manifest_dict(data: dict[str, Any]) -> bool:
    """Identify raw recording manifest JSON so overlapping directories can never misread or overwrite it."""
    return (
        "startedAt" in data
        and "id" in data
        and "utterances" not in data
        and "timeline_segments" not in data
    )


def _is_owned_transcript_cache_dict(
    data: dict[str, Any],
    group_id: str,
    *,
    for_overwrite: bool = False,
) -> bool:
    """Verify a JSON object has a recognizable rfa transcript-cache structure owned by `group_id`.

    Rejects recording manifests, unrelated JSON documents in a shared `RFA_TRANSCRIPTS_DIR`,
    and caches explicitly declaring a different (or non-string) `group_id`.
    When `for_overwrite=True`, requires positive ownership proof (an explicit matching `group_id`
    plus recognized RFA cache fields) so legacy read compatibility can never authorize replacing
    or deleting an unrelated JSON file in a shared cache directory.
    """
    if _looks_like_recording_manifest_dict(data):
        return False
    stored_gid = data.get("group_id")
    has_matching_gid = (
        isinstance(stored_gid, str)
        and bool(stored_gid.strip())
        and stored_gid.strip().lower() == group_id.strip().lower()
    )
    if "group_id" in data and not has_matching_gid:
        return False
    has_cache_structure = (
        isinstance(data.get("utterances"), list)
        or isinstance(data.get("source_segments"), list)
        or isinstance(data.get("timeline_segments"), list)
        or isinstance(data.get("segment_signatures"), list)
        or isinstance(data.get("cache_revision"), str)
        or isinstance(data.get("embeddings_generation"), str)
        or isinstance(data.get("embeddings_absent"), bool)
        or isinstance(data.get("reused_existing_segments"), list)
        or isinstance(data.get("cluster_similarity_matrix"), dict)
        or isinstance(data.get("source_manifest_paths"), list)
    )
    if for_overwrite:
        # Write/delete authorization requires BOTH a matching `group_id` AND cache-specific
        # structural evidence — never generic fields like `text`, `schema_version`, or `engine`
        # that can appear in unrelated JSON files inside a shared `RFA_TRANSCRIPTS_DIR`.
        return has_matching_gid and has_cache_structure
    if has_cache_structure:
        return True
    if has_matching_gid:
        return any(
            k in data
            for k in (
                "engine",
                "schema_version",
                "incomplete",
                "full_text",
                "text",
                "speakers",
            )
        )
    return False


def _path_ancestors_and_missing_tail(
    path: Path,
) -> tuple[str, dict[tuple[int, int], tuple[Path, tuple[str, ...]]], tuple[int, int] | None, Path | None, tuple[str, ...]]:
    """Resolve `path` and walk existing ancestors to record `(dev, ino) -> (anc_path, rel_below)`.

    Also returns the deepest existing ancestor identity/path and the remaining non-existent
    relative tail components (casefolded only when that ancestor resides on a case-insensitive
    filesystem) so overlap checks work across APFS/NTFS case aliases even before `cache_dir`
    has been created.
    """
    expanded = path.expanduser()
    try:
        real_str = os.path.realpath(str(expanded))
    except OSError:
        real_str = os.path.abspath(str(expanded))
    cur = Path(real_str)
    rel_rev: list[str] = []
    anc_map: dict[tuple[int, int], tuple[Path, tuple[str, ...]]] = {}
    deepest_ident: tuple[int, int] | None = None
    deepest_path: Path | None = None
    missing_tail: tuple[str, ...] = ()
    while True:
        try:
            st = os.stat(cur)
        except OSError:
            st = None
        if st is not None and int(st.st_ino) != 0:
            ident = (int(st.st_dev), int(st.st_ino))
            rel = tuple(reversed(rel_rev))
            if deepest_ident is None:
                deepest_ident = ident
                deepest_path = cur
                missing_tail = rel
            if ident not in anc_map:
                anc_map[ident] = (cur, rel)
        parent = cur.parent
        if parent == cur:
            break
        if cur.name:
            rel_rev.append(cur.name)
        cur = parent
    return real_str, anc_map, deepest_ident, deepest_path, missing_tail


def _cache_dir_overlaps_source_dirs(
    cache_dir: Path,
    source_dirs: Iterable[Path | str],
) -> Path | None:
    """Return the first source directory that overlaps `cache_dir` (same dir, parent, or child),
    including across case-insensitive filesystem aliases and not-yet-created subdirectories, else `None`."""
    cache_real, cache_anc, cache_deep_id, cache_deep_path, cache_tail = _path_ancestors_and_missing_tail(cache_dir)
    for src in source_dirs:
        src_path = Path(src).expanduser()
        src_real, src_anc, src_deep_id, src_deep_path, src_tail = _path_ancestors_and_missing_tail(src_path)
        try:
            common = os.path.commonpath([cache_real, src_real])
        except ValueError:
            common = None
        if common is not None and (common == cache_real or common == src_real):
            return src_path
        # Check if `cache_dir` is AT or INSIDE `src_path` via filesystem inode identity.
        if src_deep_id is not None and src_deep_id in cache_anc:
            if not src_tail:
                return src_path
            _, cache_rel_below = cache_anc[src_deep_id]
            ci = _is_dir_case_insensitive(src_deep_path) if src_deep_path is not None else False
            c_cmp = tuple(p.casefold() for p in cache_rel_below) if ci else cache_rel_below
            s_cmp = tuple(p.casefold() for p in src_tail) if ci else src_tail
            if c_cmp[: len(s_cmp)] == s_cmp:
                return src_path
        # Check if `src_path` is AT or INSIDE `cache_dir` via filesystem inode identity.
        if cache_deep_id is not None and cache_deep_id in src_anc:
            if not cache_tail:
                return src_path
            _, src_rel_below = src_anc[cache_deep_id]
            ci = _is_dir_case_insensitive(cache_deep_path) if cache_deep_path is not None else False
            s_cmp = tuple(p.casefold() for p in src_rel_below) if ci else src_rel_below
            c_cmp = tuple(p.casefold() for p in cache_tail) if ci else cache_tail
            if s_cmp[: len(c_cmp)] == c_cmp:
                return src_path
    return None


def _legacy_cache_ownership_status(
    cache_dir: Path,
    group_id: str,
    *,
    for_deletion: bool = False,
) -> str:
    """Classify an existing legacy `{group_id}.json` cache file as:
    - `'absent'`: confirmed absent (`ENOENT`)
    - `'owned'`: readable valid cache JSON belonging to `group_id`
    - `'not_owned'`: readable valid JSON belonging to a different group, a recording manifest, or invalid legacy path
    - `'malformed'`: readable regular file whose contents are malformed JSON / non-object
    - `'unreadable'`: non-file obstacle or read/stat I/O failure (must never be treated as absent or malformed)
    """
    legacy_json = _legacy_single_component_cache_path(cache_dir, group_id, ".json")
    if legacy_json is None:
        return "not_owned"
    is_file, err = _safe_is_file(legacy_json)
    if err is not None:
        return "unreadable"
    if not is_file:
        try:
            os.lstat(legacy_json)
            return "unreadable"
        except FileNotFoundError:
            return "absent"
        except OSError:
            return "unreadable"
    try:
        raw_bytes = legacy_json.read_bytes()
    except FileNotFoundError:
        return "absent"
    except Exception:
        return "unreadable"
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return "malformed"
    if not isinstance(data, dict):
        # Valid non-object JSON (e.g. a JSON array in a shared directory) is an unrelated
        # user file rather than a corrupted RFA cache and must never be overwritten or deleted.
        return "not_owned"
    if not _is_owned_transcript_cache_dict(data, group_id, for_overwrite=for_deletion):
        return "not_owned"
    stored_gid = data.get("group_id")
    if isinstance(stored_gid, str) and stored_gid.strip():
        return "owned"
    return "not_owned" if for_deletion else "owned"


def _legacy_cache_owned_by_group(
    cache_dir: Path,
    group_id: str,
    *,
    for_deletion: bool = False,
) -> bool:
    """Verify an existing legacy `{group_id}.json` file belongs to `group_id`.

    When `for_deletion=True`, require positive ownership proof (the legacy JSON must exist,
    declare a matching `group_id`, and look like an rfa transcript cache rather than an
    unrelated JSON file or recording manifest) so overlapping cache/sync directories can
    never unlink a user or source file.
    """
    status = _legacy_cache_ownership_status(cache_dir, group_id, for_deletion=for_deletion)
    if status == "owned":
        return True
    if status == "absent" and not for_deletion:
        return True
    return False


class CacheConflictError(RuntimeError):
    """Raised when a read-modify-write cache commit detects a concurrent cache update."""


@dataclass(frozen=True)
class _MalformedCacheDigest:
    """Digest of a live cache file whose raw bytes were read cleanly but failed JSON/object parsing."""

    raw_sha256: str


_CACHE_LOCKS_GUARD = threading.Lock()
_CACHE_GROUP_RLOCKS: dict[tuple[str, str], threading.RLock] = {}
_CACHE_GROUP_LOCK_DEPTH: dict[tuple[int, str, str], int] = {}
_CACHE_TRANSCRIPT_UNSET: Any = object()
_CACHE_DIGEST_UNCHECKED: Any = object()
_CACHE_DIGEST_UNREADABLE: Any = object()
_CACHE_DIGEST_UNRELATED: Any = object()


def _resolve_cached_transcript_path(cache_dir: Path, group_id: str) -> Path | None:
    stem = _cache_stem_for_group_id(group_id)
    path = cache_dir / f"{stem}.json"
    if not path.is_file() and stem != group_id:
        legacy = _legacy_single_component_cache_path(cache_dir, group_id, ".json")
        if legacy is not None and legacy.is_file() and _legacy_cache_owned_by_group(cache_dir, group_id):
            path = legacy
    return path if path.is_file() else None


def _read_cached_transcript_unlocked(
    cache_dir: Path,
    group_id: str,
) -> tuple[dict[str, Any] | None, Any]:
    """Read `(data, digest)` distinguishing:
    - confirmed absence: `(None, None)`
    - readable valid cache: `(dict, sha256_hex)`
    - readable malformed JSON/non-UTF-8: `(None, _MalformedCacheDigest(raw_sha256))`
    - readable valid non-cache/unrelated JSON or recording manifest: `(None, _CACHE_DIGEST_UNRELATED)`
    - I/O/permission error or non-file obstacle: `(None, _CACHE_DIGEST_UNREADABLE)`
    """
    stem = _cache_stem_for_group_id(group_id)
    dest = cache_dir / f"{stem}.json"
    dest_is_file, dest_err = _safe_is_file(dest)
    if dest_err is not None:
        return None, _CACHE_DIGEST_UNREADABLE
    target: Path | None = None
    if dest_is_file:
        target = dest
    else:
        try:
            os.lstat(dest)
            # Non-file entry (e.g. broken symlink or directory) exists at canonical cache path.
            return None, _CACHE_DIGEST_UNREADABLE
        except FileNotFoundError:
            pass
        except OSError:
            return None, _CACHE_DIGEST_UNREADABLE
        if stem != group_id:
            legacy = _legacy_single_component_cache_path(cache_dir, group_id, ".json")
            if legacy is not None:
                leg_status = _legacy_cache_ownership_status(cache_dir, group_id, for_deletion=False)
                if leg_status == "unreadable":
                    return None, _CACHE_DIGEST_UNREADABLE
                if leg_status in ("owned", "malformed"):
                    target = legacy
    if target is None:
        return None, None
    try:
        raw_bytes = target.read_bytes()
    except FileNotFoundError:
        return None, None
    except Exception:
        return None, _CACHE_DIGEST_UNREADABLE
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return None, _MalformedCacheDigest(raw_sha)
    if not isinstance(data, dict):
        # Valid non-object JSON (e.g. an unrelated JSON array in a shared directory) is NOT a
        # corrupted cache and must stay out of `--force` malformed-cache repair and offline-group blocking.
        return None, _CACHE_DIGEST_UNRELATED
    if not _is_owned_transcript_cache_dict(data, group_id):
        return None, _CACHE_DIGEST_UNRELATED
    return data, raw_sha


def load_cached_transcript(cache_dir: Path, group_id: str) -> dict[str, Any] | None:
    data, _ = _read_cached_transcript_unlocked(cache_dir, group_id)
    return data


def _acquire_process_file_lock(fd: int, *, exclusive: bool) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        return
    if msvcrt is not None:
        if exclusive and os.fstat(fd).st_size == 0:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b"\x00")
        deadline = time.monotonic() + 60.0
        while True:
            os.lseek(fd, 0, os.SEEK_SET)
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                return
            except OSError as exc:
                if exc.errno in (errno.EDEADLK, errno.EACCES) and time.monotonic() < deadline:
                    time.sleep(0.05)
                    continue
                raise


def _release_process_file_lock(fd: int) -> None:
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    if msvcrt is not None:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass


@contextmanager
def _cache_group_lock(cache_dir: Path, stem: str, *, exclusive: bool = True):
    """Serialize cache commits, rollbacks, and paired reads per `(cache_dir, stem)` across both
    threads and processes on POSIX (`fcntl.flock`) and Windows (`msvcrt.locking`), without
    creating files during read-only operations."""
    norm_dir = _normalize_resolved_path(cache_dir) or os.path.normpath(str(cache_dir))
    lock_key = (norm_dir, stem)
    depth_key = (threading.get_ident(), norm_dir, stem)
    with _CACHE_LOCKS_GUARD:
        rlock = _CACHE_GROUP_RLOCKS.get(lock_key)
        if rlock is None:
            rlock = threading.RLock()
            _CACHE_GROUP_RLOCKS[lock_key] = rlock
    with rlock:
        already_held = _CACHE_GROUP_LOCK_DEPTH.get(depth_key, 0) > 0
        _CACHE_GROUP_LOCK_DEPTH[depth_key] = _CACHE_GROUP_LOCK_DEPTH.get(depth_key, 0) + 1
        fd: int | None = None
        try:
            if not already_held and (fcntl is not None or msvcrt is not None):
                lock_file = cache_dir / f".lock-{stem}"
                o_binary = getattr(os, "O_BINARY", 0)
                o_nofollow = getattr(os, "O_NOFOLLOW", 0)
                o_nonblock = getattr(os, "O_NONBLOCK", 0)
                if exclusive:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        lst = os.lstat(lock_file)
                    except FileNotFoundError:
                        lst = None
                    except OSError as exc:
                        raise ValueError(f"Refusing to use unreadable cache lock file: {lock_file} ({exc})") from exc
                    if lst is not None and (stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode)):
                        raise ValueError(f"Refusing to use non-regular or symlink cache lock file: {lock_file}")
                    try:
                        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR | o_nofollow | o_nonblock | o_binary, 0o600)
                    except OSError as exc:
                        if getattr(exc, "errno", None) in (errno.ELOOP, errno.EISDIR, getattr(errno, "EMLINK", -1)):
                            raise ValueError(f"Refusing to use non-regular or symlink cache lock file: {lock_file}") from exc
                        raise
                    try:
                        fst = os.fstat(fd)
                        if not stat.S_ISREG(fst.st_mode):
                            raise ValueError(f"Refusing to use non-regular cache lock file: {lock_file}")
                        _acquire_process_file_lock(fd, exclusive=True)
                    except BaseException:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                        fd = None
                        raise
                else:
                    try:
                        lst = os.lstat(lock_file)
                    except OSError:
                        lst = None
                    if lst is not None and stat.S_ISREG(lst.st_mode) and not stat.S_ISLNK(lst.st_mode):
                        read_flags = (os.O_RDONLY if fcntl is not None else os.O_RDWR) | o_nofollow | o_nonblock | o_binary
                        try:
                            fd = os.open(str(lock_file), read_flags)
                            fst = os.fstat(fd)
                            if not stat.S_ISREG(fst.st_mode):
                                os.close(fd)
                                fd = None
                            else:
                                _acquire_process_file_lock(fd, exclusive=False)
                        except OSError:
                            if fd is not None:
                                try:
                                    os.close(fd)
                                except OSError:
                                    pass
                                fd = None
            yield
        finally:
            try:
                if fd is not None:
                    try:
                        _release_process_file_lock(fd)
                    finally:
                        try:
                            os.close(fd)
                        except OSError:
                            pass
            finally:
                remaining = _CACHE_GROUP_LOCK_DEPTH.get(depth_key, 1) - 1
                if remaining <= 0:
                    _CACHE_GROUP_LOCK_DEPTH.pop(depth_key, None)
                else:
                    _CACHE_GROUP_LOCK_DEPTH[depth_key] = remaining


def _load_cached_transcript_with_digest(
    cache_dir: Path,
    group_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    stem = _cache_stem_for_group_id(group_id)
    with _cache_group_lock(cache_dir, stem, exclusive=False):
        return _read_cached_transcript_unlocked(cache_dir, group_id)


def save_cached_transcript(
    cache_dir: Path,
    group_id: str,
    payload: dict[str, Any],
    embeddings: list[Any] | None = None,
    *,
    source_dirs: Iterable[Path | str] | None = None,
    expected_cache_digest: str | None | Any = _CACHE_DIGEST_UNCHECKED,
    allow_malformed_repair: bool = False,
) -> Path:
    if source_dirs is not None:
        overlap = _cache_dir_overlaps_source_dirs(cache_dir, source_dirs)
        if overlap is not None:
            raise ValueError(
                f"Refusing to write transcript cache inside or overlapping read-only source directory: "
                f"cache_dir={cache_dir} overlaps source_dir={overlap}"
            )
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = _cache_stem_for_group_id(group_id)
    with _cache_group_lock(cache_dir, stem, exclusive=True):
        if expected_cache_digest is not _CACHE_DIGEST_UNCHECKED:
            _, live_digest = _read_cached_transcript_unlocked(cache_dir, group_id)
            if allow_malformed_repair and isinstance(expected_cache_digest, _MalformedCacheDigest):
                # Only permit forced repair when the live file was read cleanly and STILL contains
                # the exact malformed bytes observed at startup (or was deleted -> None). An I/O
                # error (`_CACHE_DIGEST_UNREADABLE`) or any newer revision MUST be rejected.
                if live_digest != expected_cache_digest and live_digest is not None:
                    raise CacheConflictError(
                        f"Transcript cache for '{group_id}' changed or became unreadable during repair; "
                        "refusing to overwrite."
                    )
            else:
                if (
                    live_digest in (_CACHE_DIGEST_UNREADABLE, _CACHE_DIGEST_UNRELATED)
                    or expected_cache_digest in (_CACHE_DIGEST_UNREADABLE, _CACHE_DIGEST_UNRELATED)
                    or isinstance(live_digest, _MalformedCacheDigest)
                    or isinstance(expected_cache_digest, _MalformedCacheDigest)
                ):
                    raise CacheConflictError(
                        f"Live transcript cache for '{group_id}' could not be read or is malformed; refusing to overwrite."
                    )
                if live_digest != expected_cache_digest:
                    raise CacheConflictError(
                        f"Transcript cache for '{group_id}' changed concurrently; refusing to overwrite newer revision."
                    )
        dest = cache_dir / f"{stem}.json"
        prior_canonical_owned = False
        prior_canonical_doc: dict[str, Any] | None = None
        if dest.is_file():
            try:
                existing_dest = json.loads(dest.read_text(encoding="utf-8"))
                parsed_dest_ok = True
            except Exception:
                existing_dest = None
                parsed_dest_ok = False
            if parsed_dest_ok:
                if not isinstance(existing_dest, dict) or not _is_owned_transcript_cache_dict(
                    existing_dest, group_id, for_overwrite=True
                ):
                    raise ValueError(
                        f"Refusing to overwrite unrelated JSON or foreign transcript cache: {dest}"
                    )
                prior_canonical_owned = True
                prior_canonical_doc = existing_dest
        legacy_owned = stem != group_id and _legacy_cache_owned_by_group(
            cache_dir, group_id, for_deletion=True
        )
        legacy_readable_owned = (
            legacy_owned
            or (
                stem != group_id
                and _legacy_cache_ownership_status(cache_dir, group_id, for_deletion=False) == "owned"
            )
        )
        emb_dest = cache_dir / f"{stem}.embeddings.npz"
        legacy_json = (
            _legacy_single_component_cache_path(cache_dir, group_id, ".json")
            if legacy_owned
            else None
        )
        legacy_emb = (
            _legacy_single_component_cache_path(cache_dir, group_id, ".embeddings.npz")
            if legacy_owned
            else None
        )
        legacy_emb_readable = (
            _legacy_single_component_cache_path(cache_dir, group_id, ".embeddings.npz")
            if legacy_readable_owned
            else None
        )
        attempt_id = uuid.uuid4().hex[:8]
        tmp = cache_dir / f".tmp-{stem}-{attempt_id}.json"
        emb_tmp: Path | None = None
        emb_bak: Path | None = None
        dim = 0
        payload_to_write = dict(payload)
        if not isinstance(payload_to_write.get("group_id"), str) or not str(payload_to_write.get("group_id") or "").strip():
            payload_to_write["group_id"] = group_id
        payload_to_write["cache_revision"] = uuid.uuid4().hex[:16]
        emb_generation: str | None = None
        # Stage replacement JSON (and replacement NPZ when `embeddings` is supplied) BEFORE committing
        # either canonical path or retiring any legacy `(json, embeddings.npz)` pair, so a disk-full or
        # compression failure leaves existing caches intact and accessible. Tag both JSON and NPZ with
        # the same generation token so even a crash mid-swap can never pair mismatched generations,
        # and mark embedding-free commits with `embeddings_absent: True` so a pre-upgrade generation-less
        # NPZ can never be reused if unlinking fails or stops mid-commit.
        try:
            if embeddings is not None:
                usable_rows: list[tuple[int, Any]] = []
                dim = 0
                if any(e is not None for e in embeddings):
                    import numpy as np

                    for i, e in enumerate(embeddings):
                        if e is None:
                            continue
                        arr16 = np.asarray(e, dtype=np.float16)
                        if arr16.ndim != 1 or arr16.size == 0:
                            continue
                        if _l2_normalize(arr16) is None:
                            continue
                        if dim == 0:
                            dim = int(arr16.size)
                        if int(arr16.size) != dim:
                            continue
                        usable_rows.append((i, arr16))
                if usable_rows and dim > 0:
                    import numpy as np

                    emb_generation = uuid.uuid4().hex[:16]
                    payload_to_write["embeddings_generation"] = emb_generation
                    payload_to_write.pop("embeddings_absent", None)
                    emb_tmp = cache_dir / f".tmp-{stem}-{attempt_id}.embeddings.npz"
                    mat = np.zeros((len(embeddings), dim), dtype=np.float16)
                    valid = np.zeros((len(embeddings),), dtype=np.bool_)
                    for i, arr16 in usable_rows:
                        mat[i] = arr16
                        valid[i] = True
                    with open(emb_tmp, "wb") as f:
                        np.savez_compressed(
                            f,
                            embeddings=mat,
                            valid=valid,
                            generation=np.array(emb_generation),
                            group_id=np.array(group_id),
                        )
                else:
                    payload_to_write.pop("embeddings_generation", None)
                    payload_to_write["embeddings_absent"] = True
            tmp.write_text(json.dumps(payload_to_write, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if emb_tmp is not None:
                try:
                    emb_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            raise

        copied_legacy_emb = False
        try:
            os.lstat(emb_dest)
            had_canonical_emb = True
        except FileNotFoundError:
            had_canonical_emb = False
        except OSError:
            had_canonical_emb = True
        placed_new_emb = False
        legacy_doc_for_ownership: dict[str, Any] | None = None
        if legacy_readable_owned and not dest.is_file():
            legacy_json_cand = _legacy_single_component_cache_path(cache_dir, group_id, ".json")
            if legacy_json_cand is not None and legacy_json_cand.is_file():
                try:
                    parsed_legacy = json.loads(legacy_json_cand.read_text(encoding="utf-8"))
                    if isinstance(parsed_legacy, dict):
                        legacy_doc_for_ownership = parsed_legacy
                except Exception:
                    legacy_doc_for_ownership = None
        allow_legacy_orphan_replace = bool(
            isinstance(legacy_doc_for_ownership, dict)
            and isinstance(legacy_doc_for_ownership.get("embeddings_generation"), str)
            and bool(str(legacy_doc_for_ownership.get("embeddings_generation")).strip())
        )
        try:
            if embeddings is None:
                # Preserve readable legacy embeddings BEFORE publishing canonical JSON (because
                # `load_cached_embeddings` stops consulting legacy paths once canonical JSON exists).
                # Always stage via hard link / copy so `legacy_emb` stays intact until `tmp.replace(dest)`
                # commits the canonical JSON (preventing a mid-migration crash from stranding a
                # generation-less legacy JSON without its paired NPZ). Never adopt or overwrite an
                # unowned file already sitting at `emb_dest`.
                should_migrate_legacy_emb = False
                if not bool(payload_to_write.get("embeddings_absent")) and not dest.is_file():
                    has_legacy_emb_file = (
                        legacy_emb_readable is not None
                        and legacy_emb_readable != emb_dest
                        and legacy_emb_readable.is_file()
                    )
                    if not had_canonical_emb:
                        if has_legacy_emb_file and legacy_emb_readable is not None:
                            should_migrate_legacy_emb = (
                                _load_embeddings_from_path(legacy_emb_readable, payload_to_write) is not None
                            )
                    else:
                        canonical_owned_for_group = (
                            emb_dest.is_file()
                            and _is_rfa_embeddings_file_owned(
                                emb_dest,
                                prior_doc=prior_canonical_doc,
                                group_id=group_id,
                                allow_orphan_with_generation=allow_legacy_orphan_replace,
                            )
                        )
                        canonical_identical_to_legacy = False
                        if (
                            not canonical_owned_for_group
                            and has_legacy_emb_file
                            and legacy_emb_readable is not None
                            and emb_dest.is_file()
                            and _load_embeddings_from_path(legacy_emb_readable, payload_to_write) is not None
                        ):
                            try:
                                canonical_identical_to_legacy = (
                                    sha256_file(emb_dest) == sha256_file(legacy_emb_readable)
                                )
                            except OSError:
                                canonical_identical_to_legacy = False
                        if not canonical_owned_for_group and not canonical_identical_to_legacy:
                            raise ValueError(
                                f"Refusing to overwrite or adopt unowned embeddings sidecar: {emb_dest}"
                            )
                        if canonical_owned_for_group and has_legacy_emb_file and legacy_emb_readable is not None:
                            canonical_valid = _load_embeddings_from_path(emb_dest, payload_to_write) is not None
                            if not canonical_valid:
                                if _load_embeddings_from_path(legacy_emb_readable, payload_to_write) is not None:
                                    should_migrate_legacy_emb = True
                if should_migrate_legacy_emb and legacy_emb_readable is not None:
                    if had_canonical_emb and emb_dest.is_file():
                        emb_bak = cache_dir / f".bak-{stem}-{attempt_id}.embeddings.npz"
                        try:
                            os.link(emb_dest, emb_bak)
                        except OSError:
                            shutil.copy2(emb_dest, emb_bak)
                    emb_tmp = cache_dir / f".tmp-{stem}-{attempt_id}.embeddings.npz"
                    try:
                        os.link(legacy_emb_readable, emb_tmp)
                    except OSError:
                        shutil.copy2(legacy_emb_readable, emb_tmp)
                    emb_tmp.replace(emb_dest)
                    copied_legacy_emb = True
            elif emb_tmp is not None:
                if had_canonical_emb:
                    # Verify ownership before replacing any pre-existing file at `emb_dest` so
                    # migrating a legacy group or writing a new diarized cache in a shared
                    # `RFA_TRANSCRIPTS_DIR` can never overwrite an unrelated file.
                    if not (
                        emb_dest.is_file()
                        and _is_rfa_embeddings_file_owned(
                            emb_dest,
                            prior_doc=prior_canonical_doc,
                            group_id=group_id,
                            allow_orphan_with_generation=(
                                prior_canonical_owned or allow_legacy_orphan_replace
                            ),
                        )
                    ):
                        raise ValueError(
                            f"Refusing to overwrite unowned embeddings sidecar: {emb_dest}"
                        )
                    # Preserve the previous canonical embeddings sidecar until `tmp.replace(dest)`
                    # commits the new JSON, so a failed JSON rename restores the prior generation.
                    emb_bak = cache_dir / f".bak-{stem}-{attempt_id}.embeddings.npz"
                    try:
                        os.link(emb_dest, emb_bak)
                    except OSError:
                        shutil.copy2(emb_dest, emb_bak)
                emb_tmp.replace(emb_dest)
                placed_new_emb = True
            tmp.replace(dest)
        except BaseException as commit_exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            if emb_tmp is not None:
                try:
                    emb_tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            rollback_restore_failed = False
            rollback_restore_err: OSError | None = None
            if copied_legacy_emb:
                if emb_bak is not None and emb_bak.is_file():
                    try:
                        emb_bak.replace(emb_dest)
                    except OSError as restore_exc:
                        rollback_restore_failed = True
                        rollback_restore_err = restore_exc
                else:
                    try:
                        emb_dest.unlink(missing_ok=True)
                    except OSError:
                        pass
            elif placed_new_emb:
                if emb_bak is not None and emb_bak.is_file():
                    try:
                        emb_bak.replace(emb_dest)
                    except OSError as restore_exc:
                        rollback_restore_failed = True
                        rollback_restore_err = restore_exc
                elif not had_canonical_emb:
                    try:
                        emb_dest.unlink(missing_ok=True)
                    except OSError:
                        pass
            if emb_bak is not None and not rollback_restore_failed:
                try:
                    emb_bak.unlink(missing_ok=True)
                except OSError:
                    pass
            if rollback_restore_failed and emb_bak is not None:
                print(
                    f"Warning: failed to restore embeddings sidecar '{emb_dest}' after commit error "
                    f"({rollback_restore_err}); previous embeddings backup preserved at '{emb_bak}'.",
                    file=sys.stderr,
                )
                if not isinstance(commit_exc, Exception):
                    raise
                msg = (
                    f"{commit_exc} (embeddings rollback failed: {rollback_restore_err}; "
                    f"previous embeddings backup preserved at {emb_bak})"
                )
                if isinstance(commit_exc, OSError):
                    if commit_exc.errno is not None:
                        raise OSError(commit_exc.errno, msg) from commit_exc
                    raise OSError(msg) from commit_exc
                raise RuntimeError(msg) from commit_exc
            raise

        if emb_bak is not None:
            try:
                emb_bak.unlink(missing_ok=True)
            except OSError:
                pass
        if embeddings is not None and dim == 0:
            # Remove stale canonical embeddings sidecar ONLY when positive ownership evidence
            # proves it belongs to RFA for THIS `group_id` (a shape match alone for a pre-upgrade
            # non-diarized transcript never authorizes deletion). Unowned pre-existing
            # `.embeddings.npz` files stay untouched (`embeddings_absent: True` blocks reuse).
            if emb_dest.is_file() and _is_rfa_embeddings_file_owned(
                emb_dest,
                prior_doc=prior_canonical_doc if prior_canonical_owned else None,
                group_id=group_id,
                allow_orphan_with_generation=False,
            ):
                try:
                    emb_dest.unlink(missing_ok=True)
                except OSError:
                    pass
        if legacy_owned:
            legacy_emb_owned = False
            if (
                legacy_emb is not None
                and legacy_emb != emb_dest
                and legacy_emb.is_file()
                and legacy_json is not None
                and legacy_json.is_file()
            ):
                try:
                    legacy_doc = json.loads(legacy_json.read_text(encoding="utf-8"))
                except Exception:
                    legacy_doc = None
                if isinstance(legacy_doc, dict) and _is_rfa_embeddings_file_owned(
                    legacy_emb,
                    prior_doc=legacy_doc,
                    group_id=group_id,
                    allow_orphan_with_generation=False,
                ):
                    legacy_emb_owned = True
            if legacy_json is not None and legacy_json != dest:
                try:
                    legacy_json.unlink(missing_ok=True)
                except OSError:
                    pass
            if legacy_emb_owned and legacy_emb is not None and legacy_emb != emb_dest:
                try:
                    legacy_emb.unlink(missing_ok=True)
                except OSError:
                    pass
        return dest


def _blocking_unowned_embeddings_sidecar(cache_dir: Path, group_id: str) -> Path | None:
    """Return the canonical `.embeddings.npz` path if an existing entry at that path cannot be
    verified as an RFA-owned sidecar for `group_id` (e.g. truncated/corrupted NPZ, unowned file,
    directory, or dangling symlink), so `--rebuild-embeddings` can fail fast before running ASR."""
    stem = _cache_stem_for_group_id(group_id)
    emb_dest = cache_dir / f"{stem}.embeddings.npz"
    with _cache_group_lock(cache_dir, stem, exclusive=False):
        try:
            os.lstat(emb_dest)
        except FileNotFoundError:
            return None
        except OSError:
            return emb_dest
        dest = cache_dir / f"{stem}.json"
        prior_canonical_owned = False
        prior_canonical_doc: dict[str, Any] | None = None
        if dest.is_file():
            try:
                existing_dest = json.loads(dest.read_text(encoding="utf-8"))
                if isinstance(existing_dest, dict) and _is_owned_transcript_cache_dict(
                    existing_dest, group_id, for_overwrite=True
                ):
                    prior_canonical_owned = True
                    prior_canonical_doc = existing_dest
            except Exception:
                pass
        allow_legacy_orphan_replace = False
        if not dest.is_file() and stem != group_id and _legacy_cache_owned_by_group(cache_dir, group_id, for_deletion=False):
            legacy_json_cand = _legacy_single_component_cache_path(cache_dir, group_id, ".json")
            if legacy_json_cand is not None and legacy_json_cand.is_file():
                try:
                    parsed_legacy = json.loads(legacy_json_cand.read_text(encoding="utf-8"))
                    if (
                        isinstance(parsed_legacy, dict)
                        and isinstance(parsed_legacy.get("embeddings_generation"), str)
                        and bool(str(parsed_legacy.get("embeddings_generation")).strip())
                    ):
                        allow_legacy_orphan_replace = True
                except Exception:
                    pass
        if emb_dest.is_file() and _is_rfa_embeddings_file_owned(
            emb_dest,
            prior_doc=prior_canonical_doc,
            group_id=group_id,
            allow_orphan_with_generation=(prior_canonical_owned or allow_legacy_orphan_replace),
        ):
            return None
        return emb_dest


def _transcript_doc_has_diarization_evidence(doc: dict[str, Any] | None) -> bool:
    """Return True only when a pre-upgrade (generation-less) transcript JSON carries positive
    evidence that RFA actually produced diarization embeddings for it."""
    if not isinstance(doc, dict) or bool(doc.get("embeddings_absent")):
        return False
    if doc.get("diarized") is False:
        return False
    if doc.get("engine") == "on-device-existing":
        return False
    if doc.get("diarized") is True:
        return True
    speakers = doc.get("speakers")
    if isinstance(speakers, dict) and len(speakers) > 0:
        return True
    sim_mat = doc.get("cluster_similarity_matrix")
    if isinstance(sim_mat, dict) and len(sim_mat) > 0:
        return True
    utts = doc.get("utterances")
    if isinstance(utts, list) and any(
        isinstance(u, dict) and isinstance(u.get("speaker"), str) and bool(u["speaker"].strip())
        for u in utts
    ):
        return True
    return False


def _is_rfa_embeddings_file_owned(
    emb_path: Path,
    *,
    prior_doc: dict[str, Any] | None,
    group_id: str,
    allow_orphan_with_generation: bool = False,
) -> bool:
    """Verify that an existing `.embeddings.npz` belongs to RFA for `group_id` before replacing
    or deleting it, inspecting array shapes and metadata without converting embeddings to float32."""
    try:
        import numpy as np
    except Exception:
        return False
    expected_gid_l = group_id.strip().lower()
    try:
        with np.load(emb_path) as data:
            if "embeddings" not in data.files or "valid" not in data.files:
                return False
            mat = data["embeddings"]
            valid = data["valid"]
            if mat.ndim != 2 or valid.ndim != 1 or len(valid) != mat.shape[0]:
                return False
            emb_gen: str | None = None
            if "generation" in data.files:
                raw_gen = data["generation"]
                g_str = str(raw_gen.item()) if raw_gen.ndim == 0 else str(raw_gen)
                emb_gen = g_str.strip() or None
            emb_gid: str | None = None
            if "group_id" in data.files:
                raw_gid = data["group_id"]
                id_str = str(raw_gid.item()) if raw_gid.ndim == 0 else str(raw_gid)
                emb_gid = id_str.strip() or None
            if emb_gid is not None and emb_gid.lower() != expected_gid_l:
                return False
            # An NPZ explicitly stamped with THIS `group_id` + a non-empty `generation` token
            # was written by RFA (including an interrupted rebuild of an `embeddings_absent`
            # cache that stopped between publishing the new NPZ and publishing the new JSON),
            # so allow replacement/cleanup while readers still honor `embeddings_absent` on the old JSON.
            if emb_gid is not None and emb_gid.lower() == expected_gid_l and emb_gen is not None:
                return True
            if isinstance(prior_doc, dict):
                if bool(prior_doc.get("embeddings_absent")):
                    return False
                raw_doc_gen = prior_doc.get("embeddings_generation")
                doc_gen = raw_doc_gen.strip() if isinstance(raw_doc_gen, str) and raw_doc_gen.strip() else None
                if doc_gen is not None:
                    if emb_gen is None:
                        return False
                    if emb_gen == doc_gen:
                        utts = prior_doc.get("utterances")
                        return isinstance(utts, list) and len(valid) == len(utts)
                    return allow_orphan_with_generation
                if emb_gen is not None:
                    return False
                # Pre-upgrade generation-less NPZ: a shape match alone never authorizes deleting
                # or overwriting a sidecar for a transcript that never produced embeddings.
                if not _transcript_doc_has_diarization_evidence(prior_doc):
                    return False
                utts = prior_doc.get("utterances")
                return isinstance(utts, list) and len(valid) == len(utts)
            # No canonical JSON exists yet at `dest`: allow replacement for pre-`group_id`
            # interrupted migration orphans whose legacy JSON already used generation tokens.
            if allow_orphan_with_generation and emb_gen is not None and emb_gid is None:
                return True
            return False
    except Exception:
        return False


def _load_embeddings_from_path(
    emb_path: Path,
    cached_doc: dict[str, Any] | None,
) -> list[Any] | None:
    try:
        import numpy as np
    except Exception:
        return None
    doc_gen = (
        cached_doc.get("embeddings_generation")
        if isinstance(cached_doc, dict) and isinstance(cached_doc.get("embeddings_generation"), str)
        else None
    )
    try:
        with np.load(emb_path) as data:
            if "group_id" in data.files and isinstance(cached_doc, dict):
                raw_gid = data["group_id"]
                emb_gid = (str(raw_gid.item()) if raw_gid.ndim == 0 else str(raw_gid)).strip().lower()
                doc_gid = str(cached_doc.get("group_id") or "").strip().lower()
                if emb_gid and doc_gid and emb_gid != doc_gid:
                    return None
            emb_gen: str | None = None
            if "generation" in data.files:
                raw_gen = data["generation"]
                emb_gen = str(raw_gen.item()) if raw_gen.ndim == 0 else str(raw_gen)
            if doc_gen is not None or emb_gen is not None:
                if not doc_gen or not emb_gen or doc_gen != emb_gen:
                    return None
            elif isinstance(cached_doc, dict) and not _transcript_doc_has_diarization_evidence(cached_doc):
                return None
            mat = data["embeddings"].astype(np.float32)
            valid = data["valid"]
            if mat.ndim != 2 or valid.ndim != 1 or len(valid) != mat.shape[0] or mat.shape[1] == 0:
                return None
            if isinstance(cached_doc, dict):
                utts = cached_doc.get("utterances")
                if not isinstance(utts, list) or len(valid) != len(utts):
                    return None
            rows = [mat[i] if bool(valid[i]) else None for i in range(len(valid))]
            if not any(row is not None and _l2_normalize(row) is not None for row in rows):
                return None
            return rows
    except Exception:
        return None


def load_cached_embeddings(
    cache_dir: Path,
    group_id: str,
    *,
    cached_transcript: dict[str, Any] | None = _CACHE_TRANSCRIPT_UNSET,
) -> list[Any] | None:
    cached_doc = (
        load_cached_transcript(cache_dir, group_id)
        if cached_transcript is _CACHE_TRANSCRIPT_UNSET
        else cached_transcript
    )
    if isinstance(cached_doc, dict) and bool(cached_doc.get("embeddings_absent")):
        return None
    stem = _cache_stem_for_group_id(group_id)
    canonical_json = cache_dir / f"{stem}.json"
    canonical_emb = cache_dir / f"{stem}.embeddings.npz"
    doc_gen = (
        cached_doc.get("embeddings_generation").strip()
        if isinstance(cached_doc, dict)
        and isinstance(cached_doc.get("embeddings_generation"), str)
        and cached_doc.get("embeddings_generation").strip()
        else None
    )
    candidate_paths: list[Path] = []
    if canonical_json.is_file():
        if canonical_emb.is_file():
            candidate_paths.append(canonical_emb)
    else:
        # When reading a legacy JSON (no canonical JSON exists yet), prefer its own paired
        # legacy `.embeddings.npz` FIRST; only fall back to `canonical_emb` if a generation
        # token on the transcript proves the canonical NPZ belongs to this exact revision.
        if stem != group_id:
            legacy_emb = _legacy_single_component_cache_path(cache_dir, group_id, ".embeddings.npz")
            if (
                legacy_emb is not None
                and legacy_emb != canonical_emb
                and legacy_emb.is_file()
                and _legacy_cache_owned_by_group(cache_dir, group_id)
            ):
                candidate_paths.append(legacy_emb)
        if canonical_emb.is_file() and (doc_gen is not None or stem == group_id):
            candidate_paths.append(canonical_emb)
    if not candidate_paths:
        return None
    for emb_path in candidate_paths:
        loaded = _load_embeddings_from_path(emb_path, cached_doc)
        if loaded is not None:
            return loaded
    return None


def _load_cached_transcript_and_embeddings_with_digest(
    cache_dir: Path,
    group_id: str,
) -> tuple[dict[str, Any] | None, list[Any] | None, Any]:
    """Read `(cached_transcript, cached_embeddings, json_sha256_digest)` under the per-group lock
    and validate that both artifacts belong to the exact same cache generation."""
    stem = _cache_stem_for_group_id(group_id)
    with _cache_group_lock(cache_dir, stem, exclusive=False):
        cached, digest = _read_cached_transcript_unlocked(cache_dir, group_id)
        if not cached:
            return None, None, digest
        embeddings = load_cached_embeddings(cache_dir, group_id, cached_transcript=cached)
        return cached, embeddings, digest


def load_cached_transcript_and_embeddings(
    cache_dir: Path,
    group_id: str,
) -> tuple[dict[str, Any] | None, list[Any] | None]:
    """Read `(cached_transcript, cached_embeddings)` under the per-group lock and validate that
    both artifacts belong to the exact same cache generation."""
    cached, embeddings, _ = _load_cached_transcript_and_embeddings_with_digest(cache_dir, group_id)
    return cached, embeddings


def _format_offset(seconds: float) -> str:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        seconds = 0.0
    total = max(0, int(round(seconds)))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _sanitize_json_numbers(obj: Any) -> Any:
    """Recursively replace any non-finite floats (`inf`, `-inf`, `nan`) with `None` so JSON exports
    are always strictly RFC-8259 compliant (`allow_nan=False`)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_numbers(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_numbers(v) for v in obj]
    return obj


def summarize_group_biometrics(
    group: RecordingGroup,
    *,
    exclude_segment_ids: set[str] | None = None,
    exclude_segment_sigs: set[tuple[str, str, int]] | None = None,
) -> dict[str, Any] | None:
    avgs: list[float] = []
    mins: list[float] = []
    maxs: list[float] = []
    baselines: list[float] = []
    scores: list[int] = []
    states: list[str] = []
    activities: list[str] = []
    for seg in group.segments:
        if exclude_segment_ids and seg.segment_id in exclude_segment_ids:
            continue
        if exclude_segment_sigs and (seg.segment_id, seg.sha256, seg.sequence) in exclude_segment_sigs:
            continue
        b = seg.biometrics
        if not b:
            continue
        if isinstance(b.get("heartRateAvg"), (int, float)):
            avgs.append(float(b["heartRateAvg"]))
        if isinstance(b.get("heartRateMin"), (int, float)):
            mins.append(float(b["heartRateMin"]))
        if isinstance(b.get("heartRateMax"), (int, float)):
            maxs.append(float(b["heartRateMax"]))
        if isinstance(b.get("restingBaselineBPM"), (int, float)):
            baselines.append(float(b["restingBaselineBPM"]))
        if isinstance(b.get("arousalScore"), (int, float)):
            scores.append(int(round(b["arousalScore"])))
        if isinstance(b.get("arousalState"), str):
            states.append(b["arousalState"])
        if isinstance(b.get("activityContext"), str):
            activities.append(b["activityContext"])
    if not avgs and not scores:
        return None
    avg_bpm = round(sum(avgs) / len(avgs), 1) if avgs else None
    base_bpm = round(sum(baselines) / len(baselines), 1) if baselines else None
    return {
        "heart_rate_avg": avg_bpm,
        "heart_rate_min": round(min(mins), 1) if mins else None,
        "heart_rate_max": round(max(maxs), 1) if maxs else None,
        "resting_baseline_bpm": base_bpm,
        "delta_bpm": round(avg_bpm - base_bpm, 1) if (avg_bpm is not None and base_bpm is not None) else None,
        "arousal_score_peak": max(scores) if scores else None,
        "arousal_states": sorted(set(states)),
        "activity_contexts": sorted(set(activities)),
    }


def _timeline_index(
    cached: dict[str, Any] | None,
    stored_sig: set[tuple[str, str, int]] | None = None,
) -> tuple[dict[tuple[str, str, int], dict[str, Any]], dict[str, dict[str, Any]], set[str]]:
    """Index cached `timeline_segments` by full `(segment_id, sha256, sequence)` and unique `segment_id`."""
    by_sig: dict[tuple[str, str, int], dict[str, Any]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}
    if stored_sig:
        for sid, _sha, _seq in stored_sig:
            counts[sid] = counts.get(sid, 0) + 1
    if isinstance(cached, dict) and isinstance(cached.get("timeline_segments"), list):
        tl_counts: dict[str, int] = {}
        for item in cached["timeline_segments"]:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                sid = item["segment_id"].strip().lower()
                if sid:
                    tl_counts[sid] = tl_counts.get(sid, 0) + 1
        for sid, cnt in tl_counts.items():
            counts[sid] = max(counts.get(sid, 0), cnt)
        multi_ids = {sid for sid, cnt in counts.items() if cnt > 1}
        for item in cached["timeline_segments"]:
            if not isinstance(item, dict) or not isinstance(item.get("segment_id"), str):
                continue
            sid = item["segment_id"].strip().lower()
            if not sid:
                continue
            sha = item.get("sha256")
            seq = item.get("sequence")
            if isinstance(sha, str) and isinstance(seq, int):
                by_sig[(sid, sha.strip().lower(), seq)] = item
            if sid not in multi_ids:
                by_id[sid] = item
        return by_sig, by_id, multi_ids
    multi_ids = {sid for sid, cnt in counts.items() if cnt > 1}
    return by_sig, by_id, multi_ids


def _timeline_by_segment_id(cached: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    _, by_id, _ = _timeline_index(cached)
    return by_id


def _reused_signatures_index(
    cached: dict[str, Any],
    timeline_by_sig: dict[tuple[str, str, int], dict[str, Any]],
    timeline_by_id: dict[str, dict[str, Any]],
    multi_sig_ids: set[str],
) -> tuple[set[tuple[str, str, int]], set[str], dict[str, str]]:
    """Build per-signature and legacy per-ID reused-existing indices once per verification."""
    reused_sigs: set[tuple[str, str, int]] = set()
    reused_ids: set[str] = set()
    hashes_by_sig: dict[str, str] = {}

    raw_hashes_by_sig = cached.get("reused_existing_hashes_by_sig")
    if isinstance(raw_hashes_by_sig, dict):
        for k, v in raw_hashes_by_sig.items():
            if isinstance(k, str) and isinstance(v, str) and v:
                hashes_by_sig[k] = v

    raw_reused_sigs = _signature_tuples(cached.get("reused_existing_signatures"))
    if raw_reused_sigs:
        reused_sigs.update(raw_reused_sigs)

    for sig, entry in timeline_by_sig.items():
        if entry.get("source") == "existing":
            reused_sigs.add(sig)
            ex_hash = entry.get("existing_text_sha256")
            if isinstance(ex_hash, str) and ex_hash:
                hashes_by_sig[_sig_key(*sig)] = ex_hash

    known_sigs_for_reused: set[tuple[str, str, int]] = set(timeline_by_sig.keys())
    stored_sigs_for_reused = _signature_tuples(cached.get("source_segments"))
    if stored_sigs_for_reused:
        known_sigs_for_reused.update(stored_sigs_for_reused)

    for utt in cached.get("utterances") or []:
        if not isinstance(utt, dict) or utt.get("source") != "existing":
            continue
        sid = utt.get("segment_id")
        if not isinstance(sid, str) or not sid.strip():
            continue
        sid_norm = sid.strip().lower()
        u_sha_raw = utt.get("segment_sha256")
        u_seq_raw = utt.get("segment_sequence")
        u_sha = u_sha_raw.strip().lower() if isinstance(u_sha_raw, str) else None
        u_seq = u_seq_raw if (isinstance(u_seq_raw, int) and not isinstance(u_seq_raw, bool)) else None
        if (u_sha_raw is not None and u_sha is None) or (u_seq_raw is not None and u_seq is None):
            continue
        if u_sha is not None and u_seq is not None:
            reused_sigs.add((sid_norm, u_sha, u_seq))
        elif u_sha is not None:
            matches = [s for s in known_sigs_for_reused if s[0] == sid_norm and s[1] == u_sha]
            if len(matches) == 1:
                reused_sigs.add(matches[0])
        elif u_seq is not None:
            matches = [s for s in known_sigs_for_reused if s[0] == sid_norm and s[2] == u_seq]
            if len(matches) == 1:
                reused_sigs.add(matches[0])
        elif sid_norm not in multi_sig_ids:
            reused_ids.add(sid_norm)

    # Legacy ID-only indices apply ONLY to non-multi-signature IDs so duplicate ID copies stay isolated.
    reused_hashes = cached.get("reused_existing_hashes")
    if isinstance(reused_hashes, dict):
        for sid in reused_hashes:
            if isinstance(sid, str) and sid.strip():
                sid_norm = sid.strip().lower()
                if sid_norm not in multi_sig_ids:
                    reused_ids.add(sid_norm)
    reused_list = cached.get("reused_existing_segments")
    if isinstance(reused_list, list):
        for sid in reused_list:
            if isinstance(sid, str) and sid.strip():
                sid_norm = sid.strip().lower()
                if sid_norm not in multi_sig_ids:
                    reused_ids.add(sid_norm)
    for sid, entry in timeline_by_id.items():
        if entry.get("source") == "existing" and sid not in multi_sig_ids:
            reused_ids.add(sid)

    return reused_sigs, reused_ids, hashes_by_sig


def _path_is_at_or_under_root(target_cmp: str, root_cmp: str) -> bool:
    """Return True when normalized `target_cmp` equals or sits beneath `root_cmp`, including
    filesystem/drive roots that already end in a separator (`/` or `E:\\`)."""
    if not target_cmp or not root_cmp:
        return False
    if target_cmp == root_cmp:
        return True
    seps = os.sep + (os.altsep or "")
    root_prefix = root_cmp if root_cmp[-1] in seps else (root_cmp + os.sep)
    return target_cmp.startswith(root_prefix)


def _pinned_roots_match_live_identity_for_path(
    target_path: Path,
    allowed_roots: list[tuple[str, tuple[int, int] | None]],
) -> tuple[bool, list[str]]:
    """Verify that every scan-time pinned root in `allowed_roots` covering `target_path` still
    exists as a non-dataless directory with its exact scan-time `(st_dev, st_ino)` identity.

    Returns `(ok, matched_root_strs)`. If the sync root was unmounted, replaced by a different
    directory/mount, turned into a dataless placeholder, or does not cover `target_path`, returns
    `(False, [])` so callers treat transcript presence as unknown rather than confirmed deleted.
    """
    norm_target = _normalize_entry_path(target_path)
    if not norm_target or not allowed_roots:
        return False, []
    ci_platform = sys.platform in ("darwin", "win32")
    norm_target_cmp = norm_target.lower() if ci_platform else norm_target
    matched_roots: list[str] = []
    for root_str, root_ident in allowed_roots:
        norm_root = _normalize_entry_path(root_str)
        if not norm_root:
            continue
        norm_root_cmp = norm_root.lower() if ci_platform else norm_root
        if not _path_is_at_or_under_root(norm_target_cmp, norm_root_cmp):
            continue
        try:
            st = os.stat(root_str)
        except OSError:
            return False, []
        if not stat.S_ISDIR(st.st_mode):
            return False, []
        if _stat_is_dataless(st):
            return False, []
        if root_ident is not None and (int(st.st_dev), int(st.st_ino)) != root_ident:
            return False, []
        matched_roots.append(norm_root)
    return bool(matched_roots), matched_roots


def _has_evicted_ancestor_within_roots(target_path: Path, matched_roots: list[str]) -> bool:
    """Return True if any ancestor directory between `target_path.parent` and `matched_roots`
    is dataless or has an `.icloud` directory stub (indicating eviction rather than deletion)."""
    if not matched_roots:
        return False
    ci_platform = sys.platform in ("darwin", "win32")
    root_cmps = {r.lower() if ci_platform else r for r in matched_roots}
    cur = target_path.parent
    for _ in range(128):
        norm_cur = _normalize_entry_path(cur)
        if not norm_cur:
            break
        cur_cmp = norm_cur.lower() if ci_platform else norm_cur
        if cur_cmp in root_cmps:
            break
        if is_dataless_file(cur):
            return True
        cur_stub = _icloud_stub_for(cur)
        stub_is_file, stub_err = _safe_is_file(cur_stub)
        if stub_err is not None or stub_is_file:
            return True
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return False


def _transcript_source_file_still_has_text_or_is_unreadable(
    src_path: str,
    *,
    expected_segment_id: str | None = None,
    expected_sha256: str | None = None,
    expected_text_sha256: str | None = None,
    allowed_roots: list[tuple[str, tuple[int, int] | None]] | None = None,
) -> bool:
    """Return True if `src_path` is cloud-only, out-of-scope, unreadable, a dangling symlink,
    its scan-time pinned sync root changed/unmounted, or it still contains the matching recording's
    phone text (checking manifest/ZIP recording identity and cached text digest)."""
    p = Path(src_path)
    matched_roots: list[str] = []
    if allowed_roots:
        roots_ok, matched_roots = _pinned_roots_match_live_identity_for_path(p, allowed_roots)
        if not roots_ok:
            return True
        if not _is_symlink_target_within_roots(p, allowed_roots):
            return True
    is_file, file_err = _safe_is_file(p)
    if file_err is not None:
        return True
    if not is_file:
        # Check the directory entry itself with `lstat` before concluding deletion: a dangling
        # symlink (e.g. target on an unmounted drive or evicted path) is still present and
        # unreadable, NOT a removed sidecar.
        try:
            lst = os.lstat(p)
        except (FileNotFoundError, NotADirectoryError):
            lst = None
        except OSError:
            return True
        if lst is not None and stat.S_ISLNK(lst.st_mode):
            return True
        stub = _icloud_stub_for(p)
        if allowed_roots and not _is_symlink_target_within_roots(stub, allowed_roots):
            return True
        stub_is_file, stub_err = _safe_is_file(stub)
        if stub_err is not None or stub_is_file:
            return True
        if allowed_roots:
            if _has_evicted_ancestor_within_roots(p, matched_roots):
                return True
            post_ok, _ = _pinned_roots_match_live_identity_for_path(p, allowed_roots)
            if not post_ok:
                return True
        return False
    if is_dataless_file(p):
        return True
    lower = p.name.lower()

    def _matches_manifest_identity_and_text(data: dict[str, Any]) -> bool:
        found_id = str(data.get("id") or data.get("segmentID") or "").strip().lower()
        if expected_segment_id and found_id and found_id != expected_segment_id:
            return False
        found_sha = str(data.get("sha256") or "").strip().lower()
        if expected_sha256 and found_sha and found_sha != expected_sha256:
            return False
        found_text = _extract_manifest_transcript_text(data)
        if found_text is None:
            return False
        if expected_text_sha256 and _text_sha256_short(found_text) != expected_text_sha256:
            return False
        return True

    try:
        if lower.endswith(".ctxaudio.zip"):
            nonblock_flag = getattr(os, "O_NONBLOCK", 0)
            if allowed_roots:
                if _supports_dir_fd_open():
                    zfd = _open_contained_readonly_fd(
                        p,
                        allowed_roots,
                        os.O_RDONLY | nonblock_flag,
                        allow_external_leaf_symlink=False,
                    )
                    try:
                        zfp = os.fdopen(zfd, "rb")
                    except BaseException:
                        try:
                            os.close(zfd)
                        except OSError:
                            pass
                        raise
                    with zfp, zipfile.ZipFile(zfp, "r") as zf:
                        manifest_name = next((n for n in zf.namelist() if n.endswith("manifest.json")), None)
                        if not manifest_name:
                            return True
                        data = _read_bounded_zip_manifest_json(zf, manifest_name)
                        return _matches_manifest_identity_and_text(data)
                resolved_p = p.resolve(strict=True)
                if (
                    not _is_symlink_target_within_roots(p, allowed_roots)
                    or _match_resolved_dir_to_pinned_root(resolved_p.parent, allowed_roots) is None
                ):
                    return True
                pre_st = os.lstat(resolved_p)
                if stat.S_ISLNK(pre_st.st_mode) or not stat.S_ISREG(pre_st.st_mode):
                    return True
                if _stat_is_dataless(pre_st):
                    return True
                pre_ident = (int(pre_st.st_dev), int(pre_st.st_ino))
                open_flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | nonblock_flag
                zfd = os.open(str(resolved_p), open_flags)
                zfp_fb = None
                try:
                    zf_st = os.fstat(zfd)
                    if (
                        not stat.S_ISREG(zf_st.st_mode)
                        or _stat_is_dataless(zf_st)
                        or (int(zf_st.st_dev), int(zf_st.st_ino)) != pre_ident
                    ):
                        return True
                    if not _is_symlink_target_within_roots(p, allowed_roots) or p.resolve(strict=True) != resolved_p:
                        return True
                    zfp_fb = os.fdopen(zfd, "rb")
                    zfd = -1
                    with zipfile.ZipFile(zfp_fb, "r") as zf:
                        manifest_name = next((n for n in zf.namelist() if n.endswith("manifest.json")), None)
                        if not manifest_name:
                            return True
                        data = _read_bounded_zip_manifest_json(zf, manifest_name)
                        return _matches_manifest_identity_and_text(data)
                finally:
                    if zfp_fb is not None:
                        try:
                            zfp_fb.close()
                        except OSError:
                            pass
                    if zfd >= 0:
                        try:
                            os.close(zfd)
                        except OSError:
                            pass
            with zipfile.ZipFile(p, "r") as zf:
                manifest_name = next((n for n in zf.namelist() if n.endswith("manifest.json")), None)
                if not manifest_name:
                    return True
                data = _read_bounded_zip_manifest_json(zf, manifest_name)
                return _matches_manifest_identity_and_text(data)
        raw = (
            _read_contained_text_file(p, allowed_roots).strip()
            if allowed_roots
            else p.read_text(encoding="utf-8").strip()
        )
        if lower.endswith(".json"):
            # Empty or whitespace-only JSON files may be partially synced/truncated; let
            # `json.loads` raise so we conservatively treat them as unreadable rather than
            # confirmed deletion (a valid JSON file with empty text parses as `{"text": ""}`).
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                return True
            if ".transcript-" in lower:
                raw_tx = parsed.get("text")
                if not (isinstance(raw_tx, str) and raw_tx.strip()):
                    return False
                if expected_text_sha256 and _text_sha256_short(raw_tx.strip()) != expected_text_sha256:
                    return False
                return True
            return _matches_manifest_identity_and_text(parsed)
        if not raw:
            return False
        if expected_text_sha256 and _text_sha256_short(raw) != expected_text_sha256:
            return False
        return True
    except Exception:
        return True


def _is_cached_existing_text_confirmed_removed(
    cached: dict[str, Any],
    tl_entry: dict[str, Any] | None,
    seg: SegmentRecord,
    scanned_dirs: Iterable[str] | _NormalizedPathSet | None = None,
    incomplete_paths: Iterable[str] | _NormalizedPathSet | None = None,
) -> bool:
    """Return True ONLY when discovery actually reached the original transcript source and confirmed removal."""
    inc_set = _as_normalized_path_set(incomplete_paths)
    scanned_set = _as_normalized_path_set(scanned_dirs) if scanned_dirs is not None else None
    src_path = tl_entry.get("existing_text_source_path") if isinstance(tl_entry, dict) else None
    expected_text_sha: str | None = None
    if isinstance(tl_entry, dict) and isinstance(tl_entry.get("existing_text_sha256"), str):
        expected_text_sha = tl_entry["existing_text_sha256"].strip() or None
    if expected_text_sha is None:
        raw_h_by_sig = cached.get("reused_existing_hashes_by_sig")
        if isinstance(raw_h_by_sig, dict):
            cand_h = raw_h_by_sig.get(_sig_key(seg.segment_id, seg.sha256, seg.sequence))
            if isinstance(cand_h, str) and cand_h.strip():
                expected_text_sha = cand_h.strip()
    if expected_text_sha is None:
        raw_h = cached.get("reused_existing_hashes")
        if isinstance(raw_h, dict):
            cand_h = raw_h.get(seg.segment_id)
            if isinstance(cand_h, str) and cand_h.strip():
                expected_text_sha = cand_h.strip()
    cached_roots = cached.get("scanned_dirs") if isinstance(cached.get("scanned_dirs"), list) else None
    if isinstance(src_path, str) and src_path.strip():
        # When the exact source file that supplied cached phone text is recorded, check THAT
        # specific directory entry path and its accessibility directly rather than dereferencing
        # a symlink to an intact target or letting an unrelated sidecar mask confirmed deletion.
        norm_src = _normalize_entry_path(src_path)
        if not norm_src:
            return False
        if scanned_set is not None:
            if not _is_normalized_path_within_set(norm_src, scanned_set):
                return False
            if inc_set and _is_normalized_path_within_set(norm_src, inc_set):
                return False
            if _is_path_blocked_by_unpaired_prefix(norm_src, inc_set):
                return False
            # If discovery already parsed this exact manifest entry cleanly (including a readable
            # symlinked manifest pointing outside the scanned root), use the already-observed
            # embedded transcript content to confirm removal without reopening the target.
            if norm_src in seg.observed_manifest_texts_by_path:
                obs_tx = seg.observed_manifest_texts_by_path[norm_src]
                if obs_tx is None:
                    return True
                if expected_text_sha and _text_sha256_short(obs_tx) != expected_text_sha:
                    return True
                return False
            pinned_from_scanned = list(getattr(scanned_set, "_pinned_roots", ()))
            if pinned_from_scanned:
                allowed_src_roots = pinned_from_scanned
            elif seg.allowed_audio_roots:
                # Retain the scan-time `(root_str, (st_dev, st_ino))` identities recorded during
                # discovery rather than re-statting `scanned_set` after a possible unmount/swap.
                ci_platform = sys.platform in ("darwin", "win32")
                scanned_cmps = {
                    (r.lower() if ci_platform else r)
                    for r in scanned_set
                    if isinstance(r, str) and r
                }
                allowed_src_roots = [
                    (r_str, r_ident)
                    for r_str, r_ident in seg.allowed_audio_roots
                    if (
                        (_normalize_entry_path(r_str) or "").lower()
                        if ci_platform
                        else (_normalize_entry_path(r_str) or "")
                    )
                    in scanned_cmps
                ]
                if not allowed_src_roots:
                    return False
            else:
                allowed_src_roots = _resolve_containment_roots([Path(r) for r in scanned_set])
                if not allowed_src_roots:
                    return False
            if _transcript_source_file_still_has_text_or_is_unreadable(
                norm_src,
                expected_segment_id=seg.segment_id,
                expected_sha256=seg.sha256 or None,
                expected_text_sha256=expected_text_sha,
                allowed_roots=allowed_src_roots,
            ):
                return False
            return True
        if seg.manifest_path is not None:
            src_parent = _normalize_resolved_path(Path(norm_src).parent)
            mp_parent = _normalize_resolved_path(seg.manifest_path.parent)
            if src_parent != mp_parent:
                src_pid = _file_identity(Path(src_parent)) if src_parent else None
                mp_pid = _file_identity(Path(mp_parent)) if mp_parent else None
                if src_pid is None or src_pid != mp_pid:
                    return False
            if inc_set and _is_normalized_path_within_set(norm_src, inc_set):
                return False
            if _is_path_blocked_by_unpaired_prefix(norm_src, inc_set):
                return False
            if norm_src in seg.observed_manifest_texts_by_path:
                obs_tx = seg.observed_manifest_texts_by_path[norm_src]
                if obs_tx is None:
                    return True
                if expected_text_sha and _text_sha256_short(obs_tx) != expected_text_sha:
                    return True
                return False
            allowed_src_roots = (
                list(seg.allowed_audio_roots)
                if seg.allowed_audio_roots
                else _resolve_containment_roots([Path(mp_parent)])
                if mp_parent
                else []
            )
            if not allowed_src_roots:
                return False
            if _transcript_source_file_still_has_text_or_is_unreadable(
                norm_src,
                expected_segment_id=seg.segment_id,
                expected_sha256=seg.sha256 or None,
                expected_text_sha256=expected_text_sha,
                allowed_roots=allowed_src_roots,
            ):
                return False
            return True
        return False
    # Original transcript source path is unknown (older cache): fall back to segment-wide sidecar flags.
    if seg.transcript_pending_download or seg.transcript_unreadable:
        return False
    if cached_roots:
        valid_roots = [r for r in cached_roots if isinstance(r, str) and r.strip()]
        if valid_roots:
            valid_root_set = _as_normalized_path_set(valid_roots)
            if scanned_set is not None:
                if not valid_root_set or not all(
                    _is_normalized_path_within_set(r, scanned_set) for r in valid_root_set
                ):
                    return False
                if inc_set and (
                    any(_is_normalized_path_within_set(r, inc_set) for r in valid_root_set)
                    or any(_is_normalized_path_within_set(inc, valid_root_set) for inc in inc_set)
                ):
                    return False
                return True
            if seg.manifest_path is not None:
                norm_mp = _normalize_resolved_path(seg.manifest_path)
                if not norm_mp or not _is_normalized_path_within_set(norm_mp, valid_root_set):
                    return False
                if inc_set and _is_normalized_path_within_set(norm_mp, inc_set):
                    return False
                return True
            return False
    # Untracked legacy cache with no text-source provenance: when `scanned_dirs` is explicitly
    # supplied (CLI execution on a chosen sync root), preserve cached phone text rather than
    # assuming another sync root's text was deleted.
    if scanned_set is not None:
        return False
    return True


def _source_segment_index(
    cached: dict[str, Any],
) -> tuple[dict[tuple[str, str, int], str], dict[tuple[str, str, int], list[str]]]:
    """Index `cached['source_segments']` once per group for O(1) audio content SHA and manifest-path lookups."""
    csha_by_sig: dict[tuple[str, str, int], str] = {}
    paths_by_sig: dict[tuple[str, str, int], list[str]] = {}
    raw_src = cached.get("source_segments")
    if not isinstance(raw_src, list):
        return csha_by_sig, paths_by_sig
    for item in raw_src:
        if not isinstance(item, dict):
            continue
        sid = item.get("segment_id")
        sha = item.get("sha256")
        seq = item.get("sequence")
        if not (isinstance(sid, str) and isinstance(sha, str) and isinstance(seq, int)):
            continue
        sig = (sid, sha, seq)
        if sig not in csha_by_sig and isinstance(item.get("audio_content_sha256"), str):
            val = item["audio_content_sha256"].strip().lower()
            if val:
                csha_by_sig[sig] = val
        mpath = item.get("source_manifest_path")
        mpaths = item.get("source_manifest_paths")
        if (isinstance(mpath, str) and mpath.strip()) or isinstance(mpaths, list):
            plist = paths_by_sig.setdefault(sig, [])
            if isinstance(mpath, str) and mpath.strip():
                norm_mp = _normalize_entry_path(mpath)
                if norm_mp and norm_mp not in plist:
                    plist.append(norm_mp)
            if isinstance(mpaths, list):
                for mp in mpaths:
                    if isinstance(mp, str) and mp.strip():
                        norm_mp = _normalize_entry_path(mp)
                        if norm_mp and norm_mp not in plist:
                            plist.append(norm_mp)
    return csha_by_sig, paths_by_sig


def _expected_audio_content_sha_for_sig(
    cached: dict[str, Any],
    tl_entry: dict[str, Any] | None,
    sig: tuple[str, str, int],
    *,
    src_csha_by_sig: dict[tuple[str, str, int], str] | None = None,
) -> str | None:
    if isinstance(tl_entry, dict) and isinstance(tl_entry.get("audio_content_sha256"), str):
        val = tl_entry["audio_content_sha256"].strip().lower()
        if val:
            return val
    if src_csha_by_sig is not None:
        return src_csha_by_sig.get(sig)
    raw_src = cached.get("source_segments")
    if isinstance(raw_src, list):
        sid, sha, seq = sig
        for src_item in raw_src:
            if (
                isinstance(src_item, dict)
                and src_item.get("segment_id") == sid
                and src_item.get("sha256") == sha
                and src_item.get("sequence") == seq
                and isinstance(src_item.get("audio_content_sha256"), str)
            ):
                val = src_item["audio_content_sha256"].strip().lower()
                if val:
                    return val
    return None


def _stored_manifest_paths_for_sig(
    cached: dict[str, Any],
    sig: tuple[str, str, int],
    *,
    src_paths_by_sig: dict[tuple[str, str, int], list[str]] | None = None,
) -> list[str]:
    if src_paths_by_sig is not None:
        return list(src_paths_by_sig.get(sig, ()))
    paths: list[str] = []
    raw_src = cached.get("source_segments")
    if not isinstance(raw_src, list):
        return paths
    sid, sha, seq = sig
    for item in raw_src:
        if not isinstance(item, dict):
            continue
        if (
            item.get("segment_id") != sid
            or item.get("sha256") != sha
            or item.get("sequence") != seq
        ):
            continue
        mpath = item.get("source_manifest_path")
        if isinstance(mpath, str) and mpath.strip():
            norm_mp = _normalize_entry_path(mpath)
            if norm_mp and norm_mp not in paths:
                paths.append(norm_mp)
        mpaths = item.get("source_manifest_paths")
        if isinstance(mpaths, list):
            for mp in mpaths:
                if isinstance(mp, str) and mp.strip():
                    norm_mp = _normalize_entry_path(mp)
                    if norm_mp and norm_mp not in paths:
                        paths.append(norm_mp)
    return paths


def _hashless_segment_identity_verified(
    cached: dict[str, Any],
    tl_entry: dict[str, Any] | None,
    seg: SegmentRecord,
    *,
    cached_sig: tuple[str, str, int] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
    src_csha_by_sig: dict[tuple[str, str, int], str] | None = None,
    src_paths_by_sig: dict[tuple[str, str, int], list[str]] | None = None,
) -> bool:
    """Verify recording identity for hashless (`sha256 == ''`) segments before reusing cached text.

    Requires either a single unanimous materialized audio content SHA-256 matching the cached
    fingerprint or matching original manifest / transcript-source directory entry used for sibling
    lookup (and rejects whenever materialized local audio candidates conflict, disagree with the
    stored fingerprint, or only share a symlink/hardlink target across distinct sync directories).
    """
    if seg.sha256:
        return True
    sig = cached_sig if cached_sig is not None else (seg.segment_id, seg.sha256, seg.sequence)
    expected_csha = _expected_audio_content_sha_for_sig(
        cached, tl_entry, sig, src_csha_by_sig=src_csha_by_sig
    )
    sole_csha, has_conflict = _single_verified_audio_content_sha256(seg, fingerprint_cache=fingerprint_cache)
    if has_conflict:
        return False
    if expected_csha and sole_csha is not None:
        return sole_csha == expected_csha
    orig_paths = _stored_manifest_paths_for_sig(cached, sig, src_paths_by_sig=src_paths_by_sig)
    if isinstance(tl_entry, dict):
        tx_src = tl_entry.get("existing_text_source_path")
        if isinstance(tx_src, str) and tx_src.strip():
            norm_tx = _normalize_entry_path(tx_src)
            if norm_tx and norm_tx not in orig_paths:
                orig_paths.append(norm_tx)
    cur_paths: list[str] = []
    for p in [seg.manifest_path, *seg.alternate_manifest_paths, seg.transcript_source_path]:
        if p is not None:
            norm_p = _normalize_entry_path(p)
            if norm_p and norm_p not in cur_paths:
                cur_paths.append(norm_p)
    if _same_directory_entry_paths(orig_paths, cur_paths):
        return True
    return False


def _segment_matches_cached(
    cached: dict[str, Any],
    seg: SegmentRecord,
    stored_sig: set[tuple[str, str, int]],
    timeline_by_sig: dict[tuple[str, str, int], dict[str, Any]],
    timeline_by_id: dict[str, dict[str, Any]],
    multi_sig_ids: set[str],
    reused_sigs: set[tuple[str, str, int]],
    reused_ids: set[str],
    reused_hashes_by_sig: dict[str, str],
    asr_override_sigs: set[tuple[str, str, int]],
    *,
    include_existing: bool = False,
    scanned_dirs: list[str] | None = None,
    incomplete_paths: list[str] | set[str] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
    src_csha_by_sig: dict[tuple[str, str, int], str] | None = None,
    src_paths_by_sig: dict[tuple[str, str, int], list[str]] | None = None,
) -> bool:
    """Check whether a single visible segment is validly covered by `cached` (keyed by full signature)."""
    sig = (seg.segment_id, seg.sha256, seg.sequence)
    if sig not in stored_sig:
        return False

    tl_entry = timeline_by_sig.get(sig)
    if tl_entry is None and seg.segment_id not in multi_sig_ids:
        tl_entry = timeline_by_id.get(seg.segment_id)

    reused_hashes = (
        cached.get("reused_existing_hashes")
        if isinstance(cached.get("reused_existing_hashes"), dict)
        else {}
    )
    if sig in reused_sigs:
        was_reused = True
    elif isinstance(tl_entry, dict) and isinstance(tl_entry.get("source"), str):
        was_reused = tl_entry.get("source") == "existing"
    elif seg.segment_id not in multi_sig_ids:
        was_reused = seg.segment_id in reused_ids
    else:
        was_reused = False

    if include_existing:
        if was_reused:
            return False
        if not seg.sha256:
            expected_content_sha = _expected_audio_content_sha_for_sig(
                cached, tl_entry, sig, src_csha_by_sig=src_csha_by_sig
            )
            sole_csha, has_conflict = _single_verified_audio_content_sha256(
                seg, fingerprint_cache=fingerprint_cache
            )
            if has_conflict or not expected_content_sha or sole_csha != expected_content_sha:
                return False
        return True

    cur_text = (seg.existing_transcript or "").strip()
    if was_reused:
        if cur_text:
            if not seg.sha256:
                sole_csha, has_conflict = _single_verified_audio_content_sha256(
                    seg, fingerprint_cache=fingerprint_cache
                )
                if has_conflict:
                    return False
                expected_csha = _expected_audio_content_sha_for_sig(
                    cached, tl_entry, sig, src_csha_by_sig=src_csha_by_sig
                )
                if expected_csha and sole_csha is not None and sole_csha != expected_csha:
                    return False
            expected_hash: str | None = None
            if isinstance(tl_entry, dict) and isinstance(tl_entry.get("existing_text_sha256"), str):
                expected_hash = tl_entry["existing_text_sha256"]
            elif _sig_key(*sig) in reused_hashes_by_sig:
                expected_hash = reused_hashes_by_sig[_sig_key(*sig)]
            elif seg.segment_id not in multi_sig_ids and isinstance(reused_hashes.get(seg.segment_id), str):
                expected_hash = reused_hashes[seg.segment_id]
            if isinstance(expected_hash, str) and _text_sha256_short(cur_text) != expected_hash:
                return False
        else:
            # For hashless manifests (`sha256 == ''`), require verified recording identity (matching
            # audio content or original manifest/text-source provenance) before reusing cached phone
            # text — inability to prove deletion in another root is not proof the recordings match.
            if not seg.sha256 and not _hashless_segment_identity_verified(
                cached,
                tl_entry,
                seg,
                fingerprint_cache=fingerprint_cache,
                src_csha_by_sig=src_csha_by_sig,
                src_paths_by_sig=src_paths_by_sig,
            ):
                return False
            # Distinguish an evicted, unreadable, or unselected-source transcript (preserve cached text)
            # from phone text confirmed removed from the readable source that originally supplied it.
            if _is_cached_existing_text_confirmed_removed(
                cached, tl_entry, seg, scanned_dirs, incomplete_paths=incomplete_paths
            ):
                return False
        if isinstance(tl_entry, dict):
            cached_started = tl_entry.get("started_at_ms")
            cached_ended = tl_entry.get("ended_at_ms")
            cached_dur = tl_entry.get("duration_seconds")
            if isinstance(cached_started, int) and cached_started != seg.started_at_ms:
                return False
            if isinstance(cached_ended, int) and cached_ended != seg.ended_at_ms:
                return False
            if bool(tl_entry.get("duration_unknown")):
                if seg.duration_seconds > 0:
                    return False
                # If audio was previously cloud-only (probe had not failed on a local file), failed
                # only because no external decoder (`afconvert`/`ffmpeg`) was installed at the time
                # and a decoder is now available, or ANY local audio copy appeared/changed since a
                # failed probe, invalidate so `transcribe` retries duration probing.
                cur_stamps = _all_local_audio_stamps(seg)
                if cur_stamps:
                    if not bool(tl_entry.get("duration_probe_failed")):
                        return False
                    if (
                        tl_entry.get("duration_probe_failed_reason") == "missing_decoder"
                        and _has_external_audio_decoder()
                    ):
                        return False
                    if tl_entry.get("duration_probe_failed_reason") == "timeout":
                        return False
                    failed_stamps = tl_entry.get("duration_probe_failed_stamps")
                    if isinstance(failed_stamps, list):
                        if cur_stamps != failed_stamps:
                            return False
                    else:
                        failed_stamp = tl_entry.get("duration_probe_failed_stamp")
                        local_audio = _local_audio_target(seg)
                        cur_stamp = _audio_file_stamp(local_audio) if local_audio is not None else None
                        if len(cur_stamps) > 1:
                            return False
                        if (
                            isinstance(failed_stamp, dict)
                            and cur_stamp is not None
                            and any(
                                failed_stamp.get(k) != cur_stamp[k]
                                for k in ("dev", "ino", "size", "mtime_ns", "ctime_ns")
                            )
                        ):
                            return False
            elif tl_entry.get("duration_source") == "audio" and seg.duration_seconds <= 0:
                if not seg.sha256:
                    expected_csha = _expected_audio_content_sha_for_sig(
                        cached, tl_entry, sig, src_csha_by_sig=src_csha_by_sig
                    )
                    sole_csha, has_conflict = _single_verified_audio_content_sha256(
                        seg, fingerprint_cache=fingerprint_cache
                    )
                    if has_conflict or (expected_csha and sole_csha != expected_csha):
                        return False
            elif isinstance(cached_dur, (int, float)) and not isinstance(cached_dur, bool):
                if not math.isfinite(float(cached_dur)) or abs(float(cached_dur) - seg.duration_seconds) > 0.01:
                    return False
    else:
        # For hashless ASR manifests (`sha256 == ""`), require a single unanimous stored content
        # fingerprint against materialized local audio before treating the cached ASR as current.
        if not seg.sha256:
            expected_content_sha = _expected_audio_content_sha_for_sig(
                cached, tl_entry, sig, src_csha_by_sig=src_csha_by_sig
            )
            sole_csha, has_conflict = _single_verified_audio_content_sha256(
                seg, fingerprint_cache=fingerprint_cache
            )
            if has_conflict or not expected_content_sha or sole_csha != expected_content_sha:
                return False
        # In default mode, if an on-device transcript sidecar arrives after ASR was cached
        # (and neither the whole cache nor this segment was created via explicit ASR override),
        # invalidate so the on-device text takes priority while preserving explicit ASR overrides.
        if (
            cur_text
            and not bool(cached.get("include_existing", False))
            and sig not in asr_override_sigs
        ):
            return False

    return True


def _verified_cached_segment_signatures(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    include_existing: bool = False,
    scanned_dirs: list[str] | None = None,
    incomplete_paths: list[str] | set[str] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> set[tuple[str, str, int]] | None:
    """Return verified visible `(segment_id, sha256, sequence)` tuples for a `source_segments` cache, or `None` for legacy caches."""
    if not isinstance(cached, dict) or bool(cached.get("incomplete")):
        return set()
    if "source_segments" not in cached:
        return None
    stored_sig = _signature_tuples(cached.get("source_segments"))
    if stored_sig is None:
        return set()
    src_csha_by_sig, src_paths_by_sig = _source_segment_index(cached)
    ambiguous_dup_sigs = (
        _duplicate_signatures_in_entries(cached.get("source_segments"))
        | _duplicate_signatures_in_entries(cached.get("timeline_segments"))
        | _duplicate_signatures_in_group(group)
    )
    timeline_by_sig, timeline_by_id, multi_sig_ids = _timeline_index(cached, stored_sig)
    reused_sigs, reused_ids, reused_hashes_by_sig = _reused_signatures_index(
        cached, timeline_by_sig, timeline_by_id, multi_sig_ids
    )
    asr_override_sigs = _signature_tuples(cached.get("asr_override_signatures")) or set()
    return {
        (seg.segment_id, seg.sha256, seg.sequence)
        for seg in group.segments
        if (seg.segment_id, seg.sha256, seg.sequence) not in ambiguous_dup_sigs
        and _segment_matches_cached(
            cached,
            seg,
            stored_sig,
            timeline_by_sig,
            timeline_by_id,
            multi_sig_ids,
            reused_sigs,
            reused_ids,
            reused_hashes_by_sig,
            asr_override_sigs,
            include_existing=include_existing,
            scanned_dirs=scanned_dirs,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=src_csha_by_sig,
            src_paths_by_sig=src_paths_by_sig,
        )
    }


def _timeline_entry_bounds(item: Any) -> tuple[float, float] | None:
    """Return finite `(offset_start, offset_end)` bounds for a cached timeline entry.

    For phone-text (`source == "existing"`) entries, a missing endpoint may be reconstructed from
    `duration_seconds` or `started_at_ms`/`ended_at_ms`. For ASR entries (`source != "existing"`),
    playback offsets come from decoded audio length rather than wall-clock capture timestamps, so
    capture timestamps are NEVER used as exact playback bounds (leaving missing ASR bounds open).
    """
    if not isinstance(item, dict):
        return None
    sid = item.get("segment_id")
    if not isinstance(sid, str) or not sid.strip():
        return None
    ts_start = _finite_timestamp(item.get("offset_start"))
    ts_end = _finite_timestamp(item.get("offset_end"))
    is_existing_entry = item.get("source") == "existing"
    dur = _finite_timestamp(item.get("duration_seconds"))
    derived_dur: float | None = None
    if is_existing_entry:
        if dur is not None and dur > 0.0:
            derived_dur = dur
        else:
            s_ms = _finite_timestamp(item.get("started_at_ms"))
            e_ms = _finite_timestamp(item.get("ended_at_ms"))
            if s_ms is not None and e_ms is not None and e_ms > s_ms:
                derived_dur = (e_ms - s_ms) / 1000.0
            elif (
                dur is not None
                and dur == 0.0
                and not bool(item.get("duration_unknown"))
                and item.get("duration_source") in ("audio", "manifest")
            ):
                derived_dur = 0.0
    else:
        # ASR entries: ONLY accept verified decoded-audio playback bounds (never capture timestamps
        # or manifest/unknown durations).
        if bool(item.get("duration_unknown")) or item.get("duration_source") == "manifest":
            return None
        if dur is not None and dur > 0.0:
            derived_dur = dur
        elif dur is not None and dur == 0.0 and item.get("duration_source") == "audio":
            derived_dur = 0.0
    if ts_start is not None and ts_end is None and derived_dur is not None:
        ts_end = ts_start + derived_dur
    elif ts_start is None and ts_end is not None and derived_dur is not None:
        ts_start = max(0.0, ts_end - derived_dur)
    if ts_start is None or ts_end is None or ts_end < ts_start:
        return None
    return (ts_start, ts_end)


def _timeline_entry_conservative_bounds(item: Any) -> tuple[float, float, bool] | None:
    """Return `(lo, hi, is_unbounded)` for a cached timeline entry.

    Exact entries return `(ts_start, ts_end, False)`. Entries whose start or end cannot be
    established expand conservatively to `float("-inf")` / `float("inf")` with `is_unbounded=True`
    so boundary-spanning speech across an unbounded omitted clip is never silently kept.
    """
    if not isinstance(item, dict):
        return None
    sid = item.get("segment_id")
    if not isinstance(sid, str) or not sid.strip():
        return None
    exact = _timeline_entry_bounds(item)
    if exact is not None:
        return (exact[0], exact[1], False)
    ts_start = _finite_timestamp(item.get("offset_start"))
    ts_end = _finite_timestamp(item.get("offset_end"))
    if ts_start is not None and ts_end is None:
        return (ts_start, float("inf"), True)
    if ts_start is None and ts_end is not None:
        return (float("-inf"), ts_end, True)
    return (float("-inf"), float("inf"), True)


def _overlapped_timeline_entries(
    u_start: float,
    u_end: float,
    timeline_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return cached timeline segment entries overlapping `[u_start, u_end]` (with 15ms rounding guard)."""
    eps = 0.015
    overlapped: list[dict[str, Any]] = []
    is_point = (u_end - u_start) <= eps
    for item in timeline_entries:
        bounds = _timeline_entry_conservative_bounds(item)
        if bounds is None:
            continue
        ts_start, ts_end, _ = bounds
        if is_point:
            if ts_start - eps <= u_start <= ts_end + eps:
                overlapped.append(item)
        else:
            if u_end > ts_start + eps and u_start < ts_end - eps:
                overlapped.append(item)
    return overlapped


class _TimelineIntervalIndex:
    """Sorted prefix-max interval index answering bounded timeline overlap queries in O(log M + k),
    while indexing open-ended/unbounded entries separately so a single missing end never turns
    bounded lookups quadratic."""

    def __init__(self, timeline_entries: list[dict[str, Any]]) -> None:
        bounded_items: list[tuple[float, float, int, dict[str, Any]]] = []
        open_right_items: list[tuple[float, int, dict[str, Any]]] = []
        open_left_items: list[tuple[float, int, dict[str, Any]]] = []
        self._open_both_entries: list[dict[str, Any]] = []
        self._unbounded_entry_ids: set[int] = set()
        for idx, item in enumerate(timeline_entries):
            bounds = _timeline_entry_conservative_bounds(item)
            if bounds is None:
                continue
            ts_start, ts_end, is_unbounded = bounds
            if is_unbounded:
                self._unbounded_entry_ids.add(id(item))
                if math.isfinite(ts_start) and math.isinf(ts_end):
                    open_right_items.append((ts_start, idx, item))
                elif math.isinf(ts_start) and math.isfinite(ts_end):
                    open_left_items.append((ts_end, idx, item))
                else:
                    self._open_both_entries.append(item)
            else:
                bounded_items.append((ts_start, ts_end, idx, item))
        bounded_items.sort(key=lambda t: (t[0], t[1], t[2]))
        self._starts: list[float] = []
        self._ends: list[float] = []
        self._prefix_max_end: list[float] = []
        self._entries: list[dict[str, Any]] = []
        running_max = float("-inf")
        for ts_start, ts_end, _idx, entry in bounded_items:
            self._starts.append(ts_start)
            self._ends.append(ts_end)
            if ts_end > running_max:
                running_max = ts_end
            self._prefix_max_end.append(running_max)
            self._entries.append(entry)

        open_right_items.sort(key=lambda t: (t[0], t[1]))
        self._open_right_starts: list[float] = [t[0] for t in open_right_items]
        self._open_right_entries: list[dict[str, Any]] = [t[2] for t in open_right_items]

        open_left_items.sort(key=lambda t: (t[0], t[1]))
        self._open_left_ends: list[float] = [t[0] for t in open_left_items]
        self._open_left_entries: list[dict[str, Any]] = [t[2] for t in open_left_items]

    def is_unbounded(self, entry: dict[str, Any]) -> bool:
        return id(entry) in self._unbounded_entry_ids

    @property
    def has_unbounded_entries(self) -> bool:
        return bool(self._unbounded_entry_ids)

    def overlapping(self, u_start: float, u_end: float) -> list[dict[str, Any]]:
        eps = 0.015
        pad = 1e-9
        is_point = (u_end - u_start) <= eps
        out: list[dict[str, Any]] = []
        if self._entries:
            if is_point:
                hi = bisect.bisect_right(self._starts, u_start + eps + pad)
                lo = bisect.bisect_left(self._prefix_max_end, u_start - eps - pad, 0, hi)
                for i in range(lo, hi):
                    if self._starts[i] - eps <= u_start <= self._ends[i] + eps:
                        out.append(self._entries[i])
            else:
                hi = bisect.bisect_right(self._starts, u_end - eps + pad)
                lo = bisect.bisect_left(self._prefix_max_end, u_start + eps - pad, 0, hi)
                for i in range(lo, hi):
                    if u_end > self._starts[i] + eps and u_start < self._ends[i] - eps:
                        out.append(self._entries[i])
        if self._open_right_starts:
            if is_point:
                hi_r = bisect.bisect_right(self._open_right_starts, u_start + eps + pad)
                for i in range(hi_r):
                    if self._open_right_starts[i] - eps <= u_start:
                        out.append(self._open_right_entries[i])
            else:
                hi_r = bisect.bisect_right(self._open_right_starts, u_end - eps + pad)
                for i in range(hi_r):
                    if u_end > self._open_right_starts[i] + eps:
                        out.append(self._open_right_entries[i])
        if self._open_left_ends:
            if is_point:
                lo_l = bisect.bisect_left(self._open_left_ends, u_start - eps - pad)
                for i in range(lo_l, len(self._open_left_ends)):
                    if u_start <= self._open_left_ends[i] + eps:
                        out.append(self._open_left_entries[i])
            else:
                lo_l = bisect.bisect_left(self._open_left_ends, u_start + eps - pad)
                for i in range(lo_l, len(self._open_left_ends)):
                    if u_start < self._open_left_ends[i] - eps:
                        out.append(self._open_left_entries[i])
        if self._open_both_entries:
            out.extend(self._open_both_entries)
        return out


def _scope_acoustic_evidence(
    cached: dict[str, Any],
    scoped: dict[str, Any],
    scoped_utterances: list[dict[str, Any]],
) -> None:
    """Filter `languages`, `speakers`, `speaker_count`, and `cluster_similarity_matrix` to `scoped_utterances`.

    Never copy omitted speakers' similarity scores or omitted languages into scoped exports;
    full-session acoustic metadata stays strictly in the on-disk cache.
    """
    scoped.pop("original_languages", None)
    scoped.pop("original_cluster_similarity_matrix", None)
    orig_langs = cached.get("languages")
    if isinstance(orig_langs, list):
        scoped_langs = sorted(
            {
                str(u["lang"])
                for u in scoped_utterances
                if isinstance(u.get("lang"), str)
                and u["lang"]
                and str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
            }
        )
        scoped["languages"] = scoped_langs

    orig_speakers = cached.get("speakers")
    if isinstance(orig_speakers, dict) and orig_speakers:
        scoped_speakers: dict[str, dict[str, Any]] = {}
        for label, info in orig_speakers.items():
            members = [u for u in scoped_utterances if u.get("speaker") == label]
            if not members:
                continue
            total_dur = sum(
                max(0.0, _safe_timestamp_or_zero(u.get("end")) - _safe_timestamp_or_zero(u.get("start"))) for u in members
            )
            best_u = max(members, key=lambda u: len(str(u.get("text") or "")))
            updated_info = dict(info) if isinstance(info, dict) else {}
            updated_info["utterance_count"] = len(members)
            updated_info["duration_seconds"] = round(total_dur, 1)
            updated_info["representative_quote"] = {
                "start": best_u.get("start"),
                "text": str(best_u.get("text") or "")[:120],
            }
            scoped_speakers[label] = updated_info
        scoped["speakers"] = scoped_speakers
        scoped["speaker_count"] = len(scoped_speakers)
        if not scoped_speakers:
            scoped["diarized"] = False
        orig_matrix = cached.get("cluster_similarity_matrix")
        if isinstance(orig_matrix, dict) and orig_matrix:
            kept_labels = set(scoped_speakers.keys())
            scoped_matrix = {
                la: {lb: score for lb, score in row.items() if lb in kept_labels}
                for la, row in orig_matrix.items()
                if la in kept_labels and isinstance(row, dict)
            }
            scoped["cluster_similarity_matrix"] = scoped_matrix
    elif not scoped_utterances:
        scoped["speaker_count"] = 0
        scoped["diarized"] = False
        if isinstance(cached.get("cluster_similarity_matrix"), dict) and cached["cluster_similarity_matrix"]:
            scoped["cluster_similarity_matrix"] = {}
    else:
        # Non-diarized fallback (`speakers == {}`): retain `speaker_count` ONLY if at least one
        # retained utterance is actual acoustic ASR speech (not phone text or BGM/silence).
        has_retained_asr_speech = any(
            u.get("source") != "existing" and str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
            for u in scoped_utterances
        )
        if not has_retained_asr_speech:
            scoped["speaker_count"] = 0
            scoped["diarized"] = False


def _effective_segment_duration(
    seg: SegmentRecord,
    tl_entry: dict[str, Any] | None,
) -> float:
    """Use verified finite decoded/cached timeline duration when available (handles manifests missing `endedAt`)."""
    if isinstance(tl_entry, dict):
        d = _finite_timestamp(tl_entry.get("duration_seconds"))
        if d is not None and d > 0.0:
            return d
        o_start = _finite_timestamp(tl_entry.get("offset_start"))
        o_end = _finite_timestamp(tl_entry.get("offset_end"))
        if o_start is not None and o_end is not None and o_end > o_start:
            diff = o_end - o_start
            if math.isfinite(diff) and diff > 0.0:
                return diff
    return seg.duration_seconds


def _index_signatures_by_id(
    stored_sig: set[tuple[str, str, int]],
) -> dict[str, list[tuple[str, str, int]]]:
    by_id: dict[str, list[tuple[str, str, int]]] = {}
    for sig in stored_sig:
        by_id.setdefault(sig[0], []).append(sig)
    return by_id


def _resolve_cached_segment_sig_for_recovery(
    cached: dict[str, Any],
    seg: SegmentRecord,
    stored_sig: set[tuple[str, str, int]],
    ambiguous_dup_sigs: set[tuple[str, str, int]],
    current_visible_sigs: set[tuple[str, str, int]],
    timeline_by_sig: dict[tuple[str, str, int], dict[str, Any]],
    timeline_by_id: dict[str, dict[str, Any]],
    multi_sig_ids: set[str],
    group_id_counts: dict[str, int],
    group_id_sha_counts: dict[tuple[str, str], int],
    *,
    stored_by_id: dict[str, list[tuple[str, str, int]]] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
    src_csha_by_sig: dict[tuple[str, str, int], str] | None = None,
    src_paths_by_sig: dict[tuple[str, str, int], list[str]] | None = None,
) -> tuple[str, str, int] | None:
    """Resolve the cached signature corresponding to `seg`, supporting unambiguous sequence-only edits
    and hashless-to-SHA upgrades while refusing ambiguous duplicate signatures."""
    cur_sig = (seg.segment_id, seg.sha256, seg.sequence)
    if cur_sig in ambiguous_dup_sigs:
        return None
    if cur_sig in stored_sig:
        return cur_sig

    # Rule out segments with no eligible cached candidate for this segment ID BEFORE hashing
    # any local audio (so newly appended hashless recordings never trigger redundant SHA-256 I/O).
    if stored_by_id is not None:
        raw_cands = stored_by_id.get(seg.segment_id, ())
    else:
        raw_cands = [cand_sig for cand_sig in stored_sig if cand_sig[0] == seg.segment_id]
    id_cands = [
        cand_sig
        for cand_sig in raw_cands
        if cand_sig not in ambiguous_dup_sigs and cand_sig not in current_visible_sigs
    ]
    if not id_cands:
        return None

    def _tl_for(cand_sig: tuple[str, str, int]) -> dict[str, Any] | None:
        tl = timeline_by_sig.get(cand_sig)
        if tl is None and cand_sig[0] not in multi_sig_ids:
            tl = timeline_by_id.get(cand_sig[0])
        return tl

    if seg.sha256:
        if group_id_sha_counts.get((seg.segment_id, seg.sha256), 0) != 1:
            return None
        matches: list[tuple[str, str, int]] = []
        for cand_sig in id_cands:
            _c_sid, c_sha, _c_seq = cand_sig
            if c_sha == seg.sha256:
                matches.append(cand_sig)
            elif not c_sha:
                c_csha = _expected_audio_content_sha_for_sig(
                    cached, _tl_for(cand_sig), cand_sig, src_csha_by_sig=src_csha_by_sig
                )
                if c_csha == seg.sha256:
                    matches.append(cand_sig)
        return matches[0] if len(matches) == 1 else None

    if group_id_counts.get(seg.segment_id, 0) != 1:
        return None
    sole_csha, has_conflict = _single_verified_audio_content_sha256(seg, fingerprint_cache=fingerprint_cache)
    if has_conflict:
        return None
    matches = []
    for cand_sig in id_cands:
        _c_sid, c_sha, _c_seq = cand_sig
        if c_sha:
            if sole_csha is not None and sole_csha == c_sha:
                matches.append(cand_sig)
        else:
            if _hashless_segment_identity_verified(
                cached,
                _tl_for(cand_sig),
                seg,
                cached_sig=cand_sig,
                fingerprint_cache=fingerprint_cache,
                src_csha_by_sig=src_csha_by_sig,
                src_paths_by_sig=src_paths_by_sig,
            ):
                matches.append(cand_sig)
    return matches[0] if len(matches) == 1 else None


def _extract_verified_cached_existing_texts(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    scanned_dirs: Iterable[str] | _NormalizedPathSet | None = None,
    incomplete_paths: Iterable[str] | _NormalizedPathSet | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> dict[tuple[str, str, int], str]:
    """Recover verified cached phone text for segments whose local sidecar is evicted, unreadable, or in an unselected sync root.

    Validates text identity by `(segment_id, sha256, sequence)` (and unambiguously by segment ID +
    audio identity across sequence-only edits) and reused-existing provenance independently of
    timeline metadata so a timing- or sequence-only refresh rebuilds offsets without overwriting
    the user's phone text with ASR.
    """
    if not isinstance(cached, dict) or bool(cached.get("incomplete")) or "source_segments" not in cached:
        return {}
    stored_sig = _signature_tuples(cached.get("source_segments"))
    if stored_sig is None:
        return {}
    stored_by_id = _index_signatures_by_id(stored_sig)
    src_csha_by_sig, src_paths_by_sig = _source_segment_index(cached)
    ambiguous_dup_sigs = (
        _duplicate_signatures_in_entries(cached.get("source_segments"))
        | _duplicate_signatures_in_entries(cached.get("timeline_segments"))
        | _duplicate_signatures_in_group(group)
    )
    timeline_by_sig, timeline_by_id, multi_sig_ids = _timeline_index(cached, stored_sig)
    reused_sigs, reused_ids, _ = _reused_signatures_index(
        cached, timeline_by_sig, timeline_by_id, multi_sig_ids
    )
    current_visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    group_id_counts: dict[str, int] = {}
    group_id_sha_counts: dict[tuple[str, str], int] = {}
    for s in group.segments:
        group_id_counts[s.segment_id] = group_id_counts.get(s.segment_id, 0) + 1
        group_id_sha_counts[(s.segment_id, s.sha256)] = group_id_sha_counts.get((s.segment_id, s.sha256), 0) + 1
    # Pre-index existing-source turns once per recovery call (O(U + N) instead of O(N * U)),
    # preserving original utterance order and ambiguity checks for legacy ID-only turns.
    ex_by_sig: dict[tuple[str, str, int], list[tuple[int, str]]] = {}
    ex_by_id_sha: dict[tuple[str, str], list[tuple[int, str]]] = {}
    ex_by_id_seq: dict[tuple[str, int], list[tuple[int, str]]] = {}
    ex_by_id_only: dict[str, list[tuple[int, str]]] = {}
    for u_idx, utt in enumerate(cached.get("utterances") or []):
        if not isinstance(utt, dict) or utt.get("source") != "existing":
            continue
        u_sid = str(utt.get("segment_id") or "").strip().lower()
        if not u_sid:
            continue
        t = str(utt.get("text") or "").strip()
        if not t:
            continue
        utt_sha = utt.get("segment_sha256")
        utt_seq = utt.get("segment_sequence")
        has_sha = isinstance(utt_sha, str)
        if utt_sha is None and u_sid in multi_sig_ids:
            continue
        has_seq = isinstance(utt_seq, int) and not isinstance(utt_seq, bool)
        if has_sha and has_seq:
            ex_by_sig.setdefault((u_sid, utt_sha.strip().lower(), utt_seq), []).append((u_idx, t))
        elif has_sha:
            ex_by_id_sha.setdefault((u_sid, utt_sha.strip().lower()), []).append((u_idx, t))
        elif has_seq:
            ex_by_id_seq.setdefault((u_sid, utt_seq), []).append((u_idx, t))
        else:
            ex_by_id_only.setdefault(u_sid, []).append((u_idx, t))
    out: dict[tuple[str, str, int], str] = {}
    for seg in group.segments:
        if (seg.existing_transcript or "").strip():
            continue
        cur_sig = (seg.segment_id, seg.sha256, seg.sequence)
        matched_sig = _resolve_cached_segment_sig_for_recovery(
            cached,
            seg,
            stored_sig,
            ambiguous_dup_sigs,
            current_visible_sigs,
            timeline_by_sig,
            timeline_by_id,
            multi_sig_ids,
            group_id_counts,
            group_id_sha_counts,
            stored_by_id=stored_by_id,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=src_csha_by_sig,
            src_paths_by_sig=src_paths_by_sig,
        )
        if matched_sig is None:
            continue
        tl_entry = timeline_by_sig.get(matched_sig)
        if tl_entry is None and seg.segment_id not in multi_sig_ids:
            tl_entry = timeline_by_id.get(seg.segment_id)
        if matched_sig in reused_sigs:
            was_reused = True
        elif isinstance(tl_entry, dict) and isinstance(tl_entry.get("source"), str):
            was_reused = tl_entry.get("source") == "existing"
        elif seg.segment_id not in multi_sig_ids:
            was_reused = seg.segment_id in reused_ids
        else:
            was_reused = False
        if not was_reused:
            continue
        if not seg.sha256 and not matched_sig[1] and not _hashless_segment_identity_verified(
            cached,
            tl_entry,
            seg,
            cached_sig=matched_sig,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=src_csha_by_sig,
            src_paths_by_sig=src_paths_by_sig,
        ):
            continue
        if _is_cached_existing_text_confirmed_removed(
            cached, tl_entry, seg, scanned_dirs, incomplete_paths=incomplete_paths
        ):
            continue
        m_sid, m_sha, m_seq = matched_sig
        matched_buckets = [
            bucket
            for bucket in (
                ex_by_sig.get((m_sid, m_sha, m_seq)),
                ex_by_id_sha.get((m_sid, m_sha)),
                ex_by_id_seq.get((m_sid, m_seq)),
                ex_by_id_only.get(m_sid),
            )
            if bucket
        ]
        if not matched_buckets:
            continue
        if len(matched_buckets) == 1:
            texts = [t for _, t in matched_buckets[0]]
        else:
            merged_pairs = [pair for bucket in matched_buckets for pair in bucket]
            merged_pairs.sort(key=lambda pair: pair[0])
            texts = [t for _, t in merged_pairs]
        if texts:
            out[cur_sig] = "\n".join(texts)
    return out


def _extract_cached_existing_source_paths(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> dict[tuple[str, str, int], str]:
    """Extract recorded `existing_text_source_path` provenance per segment signature from a cache."""
    if not isinstance(cached, dict) or "source_segments" not in cached:
        return {}
    stored_sig = _signature_tuples(cached.get("source_segments"))
    if stored_sig is None:
        return {}
    stored_by_id = _index_signatures_by_id(stored_sig)
    src_csha_by_sig, src_paths_by_sig = _source_segment_index(cached)
    ambiguous_dup_sigs = (
        _duplicate_signatures_in_entries(cached.get("source_segments"))
        | _duplicate_signatures_in_entries(cached.get("timeline_segments"))
        | _duplicate_signatures_in_group(group)
    )
    timeline_by_sig, timeline_by_id, multi_sig_ids = _timeline_index(cached, stored_sig)
    current_visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    group_id_counts: dict[str, int] = {}
    group_id_sha_counts: dict[tuple[str, str], int] = {}
    for s in group.segments:
        group_id_counts[s.segment_id] = group_id_counts.get(s.segment_id, 0) + 1
        group_id_sha_counts[(s.segment_id, s.sha256)] = group_id_sha_counts.get((s.segment_id, s.sha256), 0) + 1
    out: dict[tuple[str, str, int], str] = {}
    for seg in group.segments:
        cur_sig = (seg.segment_id, seg.sha256, seg.sequence)
        matched_sig = _resolve_cached_segment_sig_for_recovery(
            cached,
            seg,
            stored_sig,
            ambiguous_dup_sigs,
            current_visible_sigs,
            timeline_by_sig,
            timeline_by_id,
            multi_sig_ids,
            group_id_counts,
            group_id_sha_counts,
            stored_by_id=stored_by_id,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=src_csha_by_sig,
            src_paths_by_sig=src_paths_by_sig,
        )
        if matched_sig is None:
            continue
        tl_entry = timeline_by_sig.get(matched_sig)
        if tl_entry is None and seg.segment_id not in multi_sig_ids:
            tl_entry = timeline_by_id.get(seg.segment_id)
        if isinstance(tl_entry, dict):
            src = tl_entry.get("existing_text_source_path")
            if isinstance(src, str) and src.strip():
                out[cur_sig] = src
    return out


def _can_reuse_evicted_hashless_phone_text_duration(
    cached: dict[str, Any],
    seg: SegmentRecord,
    matched_sig: tuple[str, str, int],
    tl_entry: dict[str, Any],
    multi_sig_ids: set[str],
    src_paths_by_sig: dict[tuple[str, str, int], list[str]],
) -> bool:
    """Return True when a hashless phone-text segment whose audio is currently evicted/absent
    matches its previously cached manifest path and text hash, allowing its verified decoded
    audio duration to be carried forward identically across refresh and scoped export."""
    if tl_entry.get("source") != "existing":
        return False
    cur_txt = (seg.existing_transcript or "").strip()
    if not cur_txt:
        return False
    reused_hashes_by_sig = cached.get("reused_existing_hashes_by_sig")
    reused_hashes = cached.get("reused_existing_hashes")
    expected_tx_hash: str | None = None
    if isinstance(tl_entry.get("existing_text_sha256"), str) and tl_entry["existing_text_sha256"]:
        expected_tx_hash = tl_entry["existing_text_sha256"]
    elif isinstance(reused_hashes_by_sig, dict) and isinstance(
        reused_hashes_by_sig.get(_sig_key(*matched_sig)), str
    ):
        expected_tx_hash = reused_hashes_by_sig[_sig_key(*matched_sig)]
    elif (
        seg.segment_id not in multi_sig_ids
        and isinstance(reused_hashes, dict)
        and isinstance(reused_hashes.get(seg.segment_id), str)
    ):
        expected_tx_hash = reused_hashes[seg.segment_id]
    if not (isinstance(expected_tx_hash, str) and expected_tx_hash):
        return False
    if _text_sha256_short(cur_txt) != expected_tx_hash:
        return False
    orig_paths = src_paths_by_sig.get(matched_sig, [])
    if not orig_paths:
        return False
    seg_paths = {
        norm_mp
        for mp in ([seg.manifest_path] + list(seg.alternate_manifest_paths))
        if mp is not None and (norm_mp := _normalize_entry_path(mp))
    }
    return bool(seg_paths) and _same_directory_entry_paths(orig_paths, seg_paths)


def _extract_verified_cached_audio_durations(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> dict[tuple[str, str, int], tuple[float, str | None]]:
    """Extract verified decoded audio durations `(duration_seconds, audio_content_sha256)` per segment signature.

    Used during phone-text cache refreshes so a segment lacking `endedAt` retains its previously
    verified decoded audio duration even if the local audio file has since been evicted to iCloud.
    """
    if not isinstance(cached, dict) or bool(cached.get("incomplete")) or "source_segments" not in cached:
        return {}
    stored_sig = _signature_tuples(cached.get("source_segments"))
    if not stored_sig:
        return {}
    stored_by_id = _index_signatures_by_id(stored_sig)
    src_csha_by_sig, src_paths_by_sig = _source_segment_index(cached)
    ambiguous_dup_sigs = (
        _duplicate_signatures_in_entries(cached.get("source_segments"))
        | _duplicate_signatures_in_entries(cached.get("timeline_segments"))
        | _duplicate_signatures_in_group(group)
    )
    timeline_by_sig, timeline_by_id, multi_sig_ids = _timeline_index(cached, stored_sig)
    current_visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    group_id_counts: dict[str, int] = {}
    group_id_sha_counts: dict[tuple[str, str], int] = {}
    for s in group.segments:
        group_id_counts[s.segment_id] = group_id_counts.get(s.segment_id, 0) + 1
        group_id_sha_counts[(s.segment_id, s.sha256)] = group_id_sha_counts.get((s.segment_id, s.sha256), 0) + 1
    out: dict[tuple[str, str, int], tuple[float, str | None]] = {}
    for seg in group.segments:
        if seg.duration_seconds > 0:
            continue
        cur_sig = (seg.segment_id, seg.sha256, seg.sequence)
        matched_sig = _resolve_cached_segment_sig_for_recovery(
            cached,
            seg,
            stored_sig,
            ambiguous_dup_sigs,
            current_visible_sigs,
            timeline_by_sig,
            timeline_by_id,
            multi_sig_ids,
            group_id_counts,
            group_id_sha_counts,
            stored_by_id=stored_by_id,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=src_csha_by_sig,
            src_paths_by_sig=src_paths_by_sig,
        )
        if matched_sig is None:
            continue
        tl_entry = timeline_by_sig.get(matched_sig)
        if tl_entry is None and seg.segment_id not in multi_sig_ids:
            tl_entry = timeline_by_id.get(seg.segment_id)
        if not isinstance(tl_entry, dict) or bool(tl_entry.get("duration_unknown")):
            continue
        dur_val = _finite_timestamp(tl_entry.get("duration_seconds"))
        if dur_val is None or dur_val <= 0.0:
            continue
        if not (tl_entry.get("source") == "asr" or tl_entry.get("duration_source") == "audio"):
            continue
        expected_csha: str | None = None
        if not seg.sha256:
            expected_csha = matched_sig[1] or _expected_audio_content_sha_for_sig(
                cached, tl_entry, matched_sig, src_csha_by_sig=src_csha_by_sig
            )
            sole_csha, has_conflict = _single_verified_audio_content_sha256(
                seg, fingerprint_cache=fingerprint_cache
            )
            if has_conflict:
                continue
            if sole_csha is not None:
                if not expected_csha or sole_csha != expected_csha:
                    continue
            elif not _can_reuse_evicted_hashless_phone_text_duration(
                cached,
                seg,
                matched_sig,
                tl_entry,
                multi_sig_ids,
                src_paths_by_sig,
            ):
                continue
        out[cur_sig] = (float(dur_val), expected_csha)
    return out


def _segments_losing_cached_audio_duration(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    recovered_durations: dict[tuple[str, str, int], tuple[float, str | None]],
    asr_target_sigs: set[tuple[str, str, int]],
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> list[str]:
    """Return segment IDs lacking `endedAt` and local audio that previously had a verified positive
    decoded audio duration in `cached` which could not be safely carried forward into a refresh."""
    if not isinstance(cached, dict) or bool(cached.get("incomplete")) or "source_segments" not in cached:
        return []
    stored_sig = _signature_tuples(cached.get("source_segments"))
    if not stored_sig:
        return []
    stored_by_id = _index_signatures_by_id(stored_sig)
    src_csha_by_sig, src_paths_by_sig = _source_segment_index(cached)
    ambiguous_dup_sigs = (
        _duplicate_signatures_in_entries(cached.get("source_segments"))
        | _duplicate_signatures_in_entries(cached.get("timeline_segments"))
        | _duplicate_signatures_in_group(group)
    )
    timeline_by_sig, timeline_by_id, multi_sig_ids = _timeline_index(cached, stored_sig)
    current_visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    group_id_counts: dict[str, int] = {}
    group_id_sha_counts: dict[tuple[str, str], int] = {}
    for s in group.segments:
        group_id_counts[s.segment_id] = group_id_counts.get(s.segment_id, 0) + 1
        group_id_sha_counts[(s.segment_id, s.sha256)] = group_id_sha_counts.get((s.segment_id, s.sha256), 0) + 1
    losing: list[str] = []
    for seg in group.segments:
        if seg.duration_seconds > 0 or _local_audio_candidate_count(seg) > 0:
            continue
        cur_sig = (seg.segment_id, seg.sha256, seg.sequence)
        if cur_sig in asr_target_sigs or cur_sig in recovered_durations:
            continue
        matched_sig = _resolve_cached_segment_sig_for_recovery(
            cached,
            seg,
            stored_sig,
            ambiguous_dup_sigs,
            current_visible_sigs,
            timeline_by_sig,
            timeline_by_id,
            multi_sig_ids,
            group_id_counts,
            group_id_sha_counts,
            stored_by_id=stored_by_id,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=src_csha_by_sig,
            src_paths_by_sig=src_paths_by_sig,
        )
        tl_entry = timeline_by_sig.get(matched_sig) if matched_sig is not None else None
        if tl_entry is None and seg.segment_id not in multi_sig_ids:
            tl_entry = timeline_by_id.get(seg.segment_id)
        if not isinstance(tl_entry, dict) or bool(tl_entry.get("duration_unknown")):
            continue
        dur_val = _finite_timestamp(tl_entry.get("duration_seconds"))
        if (
            dur_val is not None
            and dur_val > 0.0
            and (tl_entry.get("source") == "asr" or tl_entry.get("duration_source") == "audio")
        ):
            losing.append(seg.segment_id)
    return sorted(set(losing))


def _group_conflicting_segment_issues(
    group: RecordingGroup,
    discovery_conflicts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return conflicting/duplicate segment entries for `group` (duplicate `(id, sha256, seq)`,
    duplicate hashless `segment_id`, or conflicts recorded during multi-root discovery)."""
    issues: list[dict[str, Any]] = [dict(c) for c in (discovery_conflicts or ()) if isinstance(c, dict)]
    seen_keys: set[tuple[str, str, int | None, str, str]] = {
        (
            str(c.get("segment_id") or "").strip().lower(),
            str(c.get("sha256") or "").strip().lower(),
            c.get("sequence") if isinstance(c.get("sequence"), int) and not isinstance(c.get("sequence"), bool) else None,
            str(c.get("path") or ""),
            str(c.get("reason") or ""),
        )
        for c in issues
    }
    dup_sigs = _duplicate_signatures_in_group(group)
    hashless_id_counts: dict[str, int] = {}
    for seg in group.segments:
        if not seg.sha256:
            hashless_id_counts[seg.segment_id] = hashless_id_counts.get(seg.segment_id, 0) + 1
    dup_hashless_ids = {sid for sid, cnt in hashless_id_counts.items() if cnt > 1}
    for seg in group.segments:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in dup_sigs or (not seg.sha256 and seg.segment_id in dup_hashless_ids):
            path_str = str(seg.manifest_path or seg.audio_path or seg.segment_id)
            reason = "conflicting_duplicate_segment_signature"
            key = (seg.segment_id, seg.sha256, seg.sequence, path_str, reason)
            if key not in seen_keys:
                seen_keys.add(key)
                issues.append(
                    {
                        "segment_id": seg.segment_id,
                        "sha256": seg.sha256,
                        "sequence": seg.sequence,
                        "path": path_str,
                        "reason": reason,
                    }
                )
    return issues


def _conflicting_segment_sigs_and_ids(
    group: RecordingGroup,
    issues: list[dict[str, Any]],
) -> tuple[set[tuple[str, str, int]], set[str]]:
    """Scope sync conflicts strictly to affected `(segment_id, sha256, sequence)` version(s)
    so an independently identifiable declared-SHA version sharing `segment_id` is not suppressed."""
    exact_sigs: set[tuple[str, str, int]] = set()
    id_sha_pairs: set[tuple[str, str]] = set()
    id_only: set[str] = set()
    all_ids: set[str] = set()
    for c in issues:
        if not isinstance(c, dict):
            continue
        sid = str(c.get("segment_id") or "").strip().lower()
        if not sid:
            continue
        all_ids.add(sid)
        raw_sha = c.get("sha256")
        raw_seq = c.get("sequence")
        if isinstance(raw_sha, str):
            norm_sha = raw_sha.strip().lower()
            if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
                exact_sigs.add((sid, norm_sha, raw_seq))
            else:
                id_sha_pairs.add((sid, norm_sha))
        else:
            id_only.add(sid)
    matched_sigs: set[tuple[str, str, int]] = set(exact_sigs)
    hashless_conflict_ids = {s for s, sh, _ in exact_sigs if not sh} | {s for s, sh in id_sha_pairs if not sh}
    for seg in group.segments:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if (
            sig in exact_sigs
            or (seg.segment_id, seg.sha256) in id_sha_pairs
            or seg.segment_id in id_only
            or (not seg.sha256 and seg.segment_id in hashless_conflict_ids)
        ):
            matched_sigs.add(sig)
    return matched_sigs, all_ids


def _conflict_cursor_slot_key(seg: SegmentRecord) -> tuple[str, str, int]:
    """Slot key collapsing duplicate copies of the same conflicting segment version."""
    return (seg.segment_id, seg.sha256, -1 if not seg.sha256 else seg.sequence)


def _is_utterance_conflicting(
    utt: dict[str, Any],
    conflict_seg_sigs: set[tuple[str, str, int]],
    conflict_seg_ids: set[str],
) -> bool:
    u_sid = str(utt.get("segment_id") or "").strip().lower()
    if not u_sid or u_sid not in conflict_seg_ids:
        return False
    raw_sha = utt.get("segment_sha256")
    raw_seq = utt.get("segment_sequence")
    if isinstance(raw_sha, str):
        norm_sha = raw_sha.strip().lower()
        if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
            return (u_sid, norm_sha, raw_seq) in conflict_seg_sigs
        return any(s == u_sid and sh == norm_sha for s, sh, _ in conflict_seg_sigs)
    return True


def _build_existing_transcript_payload(
    group: RecordingGroup,
    *,
    conflict_issues: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Build a structured JSON transcript payload from current on-device phone transcripts when no cache verifies.

    Conflicting duplicate copies (same hashless segment ID or duplicate `(id, sha256, sequence)`
    across sync roots) are excluded from the timeline and flagged as partial/conflicting rather than
    rendered as consecutive turns, while distinct declared-SHA versions sharing the same ID remain intact.
    """
    issues = _group_conflicting_segment_issues(group, conflict_issues)
    conflict_seg_sigs, conflict_seg_ids = _conflicting_segment_sigs_and_ids(group, issues)
    if not group.has_existing_transcript and not issues:
        return None
    utterances: list[dict[str, Any]] = []
    timeline_segments: list[dict[str, Any]] = []
    uncovered_ids: list[str] = []
    offsets_uncertain = bool(issues)
    cursor_s = 0.0
    seen_conflict_cursor_slots: set[tuple[str, str, int]] = set()
    covered_count = 0
    unique_segment_slots = 0
    for seg in group.segments:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in conflict_seg_sigs:
            slot_key = _conflict_cursor_slot_key(seg)
            if slot_key not in seen_conflict_cursor_slots:
                seen_conflict_cursor_slots.add(slot_key)
                unique_segment_slots += 1
                cursor_s += seg.duration_seconds
            if seg.segment_id not in uncovered_ids:
                uncovered_ids.append(seg.segment_id)
            continue
        unique_segment_slots += 1
        dur = seg.duration_seconds
        seg_start = cursor_s
        seg_end = seg_start + dur
        if dur <= 0:
            offsets_uncertain = True
        cursor_s = seg_end
        txt = (seg.existing_transcript or "").strip()
        if txt:
            covered_count += 1
            timeline_segments.append(
                {
                    "segment_id": seg.segment_id,
                    "sha256": seg.sha256,
                    "sequence": seg.sequence,
                    "started_at_ms": seg.started_at_ms,
                    "ended_at_ms": seg.ended_at_ms,
                    "offset_start": round(seg_start, 3),
                    "offset_end": round(seg_end, 3),
                    "duration_seconds": round(dur, 3),
                    "source": "existing",
                    **({"duration_unknown": True} if dur <= 0 else {}),
                }
            )
            utterances.append(
                {
                    "start": round(seg_start, 2),
                    "end": round(seg_end, 2),
                    "lang": None,
                    "event": "Speech",
                    "emotion": None,
                    "segment_id": seg.segment_id,
                    "segment_sha256": seg.sha256,
                    "segment_sequence": seg.sequence,
                    "source": "existing",
                    "speaker": None,
                    "text": txt,
                }
            )
        else:
            if seg.segment_id not in uncovered_ids:
                uncovered_ids.append(seg.segment_id)
    if not utterances and not issues:
        return None
    uncovered_count = max(0, unique_segment_slots - covered_count)
    seq_gaps = _detect_missing_sequence_gaps([group])
    payload: dict[str, Any] = {
        "schema_version": 2,
        "group_id": group.group_id,
        "engine": "on-device-existing",
        "diarized": False,
        "speaker_count": 0,
        "languages": [],
        "speakers": {},
        "cluster_similarity_matrix": {},
        "utterances": utterances,
        "timeline_segments": timeline_segments,
        "partial": bool(uncovered_ids or issues or seq_gaps),
        "covered_visible_segment_count": covered_count,
        "uncovered_visible_segment_count": uncovered_count,
        "timestamps_rebased": (not offsets_uncertain) and (not issues),
    }
    if seq_gaps:
        payload["missing_sequence_gaps"] = seq_gaps
    if uncovered_ids:
        payload["uncached_visible_segments"] = sorted(uncovered_ids)
    if issues:
        payload["conflicting_segments"] = sorted(conflict_seg_ids)
        payload["conflict_details"] = issues
    if offsets_uncertain:
        payload["timeline_offsets_uncertain"] = True
    return payload


def _ordered_signature_list(raw: Any) -> list[tuple[str, str, int]] | None:
    if not isinstance(raw, list):
        return None
    out: list[tuple[str, str, int]] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        sid = item.get("segment_id")
        sha = item.get("sha256")
        seq = item.get("sequence")
        if not isinstance(sid, str) or not isinstance(sha, str) or not isinstance(seq, int):
            return None
        out.append((sid.strip().lower(), sha.strip().lower(), seq))
    return out


def _effective_group_duration_seconds(
    group: RecordingGroup,
    timeline_source: dict[str, Any] | None,
) -> float:
    """Compute total session duration using the same verified effective per-segment durations used
    for transcript timestamps and highlight markers (handling manifests missing `endedAt`)."""
    visible_id_counts: dict[str, int] = {}
    visible_sig_counts: dict[tuple[str, str, int], int] = {}
    for seg in group.segments:
        visible_id_counts[seg.segment_id] = visible_id_counts.get(seg.segment_id, 0) + 1
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        visible_sig_counts[sig] = visible_sig_counts.get(sig, 0) + 1
    tl_by_sig: dict[tuple[str, str, int], dict[str, Any]] = {}
    tl_by_id: dict[str, dict[str, Any]] = {}
    tl_list = (
        timeline_source.get("timeline_segments")
        if isinstance(timeline_source, dict) and isinstance(timeline_source.get("timeline_segments"), list)
        else (
            timeline_source.get("legacy_verified_timeline_segments")
            if isinstance(timeline_source, dict)
            and isinstance(timeline_source.get("legacy_verified_timeline_segments"), list)
            else None
        )
    )
    if tl_list is not None:
        tl_id_counts: dict[str, int] = {}
        tl_sig_counts: dict[tuple[str, str, int], int] = {}
        for item in tl_list:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                sid = item["segment_id"].strip().lower()
                tl_id_counts[sid] = tl_id_counts.get(sid, 0) + 1
                tl_sha = item.get("sha256")
                tl_seq = item.get("sequence")
                if isinstance(tl_sha, str) and isinstance(tl_seq, int):
                    sig_k = (sid, tl_sha.strip().lower(), tl_seq)
                    tl_sig_counts[sig_k] = tl_sig_counts.get(sig_k, 0) + 1
        for item in tl_list:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                sid = item["segment_id"].strip().lower()
                tl_sha = item.get("sha256")
                tl_seq = item.get("sequence")
                if isinstance(tl_sha, str) and isinstance(tl_seq, int):
                    sig_k = (sid, tl_sha.strip().lower(), tl_seq)
                    if tl_sig_counts.get(sig_k, 0) == 1 and visible_sig_counts.get(sig_k, 0) == 1:
                        tl_by_sig[sig_k] = item
                if tl_id_counts.get(sid, 0) == 1 and visible_id_counts.get(sid, 0) == 1:
                    tl_by_id[sid] = item
    dup_sigs_dur = _duplicate_signatures_in_group(group)
    hashless_id_counts_dur: dict[str, int] = {}
    for seg in group.segments:
        if not seg.sha256:
            hashless_id_counts_dur[seg.segment_id] = hashless_id_counts_dur.get(seg.segment_id, 0) + 1
    dup_hashless_ids_dur = {sid for sid, cnt in hashless_id_counts_dur.items() if cnt > 1}
    seen_dup_sigs_dur: set[tuple[str, str, int]] = set()
    seen_dup_hashless_dur: set[str] = set()
    total = 0.0
    for seg in group.segments:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if not seg.sha256 and seg.segment_id in dup_hashless_ids_dur:
            if seg.segment_id in seen_dup_hashless_dur:
                continue
            seen_dup_hashless_dur.add(seg.segment_id)
        elif sig in dup_sigs_dur:
            if sig in seen_dup_sigs_dur:
                continue
            seen_dup_sigs_dur.add(sig)
        tl_entry = tl_by_sig.get(sig)
        if tl_entry is None and visible_id_counts.get(seg.segment_id, 0) == 1:
            tl_entry = tl_by_id.get(seg.segment_id)
        total += _effective_segment_duration(seg, tl_entry)
    return total if math.isfinite(total) else group.duration_seconds


def _has_verified_audio_duration_for_export(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> bool:
    """Return True if `cached` supplies at least one verified decoded audio duration for a visible
    segment (e.g. a segment lacking `endedAt` whose ASR text was superseded by phone text)."""
    return bool(
        _extract_verified_cached_audio_durations(
            cached,
            group,
            fingerprint_cache=fingerprint_cache,
        )
    )


def _build_verified_duration_timeline(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> dict[str, Any] | None:
    """Build a duration-only timeline from verified cached decoded audio durations without restoring
    any deleted or unreadable transcript turns."""
    verified_durs = _extract_verified_cached_audio_durations(
        cached,
        group,
        fingerprint_cache=fingerprint_cache,
    )
    if not verified_durs:
        return None
    tl: list[dict[str, Any]] = []
    offset_cursor = 0.0
    for seg in group.segments:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        fb = verified_durs.get(sig)
        if fb is not None and fb[0] > 0:
            dur = float(fb[0])
            tl.append(
                {
                    "segment_id": seg.segment_id,
                    "sha256": seg.sha256,
                    "sequence": seg.sequence,
                    "offset_start": round(offset_cursor, 3),
                    "offset_end": round(offset_cursor + dur, 3),
                    "duration_seconds": round(dur, 3),
                    "duration_source": "audio",
                    "source": "duration_only",
                }
            )
            offset_cursor += dur
        else:
            offset_cursor += seg.duration_seconds
    return {"timeline_segments": tl} if tl else None


def _asr_run_boundaries_match_cache(
    cached: dict[str, Any],
    group: RecordingGroup,
    stored_sig: set[tuple[str, str, int]],
    timeline_by_sig: dict[tuple[str, str, int], dict[str, Any]],
    timeline_by_id: dict[str, dict[str, Any]],
    multi_sig_ids: set[str],
    *,
    active_asr_sigs: set[tuple[str, str, int]] | None = None,
) -> bool:
    """Return False when a metadata/timestamp edit changed whether two cached-adjacent ASR clips
    join into the same continuous VAD/ASR run."""
    cached_sig_order = _ordered_signature_list(cached.get("source_segments"))
    if not cached_sig_order or len(group.segments) < 2:
        return True
    cached_pos: dict[tuple[str, str, int], int] = {}
    for idx, sig in enumerate(cached_sig_order):
        if sig not in cached_pos:
            cached_pos[sig] = idx

    def _tl_for(seg: SegmentRecord) -> dict[str, Any] | None:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        tl = timeline_by_sig.get(sig)
        if tl is None and seg.segment_id not in multi_sig_ids:
            tl = timeline_by_id.get(seg.segment_id)
        return tl

    _, _, _, _, _, _, exact_slots_for_asr, unresolved_gap_ids_for_asr = _match_unnumbered_segments_to_gaps(
        group.segments
    )
    for idx in range(len(group.segments) - 1):
        prev_seg = group.segments[idx]
        cur_seg = group.segments[idx + 1]
        prev_sig = (prev_seg.segment_id, prev_seg.sha256, prev_seg.sequence)
        cur_sig = (cur_seg.segment_id, cur_seg.sha256, cur_seg.sequence)
        if active_asr_sigs is not None and (prev_sig not in active_asr_sigs or cur_sig not in active_asr_sigs):
            continue
        if prev_sig not in stored_sig or cur_sig not in stored_sig:
            continue
        p_pos = cached_pos.get(prev_sig)
        c_pos = cached_pos.get(cur_sig)
        if p_pos is None or c_pos is None or c_pos != p_pos + 1:
            continue
        prev_tl = _tl_for(prev_seg)
        cur_tl = _tl_for(cur_seg)
        if not isinstance(prev_tl, dict) or not isinstance(cur_tl, dict):
            continue
        if prev_tl.get("source") == "existing" or cur_tl.get("source") == "existing":
            continue
        cur_joined = _can_join_asr_clips(
            prev_seg,
            cur_seg,
            exact_slots=exact_slots_for_asr,
            unresolved_gap_seg_ids=unresolved_gap_ids_for_asr,
        )
        prev_run = prev_tl.get("asr_run_id")
        cur_run = cur_tl.get("asr_run_id")
        if (
            isinstance(prev_run, int)
            and not isinstance(prev_run, bool)
            and isinstance(cur_run, int)
            and not isinstance(cur_run, bool)
        ):
            cached_joined = prev_run == cur_run
        elif prev_seg.has_explicit_sequence and cur_seg.has_explicit_sequence:
            cached_joined = cur_seg.sequence == prev_seg.sequence + 1
        else:
            p_start = prev_tl.get("started_at_ms")
            p_end = prev_tl.get("ended_at_ms")
            c_start = cur_tl.get("started_at_ms")
            if isinstance(p_start, int) and isinstance(p_end, int) and isinstance(c_start, int):
                cached_joined = p_end > p_start and abs(c_start - p_end) <= 1500
            else:
                cached_joined = True
        if cur_joined != cached_joined:
            return False
    return True


def _sync_scoped_aggregate_text(
    scoped: dict[str, Any],
    scoped_utts: list[dict[str, Any]],
) -> None:
    """Ensure aggregate full-session text fields (`full_text`, `text`) on a scoped export payload
    never retain speech from omitted, stale, or conflicting segments."""
    retained_texts = [
        str(u.get("text") or "").strip()
        for u in scoped_utts
        if isinstance(u, dict) and str(u.get("text") or "").strip()
    ]
    rebuilt = "\n".join(retained_texts)
    for key in ("full_text", "text"):
        if key in scoped:
            if rebuilt:
                scoped[key] = rebuilt
            else:
                scoped.pop(key, None)


def _all_hashless_copies_unanimously_verified(
    seg: SegmentRecord,
    *,
    fingerprint_cache: dict[tuple[str, str], Any] | None = None,
) -> bool:
    """Return True iff EVERY audio copy attached to a hashless `seg` (loose + alternates + ZIPs)
    is currently materialized, passes positive `byteCount` validation, and hashes to the exact
    same SHA-256 content digest."""
    if seg.audio_pending_download or seg.has_unavailable_audio_alternative:
        return False
    loose_cands: list[Path] = []
    if seg.audio_path is not None:
        loose_cands.append(seg.audio_path)
    loose_cands.extend(seg.alternate_audio_paths)
    zip_cands: list[tuple[Path, str]] = []
    if seg.zip_packet_path is not None and seg.zip_audio_member:
        zip_cands.append((seg.zip_packet_path, seg.zip_audio_member))
    zip_cands.extend(seg.alternate_zip_sources)
    if not loose_cands and not zip_cands:
        return False
    expected_digest: str | None = None
    for cand in loose_cands:
        digest = _fingerprint_verified_loose_audio(seg, cand, fingerprint_cache=fingerprint_cache)
        if digest is None:
            return False
        if expected_digest is None:
            expected_digest = digest
        elif digest != expected_digest:
            return False
    for zp, member in zip_cands:
        digest = _fingerprint_verified_zip_member(seg, zp, member, fingerprint_cache=fingerprint_cache)
        if digest is None:
            return False
        if expected_digest is None:
            expected_digest = digest
        elif digest != expected_digest:
            return False
    return expected_digest is not None


def _verified_segment_playback_duration_seconds(
    seg: SegmentRecord,
    *,
    fingerprint_cache: dict[tuple[str, str], Any] | None = None,
) -> float | None:
    """Return a segment's verified decoded playback duration (seconds) from local non-dataless audio.

    Legacy ASR timestamps were derived from decoded sample counts rather than manifest wall-clock
    `endedAt - startedAt`. Returns `None` whenever local audio is missing, cloud-only, ambiguous
    across conflicting/unverifiable unhashed copies, fails integrity checks (`sha256`/`byteCount`),
    or fails to decode so legacy export scoping never trusts unverified manifest wall-clock
    durations as playback bounds.
    """
    has_loose = seg.audio_path is not None
    has_zip = seg.zip_packet_path is not None and bool(seg.zip_audio_member)
    if not has_loose and not has_zip:
        return None
    # Without a declared `sha256`, multiple unhashed copies are accepted ONLY when every copy
    # is materialized and verified byte-identical via SHA-256 (matching `discover_groups` dedup).
    if not (seg.sha256 or "").strip():
        if (
            seg.alternate_audio_paths
            or seg.alternate_zip_sources
            or (has_loose and has_zip)
            or seg.audio_pending_download
            or seg.has_unavailable_audio_alternative
        ):
            if not _all_hashless_copies_unanimously_verified(seg, fingerprint_cache=fingerprint_cache):
                return None

    primary_path = seg.audio_path if has_loose else seg.zip_packet_path
    cache_key: tuple[str, str] | None = None
    if fingerprint_cache is not None and primary_path is not None:
        try:
            st = os.stat(primary_path)
            stamp = f"{st.st_dev}:{st.st_ino}:{st.st_mtime_ns}:{st.st_size}"
            cache_key = (
                "legacy_playback_dur",
                f"{seg.segment_id}|{seg.sha256}|{seg.sequence}|{primary_path}|{seg.zip_audio_member or ''}|{stamp}",
            )
            if cache_key in fingerprint_cache:
                cached_val = fingerprint_cache[cache_key]
                return float(cached_val) if isinstance(cached_val, (int, float)) and cached_val > 0 else None
        except OSError:
            cache_key = None

    try:
        decoded = decode_segment_audio(seg)
    except Exception:
        decoded = None
    playback_dur: float | None = None
    if decoded is not None:
        samples, sr = decoded
        if isinstance(sr, (int, float)) and sr > 0 and len(samples) > 0:
            cand = len(samples) / float(sr)
            if math.isfinite(cand) and cand > 0:
                playback_dur = cand
    if fingerprint_cache is not None and cache_key is not None:
        fingerprint_cache[cache_key] = playback_dur
    return playback_dur


def _redact_scoped_export_provenance(
    scoped: dict[str, Any],
    group: RecordingGroup,
    *,
    scanned_dirs: list[str] | set[str] | frozenset[str] | _NormalizedPathSet | None = None,
) -> None:
    """Remove unselected file paths, unselected sync-root directories, and omitted clip
    provenance from an exported scoped transcript while keeping the on-disk cache intact."""
    visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    visible_sig_keys = {_sig_key(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    visible_ids = {s.segment_id for s in group.segments}
    scanned_set = _as_normalized_path_set(scanned_dirs) if scanned_dirs is not None else None
    parent_resolve_cache: dict[str, str | None] = {}

    def _fast_normalize_entry_path(path: Path | str | None) -> str | None:
        if path is None:
            return None
        p = Path(path).expanduser()
        name = p.name
        if not name or name in (".", ".."):
            return _normalize_resolved_path(p)
        parent_str = str(p.parent)
        if scanned_set is not None and frozenset.__contains__(scanned_set, parent_str):
            return os.path.join(parent_str, name)
        if parent_str in parent_resolve_cache:
            parent_norm = parent_resolve_cache[parent_str]
        else:
            parent_norm = _normalize_resolved_path(p.parent)
            parent_resolve_cache[parent_str] = parent_norm
        if parent_norm:
            return os.path.join(parent_norm, name)
        return os.path.normpath(str(p))

    visible_manifest_norms: set[str] = set()
    if scanned_set is None:
        for seg in group.segments:
            for mp in [seg.manifest_path, *seg.alternate_manifest_paths, seg.transcript_source_path]:
                if mp is None:
                    continue
                norm = _fast_normalize_entry_path(mp)
                if norm:
                    visible_manifest_norms.add(norm)

    def _path_in_export_scope(raw_path: Any) -> bool:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return False
        norm_entry = _fast_normalize_entry_path(raw_path)
        if not norm_entry:
            return False
        if scanned_set is not None:
            return _is_normalized_path_within_set(norm_entry, scanned_set)
        return norm_entry in visible_manifest_norms

    # Never leak unselected roots via `scanned_dirs` or top-level `source_manifest_paths`.
    if scanned_dirs is not None:
        if isinstance(scanned_dirs, _NormalizedPathSet):
            scoped["scanned_dirs"] = sorted(str(d) for d in scanned_dirs)
        else:
            scoped["scanned_dirs"] = sorted(
                {str(p) for p in (_normalize_resolved_path(d) or str(d) for d in scanned_dirs) if p}
            )
    else:
        scoped.pop("scanned_dirs", None)
    scoped.pop("requested_dirs", None)
    scoped.pop("source_manifest_paths", None)
    scoped.pop("original_timeline_segments", None)
    scoped.pop("original_cluster_similarity_matrix", None)
    scoped.pop("original_languages", None)

    raw_src = scoped.get("source_segments")
    if isinstance(raw_src, list):
        filtered_src: list[dict[str, Any]] = []
        for item in raw_src:
            if not isinstance(item, dict):
                continue
            sid = str(item.get("segment_id") or "").strip().lower()
            sha = str(item.get("sha256") or "").strip().lower()
            seq = item.get("sequence")
            in_scope = (
                ((sid, sha, seq) in visible_sigs)
                if (isinstance(seq, int) and not isinstance(seq, bool))
                else (sid in visible_ids)
            )
            if not in_scope:
                continue
            clean_item = dict(item)
            if "source_manifest_path" in clean_item and not _path_in_export_scope(clean_item["source_manifest_path"]):
                clean_item.pop("source_manifest_path", None)
            if isinstance(clean_item.get("source_manifest_paths"), list):
                kept_paths = [p for p in clean_item["source_manifest_paths"] if _path_in_export_scope(p)]
                if kept_paths:
                    clean_item["source_manifest_paths"] = kept_paths
                else:
                    clean_item.pop("source_manifest_paths", None)
            filtered_src.append(clean_item)
        scoped["source_segments"] = filtered_src

    raw_src_ids = scoped.get("source_segment_ids")
    if isinstance(raw_src_ids, list):
        scoped["source_segment_ids"] = [
            sid for sid in raw_src_ids if isinstance(sid, str) and sid.strip().lower() in visible_ids
        ]

    raw_reused = scoped.get("reused_existing_segments")
    if isinstance(raw_reused, list):
        scoped["reused_existing_segments"] = [
            sid for sid in raw_reused if isinstance(sid, str) and sid.strip().lower() in visible_ids
        ]

    raw_reused_sigs = scoped.get("reused_existing_signatures")
    if isinstance(raw_reused_sigs, list):
        scoped["reused_existing_signatures"] = [
            sig_item
            for sig_item in raw_reused_sigs
            if isinstance(sig_item, dict)
            and isinstance(sig_item.get("sequence"), int)
            and not isinstance(sig_item.get("sequence"), bool)
            and (
                str(sig_item.get("segment_id") or "").strip().lower(),
                str(sig_item.get("sha256") or "").strip().lower(),
                sig_item.get("sequence"),
            )
            in visible_sigs
        ]

    raw_reused_hashes = scoped.get("reused_existing_hashes")
    if isinstance(raw_reused_hashes, dict):
        scoped["reused_existing_hashes"] = {
            k: v
            for k, v in raw_reused_hashes.items()
            if isinstance(k, str) and k.strip().lower() in visible_ids
        }

    raw_reused_hashes_by_sig = scoped.get("reused_existing_hashes_by_sig")
    if isinstance(raw_reused_hashes_by_sig, dict):
        scoped["reused_existing_hashes_by_sig"] = {
            k: v
            for k, v in raw_reused_hashes_by_sig.items()
            if isinstance(k, str) and k in visible_sig_keys
        }

    raw_asr_overrides = scoped.get("asr_override_signatures")
    if isinstance(raw_asr_overrides, list):
        filtered_overrides = [
            sig_item
            for sig_item in raw_asr_overrides
            if isinstance(sig_item, dict)
            and isinstance(sig_item.get("sequence"), int)
            and not isinstance(sig_item.get("sequence"), bool)
            and (
                str(sig_item.get("segment_id") or "").strip().lower(),
                str(sig_item.get("sha256") or "").strip().lower(),
                sig_item.get("sequence"),
            )
            in visible_sigs
        ]
        if filtered_overrides:
            scoped["asr_override_signatures"] = filtered_overrides
        else:
            scoped.pop("asr_override_signatures", None)

    for seg_id_list_key in ("pending_audio_segments", "missing_audio_segments"):
        raw_id_list = scoped.get(seg_id_list_key)
        if isinstance(raw_id_list, list):
            scoped[seg_id_list_key] = [
                sid for sid in raw_id_list if isinstance(sid, str) and sid.strip().lower() in visible_ids
            ]

    for seg_issue_list_key in ("corrupted_audio_segments", "timed_out_audio_segments"):
        raw_issue_list = scoped.get(seg_issue_list_key)
        if isinstance(raw_issue_list, list):
            filtered_issues: list[dict[str, Any]] = []
            for issue_item in raw_issue_list:
                if not isinstance(issue_item, dict):
                    continue
                isid = str(issue_item.get("segment_id") or "").strip().lower()
                if isid and isid not in visible_ids:
                    continue
                clean_issue = dict(issue_item)
                if "path" in clean_issue and not _path_in_export_scope(clean_issue["path"]):
                    clean_issue.pop("path", None)
                filtered_issues.append(clean_issue)
            scoped[seg_issue_list_key] = filtered_issues

    raw_tl = scoped.get("timeline_segments")
    if isinstance(raw_tl, list):
        clean_tl: list[dict[str, Any]] = []
        for item in raw_tl:
            if not isinstance(item, dict):
                continue
            tl_sid_raw = item.get("segment_id")
            if isinstance(tl_sid_raw, str) and tl_sid_raw.strip():
                tl_sid = tl_sid_raw.strip().lower()
                tl_sha = item.get("sha256")
                tl_seq = item.get("sequence")
                if (
                    isinstance(tl_sha, str)
                    and isinstance(tl_seq, int)
                    and not isinstance(tl_seq, bool)
                ):
                    if (tl_sid, tl_sha.strip().lower(), tl_seq) not in visible_sigs:
                        continue
                elif tl_sid not in visible_ids:
                    continue
            clean_item = dict(item)
            # Strip internal cache-invalidation stamps (which embed absolute audio paths).
            clean_item.pop("duration_probe_failed_stamp", None)
            clean_item.pop("duration_probe_failed_stamps", None)
            if "existing_text_source_path" in clean_item and not _path_in_export_scope(
                clean_item["existing_text_source_path"]
            ):
                clean_item.pop("existing_text_source_path", None)
            if "source_manifest_path" in clean_item and not _path_in_export_scope(
                clean_item["source_manifest_path"]
            ):
                clean_item.pop("source_manifest_path", None)
            if isinstance(clean_item.get("source_manifest_paths"), list):
                kept_paths = [p for p in clean_item["source_manifest_paths"] if _path_in_export_scope(p)]
                if kept_paths:
                    clean_item["source_manifest_paths"] = kept_paths
                else:
                    clean_item.pop("source_manifest_paths", None)
            clean_tl.append(clean_item)
        scoped["timeline_segments"] = clean_tl


def _finite_timestamp(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _safe_timestamp_or_zero(value: Any, default: float = 0.0) -> float:
    parsed = _finite_timestamp(value)
    return parsed if parsed is not None else default


def _has_valid_utterance_interval(utt: Any) -> bool:
    """Return True only when an utterance dict has finite, non-negative, ordered `[start, end]` bounds."""
    if not isinstance(utt, dict):
        return False
    u_start = _finite_timestamp(utt.get("start", 0.0))
    if u_start is None or u_start < 0.0:
        return False
    if "end" in utt:
        u_end = _finite_timestamp(utt["end"])
        if u_end is None or u_end < 0.0 or u_end < u_start:
            return False
    return True


def _scope_cached_transcript_for_group(
    cached: dict[str, Any] | None,
    group: RecordingGroup,
    *,
    scanned_dirs: list[str] | None = None,
    incomplete_paths: list[str] | set[str] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
    conflict_issues: list[dict[str, str]] | None = None,
    coverage_probe_only: bool = False,
) -> tuple[dict[str, Any] | None, list[str], list[str], bool, int]:
    """Scope & rebase a cached transcript in memory when cached segments differ from visible verified segments.

    Never modifies the cache file on disk.
    Returns `(scoped_cached, omitted_cached_ids, uncached_visible_ids, timestamps_rebased, omitted_boundary_count)`.
    """
    if not isinstance(cached, dict):
        return None, [], [], True, 0
    raw_utts_top = cached.get("utterances")
    if not isinstance(raw_utts_top, list) or not all(isinstance(u, dict) for u in raw_utts_top):
        return None, [], [], True, 0

    if fingerprint_cache is None:
        fingerprint_cache = {}
    group_conflicts = _group_conflicting_segment_issues(group, conflict_issues)
    visible_seq_gaps = _detect_missing_sequence_gaps([group]) if not coverage_probe_only else []
    conflict_seg_sigs, conflict_seg_ids = _conflicting_segment_sigs_and_ids(group, group_conflicts)
    visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
    visible_ids = {s.segment_id for s in group.segments}
    verified_sigs_opt = _verified_cached_segment_signatures(
        cached,
        group,
        include_existing=False,
        scanned_dirs=scanned_dirs,
        incomplete_paths=incomplete_paths,
        fingerprint_cache=fingerprint_cache,
    )
    is_legacy_cache = verified_sigs_opt is None

    if is_legacy_cache:
        # Handle empty legacy caches (e.g. a silent recording cached before upgrade) BEFORE probing
        # or decoding any audio: there are no cached turns whose boundaries need verification.
        raw_legacy_utts = cached.get("utterances")
        has_any_legacy_utt = isinstance(raw_legacy_utts, list) and any(isinstance(u, dict) for u in raw_legacy_utts)
        if not has_any_legacy_utt:
            if group.has_existing_transcript and not group_conflicts:
                return None, [], sorted(visible_ids), True, 0
            scoped = dict(cached)
            scoped["scoped_to_visible_segments"] = True
            scoped["legacy_unverified_coverage"] = True
            unverified_all = sorted(visible_ids)
            if unverified_all:
                scoped["unverified_visible_segments"] = unverified_all
            if group_conflicts:
                scoped["partial"] = True
                scoped["conflicting_segments"] = sorted(conflict_seg_ids)
                scoped["conflict_details"] = group_conflicts
                scoped["timeline_offsets_uncertain"] = True
                fallback_payload = _build_existing_transcript_payload(
                    group,
                    conflict_issues=group_conflicts,
                )
                unaffected_phone_utts = [
                    dict(u, timestamp_basis="visible_subset", phone_fallback_only=True)
                    for u in ((fallback_payload.get("utterances") if isinstance(fallback_payload, dict) else None) or [])
                    if isinstance(u, dict)
                ]
                scoped["utterances"] = unaffected_phone_utts
                scoped["cached_turns_retained"] = False
                _scope_acoustic_evidence(cached, scoped, [])
                _sync_scoped_aggregate_text(scoped, unaffected_phone_utts)
            else:
                scoped["utterances"] = []
                scoped["cached_turns_retained"] = False
                _scope_acoustic_evidence(cached, scoped, [])
                _sync_scoped_aggregate_text(scoped, [])
            scoped["timestamps_rebased"] = False
            _redact_scoped_export_provenance(scoped, group, scanned_dirs=scanned_dirs)
            return scoped, [], unverified_all, False, 0

        legacy_utt_ids = _extract_utterance_segment_ids(cached)
        omitted_cached_ids_pre = sorted(legacy_utt_ids - visible_ids) if legacy_utt_ids else []
        legacy_subset_unverifiable_pre = bool(omitted_cached_ids_pre or group_conflicts)

        # Pre-scan cached utterances so playback verification decodes ONLY as many prefix clips
        # as needed:
        # - If a tagged legacy subset is already unverifiable (`omitted_cached_ids` or `group_conflicts`),
        #   skip playback decoding completely unless a segment lacks `endedAt` during full export.
        # - In `coverage_probe_only=True` (`cmd_check`), stop decoding as soon as ANY cached turn
        #   fits within the verified playback prefix (`cached_turns_retained == True`)!
        # - In full scoping, stop once the verified prefix covers `max_needed_utt_end` and all
        #   target visible utterance segment IDs (and any remaining clips already declare `endedAt`).
        # Legacy ASR rounded saved utterance timestamps to 2 decimal places (`round(t, 2)`),
        # so allow up to 0.015s of rounding slack when checking clip playback boundaries.
        legacy_ts_tol = 0.015
        candidate_legacy_bounds: list[tuple[float, float, str]] = []
        max_needed_utt_end: float = 0.0
        target_visible_utt_ids: set[str] = set()
        for u in raw_legacy_utts:
            if not isinstance(u, dict):
                continue
            if _is_utterance_conflicting(u, conflict_seg_sigs, conflict_seg_ids):
                continue
            raw_s = u.get("start")
            raw_e = u.get("end")
            if (
                isinstance(raw_s, bool)
                or isinstance(raw_e, bool)
                or not isinstance(raw_s, (int, float))
                or not isinstance(raw_e, (int, float))
            ):
                continue
            u_s = float(raw_s)
            u_e = float(raw_e)
            if not (math.isfinite(u_s) and math.isfinite(u_e)) or u_s < -legacy_ts_tol or u_e < u_s - legacy_ts_tol:
                continue
            u_sid_l = str(u.get("segment_id") or "").strip().lower()
            if legacy_utt_ids:
                if not u_sid_l or u_sid_l not in visible_ids:
                    continue
                target_visible_utt_ids.add(u_sid_l)
            candidate_legacy_bounds.append((u_s, u_e, u_sid_l))
            if u_e > max_needed_utt_end:
                max_needed_utt_end = u_e

        # For full scoping, identify the last segment whose offset or duration depends on
        # verified playback durations (missing `endedAt`, merged phone text, or highlight markers),
        # so silent intermediate clips before later phone text/markers are never left unverified.
        last_offset_dependent_idx = -1
        for idx_s, seg_s in enumerate(group.segments):
            if (
                seg_s.duration_seconds <= 0
                or bool((seg_s.existing_transcript or "").strip())
                or bool(seg_s.markers)
            ):
                last_offset_dependent_idx = idx_s

        need_playback_probe = bool(candidate_legacy_bounds) and not (
            legacy_utt_ids and legacy_subset_unverifiable_pre
        )

        # Build reconcilable contiguous visible prefix bounds starting at the group's first
        # clip sequence (`0` by default, or `recordingGroup.firstSequence` when consistently
        # declared) using VERIFIED DECODED PLAYBACK DURATIONS (never unverified manifest wall-clock
        # durations, which can exceed actual decoded sample length and allow a midpoint-tagged turn
        # to bleed across an omitted clip boundary). If a verified playback boundary cannot be
        # established for a clip, stop the prefix so unverifiable legacy turns are omitted cleanly.
        legacy_expected_first_seq: int | None = 0
        explicit_first_seqs = {
            s.group_first_sequence for s in group.segments if s.group_first_sequence is not None
        }
        if explicit_first_seqs:
            if len(explicit_first_seqs) == 1:
                sole_first = next(iter(explicit_first_seqs))
                legacy_expected_first_seq = sole_first if sole_first >= 0 else None
            else:
                legacy_expected_first_seq = None
        legacy_reconcilable_prefix_end: float | None = None
        legacy_reconcilable_prefix_ids: set[str] = set()
        legacy_prefix_intervals: dict[tuple[str, str, int], tuple[float, float]] = {}
        legacy_prefix_intervals_by_id: dict[str, list[tuple[tuple[str, str, int], float, float]]] = {}
        legacy_prefix_ordered: list[tuple[int, float, float]] = []
        legacy_verified_timeline_segments: list[dict[str, Any]] = []
        if need_playback_probe and group.segments and not group_conflicts and legacy_expected_first_seq is not None:
            known_slots = [
                None
                if seg.has_conflicting_explicit_sequence
                else (seg.sequence if seg.has_explicit_sequence else _filename_hint_sequence(seg))
                for seg in group.segments
            ]
            seq_counts: dict[int, int] = {}
            for slot in known_slots:
                if slot is not None:
                    seq_counts[slot] = seq_counts.get(slot, 0) + 1
            if (
                known_slots[0] == legacy_expected_first_seq
                and seq_counts.get(legacy_expected_first_seq, 0) == 1
            ):
                cursor_end = 0.0
                expected_seq = legacy_expected_first_seq
                for seg_idx, seg in enumerate(group.segments):
                    seg_slot = known_slots[seg_idx]
                    if (
                        seg_slot is None
                        or seg_slot != expected_seq
                        or seq_counts.get(seg_slot, 0) != 1
                    ):
                        break
                    playback_dur = _verified_segment_playback_duration_seconds(
                        seg,
                        fingerprint_cache=fingerprint_cache,
                    )
                    if playback_dur is None or playback_dur <= 0:
                        break
                    seg_p_start = cursor_end
                    cursor_end += playback_dur
                    legacy_reconcilable_prefix_ids.add(seg.segment_id)
                    seg_sig_p = (seg.segment_id, seg.sha256, seg.sequence)
                    legacy_prefix_intervals[seg_sig_p] = (seg_p_start, cursor_end)
                    legacy_prefix_intervals_by_id.setdefault(seg.segment_id, []).append(
                        (seg_sig_p, seg_p_start, cursor_end)
                    )
                    legacy_prefix_ordered.append((seg_idx, seg_p_start, cursor_end))
                    legacy_verified_timeline_segments.append(
                        {
                            "segment_id": seg.segment_id,
                            "sha256": seg.sha256,
                            "sequence": seg.sequence,
                            "offset_start": round(seg_p_start, 3),
                            "offset_end": round(cursor_end, 3),
                            "duration_seconds": round(playback_dur, 3),
                            "duration_source": "audio",
                        }
                    )
                    expected_seq += 1
                    if coverage_probe_only:
                        # Preflight (`cmd_check`) only needs to know whether at least one cached
                        # turn fits within the verified playback prefix (including midpoint match
                        # for tagged legacy turns); stop decoding immediately once confirmed!
                        if any(
                            c_e <= cursor_end + legacy_ts_tol
                            and (
                                not legacy_utt_ids
                                or any(
                                    (iv_s - legacy_ts_tol) <= (0.5 * (c_s + c_e)) <= (iv_e + legacy_ts_tol)
                                    for _, iv_s, iv_e in legacy_prefix_intervals_by_id.get(c_sid, ())
                                )
                            )
                            for c_s, c_e, c_sid in candidate_legacy_bounds
                        ):
                            break
                    else:
                        if (
                            cursor_end - legacy_ts_tol > max_needed_utt_end
                            and (not legacy_utt_ids or target_visible_utt_ids.issubset(legacy_reconcilable_prefix_ids))
                            and seg_idx >= last_offset_dependent_idx
                        ):
                            break
                if legacy_reconcilable_prefix_ids:
                    legacy_reconcilable_prefix_end = cursor_end

        def _legacy_turn_within_reconcilable_bounds(
            u: dict[str, Any],
            *,
            require_sid_in_prefix: bool,
        ) -> bool:
            if legacy_reconcilable_prefix_end is None:
                return False
            raw_s = u.get("start")
            raw_e = u.get("end")
            if (
                isinstance(raw_s, bool)
                or isinstance(raw_e, bool)
                or not isinstance(raw_s, (int, float))
                or not isinstance(raw_e, (int, float))
            ):
                return False
            u_s = float(raw_s)
            u_e = float(raw_e)
            if not (math.isfinite(u_s) and math.isfinite(u_e)):
                return False
            if (
                u_s < -legacy_ts_tol
                or u_e < u_s - legacy_ts_tol
                or u_e > legacy_reconcilable_prefix_end + legacy_ts_tol
            ):
                return False
            if require_sid_in_prefix:
                u_sid_l = str(u.get("segment_id") or "").strip().lower()
                seg_ivs = legacy_prefix_intervals_by_id.get(u_sid_l)
                if not seg_ivs:
                    return False
                # Legacy ASR tagged each utterance with the segment covering its midpoint;
                # verify that the midpoint still falls inside that segment's verified playback
                # interval so reordered/swapped clips cannot misattribute speech across clips.
                u_mid = 0.5 * (u_s + u_e)
                if not any(
                    (iv_s - legacy_ts_tol) <= u_mid <= (iv_e + legacy_ts_tol)
                    for _, iv_s, iv_e in seg_ivs
                ):
                    return False
            return True

        if not legacy_utt_ids:
            # Hand-crafted or untagged legacy cache without segment IDs on utterances:
            # keep turns whose timestamps reconcile within verified playback bounds, omit
            # out-of-bounds turns, merge current phone text for any demonstrably uncovered clip,
            # and mark coverage unverified.
            scoped = dict(cached)
            scoped["scoped_to_visible_segments"] = True
            scoped["legacy_unverified_coverage"] = True
            if legacy_verified_timeline_segments:
                scoped["legacy_verified_timeline_segments"] = legacy_verified_timeline_segments
            unverified_all = sorted(visible_ids)
            if unverified_all:
                scoped["unverified_visible_segments"] = unverified_all
            omitted_untagged_boundary = 0
            if group_conflicts:
                scoped["partial"] = True
                scoped["conflicting_segments"] = sorted(conflict_seg_ids)
                scoped["conflict_details"] = group_conflicts
                scoped["timeline_offsets_uncertain"] = True
                # Discard unattributable legacy turns so conflicting audio cannot leak, while
                # preserving readable on-device phone transcripts from unaffected segments.
                fallback_payload = _build_existing_transcript_payload(
                    group,
                    conflict_issues=group_conflicts,
                )
                unaffected_phone_utts = [
                    dict(u, timestamp_basis="visible_subset", phone_fallback_only=True)
                    for u in ((fallback_payload.get("utterances") if isinstance(fallback_payload, dict) else None) or [])
                    if isinstance(u, dict)
                ]
                scoped["utterances"] = unaffected_phone_utts
                scoped["cached_turns_retained"] = False
                _scope_acoustic_evidence(cached, scoped, [])
                _sync_scoped_aggregate_text(scoped, unaffected_phone_utts)
            else:
                retained_untagged: list[dict[str, Any]] = []
                untagged_speech_idx = -1
                for u in (scoped.get("utterances") or []):
                    if not isinstance(u, dict):
                        continue
                    is_speech = str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
                    if is_speech:
                        untagged_speech_idx += 1
                    if _legacy_turn_within_reconcilable_bounds(u, require_sid_in_prefix=False):
                        item = dict(u)
                        if is_speech:
                            item["_orig_speech_idx"] = untagged_speech_idx
                        retained_untagged.append(item)
                    else:
                        omitted_untagged_boundary += 1

                def _untagged_overlaps_interval(u: dict[str, Any], iv_s: float, iv_e: float) -> bool:
                    us = _finite_timestamp(u.get("start", 0.0))
                    ue = _finite_timestamp(u["end"]) if "end" in u else us
                    if us is None or ue is None:
                        return False
                    if abs(ue - us) <= 1e-6:
                        return iv_s - 1e-6 <= us <= iv_e + 1e-6
                    return ue > iv_s + 1e-6 and us < iv_e - 1e-6

                merged_untagged_phone_utts: list[tuple[int, dict[str, Any]]] = []
                merged_untagged_existing_ids: list[str] = []
                vis_offset_cursor = 0.0
                for seg_idx, seg in enumerate(group.segments):
                    sig = (seg.segment_id, seg.sha256, seg.sequence)
                    iv = legacy_prefix_intervals.get(sig)
                    seg_vis_dur = max(0.0, iv[1] - iv[0]) if iv is not None else seg.duration_seconds
                    seg_vis_start = vis_offset_cursor
                    vis_offset_cursor += seg_vis_dur
                    txt = (seg.existing_transcript or "").strip()
                    if not txt:
                        continue
                    covered_by_untagged = iv is not None and any(
                        str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
                        and _untagged_overlaps_interval(u, iv[0], iv[1])
                        for u in retained_untagged
                    )
                    if not covered_by_untagged:
                        merged_untagged_phone_utts.append(
                            (
                                seg_idx,
                                {
                                    "start": round(seg_vis_start, 2),
                                    "end": round(seg_vis_start + seg_vis_dur, 2),
                                    "lang": None,
                                    "event": "Speech",
                                    "emotion": None,
                                    "segment_id": seg.segment_id,
                                    "segment_sha256": seg.sha256,
                                    "segment_sequence": seg.sequence,
                                    "source": "existing",
                                    "speaker": None,
                                    "timestamp_basis": "visible_subset",
                                    "phone_fallback_only": True,
                                    "text": txt,
                                },
                            )
                        )
                        if seg.segment_id not in merged_untagged_existing_ids:
                            merged_untagged_existing_ids.append(seg.segment_id)

                if merged_untagged_phone_utts:
                    def _untagged_seg_pos(u: dict[str, Any]) -> int:
                        us = _safe_timestamp_or_zero(u.get("start"))
                        ue = _safe_timestamp_or_zero(u.get("end"), us)
                        mid = 0.5 * (us + ue)
                        for s_idx, iv_s, iv_e in legacy_prefix_ordered:
                            if iv_s - 1e-6 <= mid <= iv_e + 1e-6:
                                return s_idx
                        return len(group.segments)

                    ordered_combined: list[tuple[int, float, int, dict[str, Any]]] = []
                    for orig_i, u in enumerate(retained_untagged):
                        item = dict(u)
                        if "timestamp_basis" not in item:
                            item["timestamp_basis"] = "legacy_full_session"
                        ordered_combined.append((_untagged_seg_pos(item), _safe_timestamp_or_zero(item.get("start")), orig_i, item))
                    base_ord = len(retained_untagged)
                    for idx_p, (s_idx, p_utt) in enumerate(merged_untagged_phone_utts):
                        ordered_combined.append((s_idx, _safe_timestamp_or_zero(p_utt.get("start")), base_ord + idx_p, p_utt))
                    ordered_combined.sort(key=lambda t: (t[0], t[1], t[2]))
                    final_untagged_utts = [t[3] for t in ordered_combined]
                    scoped["merged_existing_visible_segments"] = sorted(merged_untagged_existing_ids)
                    if retained_untagged:
                        scoped["mixed_timestamp_bases"] = True
                else:
                    final_untagged_utts = retained_untagged

                # Clear stale `sim_to_prev` whenever a merged phone turn or omitted turn breaks
                # direct acoustic predecessor adjacency between consecutive speech turns.
                prev_untagged_speech_idx: int | None = None
                for item in final_untagged_utts:
                    orig_s_idx = item.pop("_orig_speech_idx", None)
                    if str(item.get("event") or "Speech") in NON_SPEECH_EVENTS:
                        continue
                    if orig_s_idx is None:
                        if "sim_to_prev" in item:
                            item["sim_to_prev"] = None
                        prev_untagged_speech_idx = None
                    else:
                        if prev_untagged_speech_idx is None or orig_s_idx != prev_untagged_speech_idx + 1:
                            if "sim_to_prev" in item:
                                item["sim_to_prev"] = None
                        prev_untagged_speech_idx = orig_s_idx

                scoped["utterances"] = final_untagged_utts
                scoped["cached_turns_retained"] = bool(retained_untagged)
                if omitted_untagged_boundary:
                    scoped["omitted_boundary_utterance_count"] = omitted_untagged_boundary
                    scoped["partial"] = True
                    _scope_acoustic_evidence(cached, scoped, retained_untagged)
                _sync_scoped_aggregate_text(scoped, final_untagged_utts)
            scoped["timestamps_rebased"] = False
            _redact_scoped_export_provenance(scoped, group, scanned_dirs=scanned_dirs)
            if visible_seq_gaps:
                scoped["partial"] = True
                scoped["missing_sequence_gaps"] = visible_seq_gaps
            return scoped, [], unverified_all, False, omitted_untagged_boundary
        omitted_cached_ids = omitted_cached_ids_pre
        legacy_subset_unverifiable = legacy_subset_unverifiable_pre
        # Legacy caches lack segment-offset timelines and cannot represent silent segments, so
        # timestamp alignment against the visible timeline cannot be established from utterance IDs.
        legacy_offsets_aligned = False
        scoped = dict(cached)
        if legacy_verified_timeline_segments:
            scoped["legacy_verified_timeline_segments"] = legacy_verified_timeline_segments
        scoped_utts: list[dict[str, Any]] = []
        retained_legacy_cached_turns = 0
        retained_legacy_sigs: set[tuple[str, str, int]] = set()
        retained_legacy_speech_sigs: set[tuple[str, str, int]] = set()
        omitted_legacy_boundary_count = 0
        speech_idx = -1
        for u in cached.get("utterances") or []:
            if not isinstance(u, dict):
                continue
            is_speech = str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
            if is_speech:
                speech_idx += 1
            u_sid = str(u.get("segment_id") or "").strip().lower()
            if _is_utterance_conflicting(u, conflict_seg_sigs, conflict_seg_ids):
                continue
            if legacy_subset_unverifiable or not _legacy_turn_within_reconcilable_bounds(u, require_sid_in_prefix=True):
                if not u_sid or u_sid in visible_ids:
                    omitted_legacy_boundary_count += 1
                continue
            item = dict(u)
            if is_speech:
                item["_orig_speech_idx"] = speech_idx
            if u_sid:
                u_mid = 0.5 * (float(u["start"]) + float(u["end"]))
                matched_sigs = [
                    p_sig
                    for p_sig, iv_s, iv_e in legacy_prefix_intervals_by_id.get(u_sid, ())
                    if (iv_s - legacy_ts_tol) <= u_mid <= (iv_e + legacy_ts_tol)
                ]
                # Only credit coverage when a turn is uniquely attributable to a single clip;
                # an ambiguous boundary turn must not suppress phone-text fallbacks on both clips,
                # and non-speech events (e.g. `[BGM]`) never suppress phone speech transcripts.
                if len(matched_sigs) == 1:
                    retained_legacy_sigs.add(matched_sigs[0])
                    if is_speech:
                        retained_legacy_speech_sigs.add(matched_sigs[0])
                    item["_matched_legacy_sig"] = matched_sigs[0]
            scoped_utts.append(item)
            retained_legacy_cached_turns += 1
        unverified_visible_ids = (
            sorted(visible_ids)
            if legacy_subset_unverifiable
            else sorted(
                {
                    s.segment_id
                    for s in group.segments
                    if (s.segment_id, s.sha256, s.sequence) not in retained_legacy_sigs
                }
            )
        )

        # Merge available on-device phone text for visible clips not covered in the legacy
        # cache (tracked per `(segment_id, sha256, sequence)` clip rather than bare `segment_id`
        # so distinct clips sharing an ID never suppress one another's phone transcripts).
        merged_existing_ids: list[str] = []
        remaining_unverified_ids: list[str] = []
        remaining_unverified_count = 0
        offset_cursor = 0.0
        seen_legacy_conflict_slots: set[tuple[str, str, int]] = set()
        unique_legacy_visible_slots = 0
        for seg in group.segments:
            sig = (seg.segment_id, seg.sha256, seg.sequence)
            if sig in conflict_seg_sigs:
                slot_key = _conflict_cursor_slot_key(seg)
                if slot_key not in seen_legacy_conflict_slots:
                    seen_legacy_conflict_slots.add(slot_key)
                    unique_legacy_visible_slots += 1
                    offset_cursor += seg.duration_seconds
                    remaining_unverified_count += 1
                if seg.segment_id not in remaining_unverified_ids:
                    remaining_unverified_ids.append(seg.segment_id)
                continue
            unique_legacy_visible_slots += 1
            seg_start = offset_cursor
            iv = legacy_prefix_intervals.get(sig)
            seg_dur = max(0.0, iv[1] - iv[0]) if iv is not None else seg.duration_seconds
            offset_cursor += seg_dur
            if not legacy_subset_unverifiable and sig in retained_legacy_speech_sigs:
                continue
            txt = (seg.existing_transcript or "").strip()
            if txt:
                scoped_utts.append(
                    {
                        "start": round(seg_start, 2),
                        "end": round(seg_start + seg_dur, 2),
                        "lang": None,
                        "event": "Speech",
                        "emotion": None,
                        "segment_id": seg.segment_id,
                        "segment_sha256": seg.sha256,
                        "segment_sequence": seg.sequence,
                        "source": "existing",
                        "speaker": None,
                        "timestamp_basis": "visible_subset",
                        "phone_fallback_only": True,
                        "text": txt,
                    }
                )
                if seg.segment_id not in merged_existing_ids:
                    merged_existing_ids.append(seg.segment_id)
            elif not legacy_subset_unverifiable and sig in retained_legacy_sigs:
                continue
            else:
                remaining_unverified_count += 1
                if seg.segment_id not in remaining_unverified_ids:
                    remaining_unverified_ids.append(seg.segment_id)

        if merged_existing_ids:
            seg_order_by_sig = {(s.segment_id, s.sha256, s.sequence): idx for idx, s in enumerate(group.segments)}
            seg_order_by_id: dict[str, int] = {}
            for idx, s in enumerate(group.segments):
                seg_order_by_id.setdefault(s.segment_id, idx)
            for u in scoped_utts:
                if "timestamp_basis" not in u:
                    u["timestamp_basis"] = "legacy_full_session"

            def _legacy_turn_sort_key(indexed_utt: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
                orig_idx, utt = indexed_utt
                sid = str(utt.get("segment_id") or "").strip().lower()
                u_sha = utt.get("segment_sha256")
                u_seq = utt.get("segment_sequence")
                pos: int | None = None
                matched_sig = utt.get("_matched_legacy_sig")
                if isinstance(matched_sig, tuple):
                    pos = seg_order_by_sig.get(matched_sig)
                if pos is None and isinstance(u_sha, str) and isinstance(u_seq, int):
                    pos = seg_order_by_sig.get((sid, u_sha.strip().lower(), u_seq))
                if pos is None:
                    pos = seg_order_by_id.get(sid)
                if pos is None:
                    pos = len(group.segments)
                return (pos, _safe_timestamp_or_zero(utt.get("start")), orig_idx)

            scoped_utts = [u for _, u in sorted(enumerate(scoped_utts), key=_legacy_turn_sort_key)]
            scoped["merged_existing_visible_segments"] = sorted(merged_existing_ids)
            if retained_legacy_cached_turns > 0:
                scoped["mixed_timestamp_bases"] = True

        prev_legacy_speech_idx: int | None = None
        for item in scoped_utts:
            orig_s_idx = item.pop("_orig_speech_idx", None)
            item.pop("_matched_legacy_sig", None)
            if str(item.get("event") or "Speech") in NON_SPEECH_EVENTS:
                continue
            if orig_s_idx is None:
                if "sim_to_prev" in item:
                    item["sim_to_prev"] = None
                prev_legacy_speech_idx = None
            else:
                if prev_legacy_speech_idx is None or orig_s_idx != prev_legacy_speech_idx + 1:
                    if "sim_to_prev" in item:
                        item["sim_to_prev"] = None
                prev_legacy_speech_idx = orig_s_idx

        scoped["utterances"] = scoped_utts
        if omitted_cached_ids or merged_existing_ids or group_conflicts or omitted_legacy_boundary_count:
            if omitted_cached_ids:
                scoped["omitted_cached_segments"] = omitted_cached_ids
                scoped["missing_cached_segments"] = omitted_cached_ids
            _scope_acoustic_evidence(cached, scoped, scoped_utts if retained_legacy_cached_turns > 0 else [])
        _sync_scoped_aggregate_text(scoped, scoped_utts)
        scoped["scoped_to_visible_segments"] = True
        scoped["legacy_unverified_coverage"] = True
        scoped["cached_turns_retained"] = retained_legacy_cached_turns > 0
        scoped["uncovered_visible_segment_count"] = remaining_unverified_count
        scoped["covered_visible_segment_count"] = max(0, unique_legacy_visible_slots - remaining_unverified_count)
        if omitted_legacy_boundary_count:
            scoped["omitted_boundary_utterance_count"] = omitted_legacy_boundary_count
            scoped["partial"] = True
        if remaining_unverified_ids:
            scoped["unverified_visible_segments"] = sorted(remaining_unverified_ids)
        if group_conflicts:
            scoped["partial"] = True
            scoped["conflicting_segments"] = sorted(conflict_seg_ids)
            scoped["conflict_details"] = group_conflicts
            scoped["timeline_offsets_uncertain"] = True
        scoped["timestamps_rebased"] = legacy_offsets_aligned and not group_conflicts
        _redact_scoped_export_provenance(scoped, group, scanned_dirs=scanned_dirs)
        if visible_seq_gaps:
            scoped["partial"] = True
            scoped["missing_sequence_gaps"] = visible_seq_gaps
        return (
            scoped,
            omitted_cached_ids,
            sorted(remaining_unverified_ids),
            legacy_offsets_aligned and not group_conflicts,
            omitted_legacy_boundary_count,
        )

    verified_sigs = {sig for sig in verified_sigs_opt if sig not in conflict_seg_sigs}
    cached_sigs = _signature_tuples(cached.get("source_segments")) or set()
    dup_cached_sigs = (
        _duplicate_signatures_in_entries(cached.get("source_segments"))
        | _duplicate_signatures_in_entries(cached.get("timeline_segments"))
    )
    dup_visible_sigs = _duplicate_signatures_in_group(group)
    ambiguous_dup_sigs = dup_cached_sigs | dup_visible_sigs
    omitted_cached_sigs = cached_sigs - verified_sigs
    uncached_visible_sigs = visible_sigs - verified_sigs
    uncached_visible_ids = sorted({sid for sid, _, _ in uncached_visible_sigs})
    ambiguous_visible_ids = (
        {sid for sid, _, _ in uncached_visible_sigs}
        | {sid for sid, _, _ in ambiguous_dup_sigs}
        | conflict_seg_ids
    )
    verified_ids = {sid for sid, _, _ in verified_sigs} - ambiguous_visible_ids
    verified_id_sha = {(sid, sha) for sid, sha, _ in verified_sigs}

    cached_ids: set[str] = set()
    seq_by_id: dict[str, int] = {}
    sig_count_by_id: dict[str, int] = {}
    for sid, _sha, seq in cached_sigs:
        cached_ids.add(sid)
        seq_by_id[sid] = seq
        sig_count_by_id[sid] = sig_count_by_id.get(sid, 0) + 1
    multi_sig_cached_ids = (
        {sid for sid, count in sig_count_by_id.items() if count > 1}
        | {sid for sid, _, _ in dup_cached_sigs}
    )

    raw_timeline = cached.get("timeline_segments") if isinstance(cached.get("timeline_segments"), list) else []
    cached_timeline_by_sig: dict[tuple[str, str, int], dict[str, Any]] = {}
    cached_timeline_by_id: dict[str, dict[str, Any]] = {}
    cached_offset_by_sig: dict[tuple[str, str, int], float] = {}
    cached_offset_by_id: dict[str, float] = {}
    for item in raw_timeline:
        if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
            sid = item["segment_id"].strip().lower()
            if sid:
                cached_ids.add(sid)
                tl_sha = item.get("sha256")
                tl_seq = item.get("sequence")
                if isinstance(tl_sha, str) and isinstance(tl_seq, int):
                    sig_key = (sid, tl_sha.strip().lower(), tl_seq)
                    if sig_key not in dup_cached_sigs:
                        cached_timeline_by_sig[sig_key] = item
                        o_start_val = _finite_timestamp(item.get("offset_start"))
                        if o_start_val is not None:
                            cached_offset_by_sig[sig_key] = o_start_val
                if sid not in multi_sig_cached_ids:
                    cached_timeline_by_id[sid] = item
                    o_start_val = _finite_timestamp(item.get("offset_start"))
                    if o_start_val is not None:
                        cached_offset_by_id[sid] = o_start_val
                if sid not in seq_by_id and isinstance(tl_seq, int):
                    seq_by_id[sid] = tl_seq
    cached_ids.update(_extract_utterance_segment_ids(cached))

    omitted_cached_ids = sorted(
        (cached_ids - verified_ids) | {sid for sid, _, _ in omitted_cached_sigs}
    )
    missing_cached_ids = sorted(sid for sid in omitted_cached_ids if sid not in visible_ids)
    stale_cached_ids = sorted(sid for sid in omitted_cached_ids if sid in visible_ids)
    visible_sig_order = [(s.segment_id, s.sha256, s.sequence) for s in group.segments]
    cached_sig_order = _ordered_signature_list(cached.get("source_segments"))
    order_matches = (cached_sig_order == visible_sig_order)
    asr_runs_match = _asr_run_boundaries_match_cache(
        cached,
        group,
        cached_sigs,
        cached_timeline_by_sig,
        cached_timeline_by_id,
        multi_sig_cached_ids,
    )
    has_invalid_utt_timestamps = any(
        not _has_valid_utterance_interval(u)
        for u in raw_utts_top
    )
    verified_id_seq = {(sid, seq) for sid, _, seq in verified_sigs}
    has_mismatched_utt_sig = False
    for u in raw_utts_top:
        u_sid_raw = u.get("segment_id")
        if not isinstance(u_sid_raw, str) or not u_sid_raw.strip():
            has_mismatched_utt_sig = True
            break
        u_sid = u_sid_raw.strip().lower()
        u_sha_raw = u.get("segment_sha256")
        u_seq_raw = u.get("segment_sequence")
        u_sha = u_sha_raw.strip().lower() if isinstance(u_sha_raw, str) else None
        u_seq = u_seq_raw if (isinstance(u_seq_raw, int) and not isinstance(u_seq_raw, bool)) else None
        if (u_sha_raw is not None and u_sha is None) or (u_seq_raw is not None and u_seq is None):
            has_mismatched_utt_sig = True
            break
        if u_sha is not None and u_seq is not None:
            if (u_sid, u_sha, u_seq) not in verified_sigs:
                has_mismatched_utt_sig = True
                break
        elif u_sha is not None:
            if (u_sid, u_sha) not in verified_id_sha:
                has_mismatched_utt_sig = True
                break
        elif u_seq is not None:
            if (u_sid, u_seq) not in verified_id_seq:
                has_mismatched_utt_sig = True
                break
    has_uncertain_offsets = bool(cached.get("timeline_offsets_uncertain")) or bool(group_conflicts)
    if (
        not group_conflicts
        and not ambiguous_dup_sigs
        and not omitted_cached_sigs
        and not omitted_cached_ids
        and not uncached_visible_sigs
        and not has_invalid_utt_timestamps
        and not has_mismatched_utt_sig
        and order_matches
        and asr_runs_match
    ):
        # Copy corrected manifest capture timestamps (`started_at_ms`, `ended_at_ms`) into the
        # exported timeline when any clip's capture time changed without invalidating speech/offsets.
        if raw_timeline:
            seg_by_sig_fast = {(s.segment_id, s.sha256, s.sequence): s for s in group.segments}
            seg_by_id_fast: dict[str, SegmentRecord] = {}
            for s in group.segments:
                if s.segment_id not in multi_sig_cached_ids:
                    seg_by_id_fast.setdefault(s.segment_id, s)
            needs_ts_refresh = False
            refreshed_tl: list[dict[str, Any]] = []
            for entry in raw_timeline:
                if not isinstance(entry, dict):
                    refreshed_tl.append(entry)
                    continue
                e_sid = str(entry.get("segment_id") or "").strip().lower()
                e_sha = entry.get("sha256")
                e_seq = entry.get("sequence")
                matched_fast: SegmentRecord | None = None
                if isinstance(e_sha, str) and isinstance(e_seq, int):
                    matched_fast = seg_by_sig_fast.get((e_sid, e_sha.strip().lower(), e_seq))
                if matched_fast is None and e_sid not in multi_sig_cached_ids:
                    matched_fast = seg_by_id_fast.get(e_sid)
                if matched_fast is not None and (
                    entry.get("started_at_ms") != matched_fast.started_at_ms
                    or entry.get("ended_at_ms") != matched_fast.ended_at_ms
                ):
                    needs_ts_refresh = True
                    updated_entry = dict(entry)
                    updated_entry["started_at_ms"] = matched_fast.started_at_ms
                    updated_entry["ended_at_ms"] = matched_fast.ended_at_ms
                    refreshed_tl.append(updated_entry)
                else:
                    refreshed_tl.append(entry)
            if needs_ts_refresh:
                refreshed_cached = dict(cached)
                refreshed_cached["timeline_segments"] = refreshed_tl
                if not coverage_probe_only:
                    _redact_scoped_export_provenance(refreshed_cached, group, scanned_dirs=scanned_dirs)
                    if visible_seq_gaps:
                        refreshed_cached["partial"] = True
                        refreshed_cached["missing_sequence_gaps"] = visible_seq_gaps
                return refreshed_cached, [], [], not has_uncertain_offsets, 0
        if coverage_probe_only:
            return cached, [], [], not has_uncertain_offsets, 0
        fast_scoped = dict(cached)
        _redact_scoped_export_provenance(fast_scoped, group, scanned_dirs=scanned_dirs)
        if visible_seq_gaps:
            fast_scoped["partial"] = True
            fast_scoped["missing_sequence_gaps"] = visible_seq_gaps
        return fast_scoped, [], [], not has_uncertain_offsets, 0

    def _timeline_for_seg(seg: SegmentRecord) -> dict[str, Any] | None:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in ambiguous_dup_sigs:
            return None
        if sig in cached_timeline_by_sig:
            return cached_timeline_by_sig[sig]
        if seg.segment_id not in multi_sig_cached_ids:
            return cached_timeline_by_id.get(seg.segment_id)
        return None

    def _cached_offset_for_seg(seg: SegmentRecord) -> float | None:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in ambiguous_dup_sigs:
            return None
        if sig in cached_offset_by_sig:
            return cached_offset_by_sig[sig]
        if seg.segment_id not in multi_sig_cached_ids:
            return cached_offset_by_id.get(seg.segment_id)
        return None

    scope_id_counts: dict[str, int] = {}
    scope_id_sha_counts: dict[tuple[str, str], int] = {}
    for s in group.segments:
        scope_id_counts[s.segment_id] = scope_id_counts.get(s.segment_id, 0) + 1
        scope_id_sha_counts[(s.segment_id, s.sha256)] = scope_id_sha_counts.get((s.segment_id, s.sha256), 0) + 1
    cached_by_id = _index_signatures_by_id(cached_sigs)
    scope_src_csha_by_sig, scope_src_paths_by_sig = _source_segment_index(cached)

    # Advance visible offsets using decoded/cached audio durations whenever the underlying audio
    # identity is unchanged — even if only the transcript or sequence changed (e.g. a phone sidecar
    # arrived or sequence was edited for a segment without `endedAt`) — so markers never shift to 0s.
    def _audio_duration_tl_for_seg(seg: SegmentRecord) -> dict[str, Any] | None:
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in ambiguous_dup_sigs:
            return None
        if sig in verified_sigs:
            return _timeline_for_seg(seg)
        matched_sig = _resolve_cached_segment_sig_for_recovery(
            cached,
            seg,
            cached_sigs,
            ambiguous_dup_sigs,
            visible_sigs,
            cached_timeline_by_sig,
            cached_timeline_by_id,
            multi_sig_cached_ids,
            scope_id_counts,
            scope_id_sha_counts,
            stored_by_id=cached_by_id,
            fingerprint_cache=fingerprint_cache,
            src_csha_by_sig=scope_src_csha_by_sig,
            src_paths_by_sig=scope_src_paths_by_sig,
        )
        if matched_sig is None:
            return None
        cand = cached_timeline_by_sig.get(matched_sig)
        if cand is None and seg.segment_id not in multi_sig_cached_ids:
            cand = cached_timeline_by_id.get(seg.segment_id)
        if not isinstance(cand, dict) or bool(cand.get("duration_unknown")):
            return None
        dur_val = _finite_timestamp(cand.get("duration_seconds"))
        if dur_val is None or dur_val <= 0.0:
            return None
        if not (cand.get("source") == "asr" or cand.get("duration_source") == "audio"):
            return None
        if not seg.sha256:
            cached_csha = matched_sig[1] or _expected_audio_content_sha_for_sig(
                cached, cand, matched_sig, src_csha_by_sig=scope_src_csha_by_sig
            )
            sole_csha, has_conflict = _single_verified_audio_content_sha256(
                seg, fingerprint_cache=fingerprint_cache
            )
            if has_conflict:
                return None
            if sole_csha is not None:
                if not cached_csha or sole_csha != cached_csha:
                    return None
            elif not _can_reuse_evicted_hashless_phone_text_duration(
                cached,
                seg,
                matched_sig,
                cand,
                multi_sig_cached_ids,
                scope_src_paths_by_sig,
            ):
                return None
        return cand

    # Compute recoverable cached phone texts up front so visible timeline durations for merged
    # phone-text segments match `LocalAudioPipeline.transcribe_group`: use the current manifest's
    # positive duration whenever available, falling back to verified cached decoded audio duration
    # only when the manifest lacks `endedAt` (`seg.duration_seconds <= 0`).
    recovered_existing_texts = _extract_verified_cached_existing_texts(
        cached,
        group,
        scanned_dirs=scanned_dirs,
        incomplete_paths=incomplete_paths,
        fingerprint_cache=fingerprint_cache,
    )

    visible_offset_by_idx: list[float] = []
    visible_dur_by_idx: list[float] = []
    visible_offset_by_sig: dict[tuple[str, str, int], float] = {}
    visible_pos_by_sig: dict[tuple[str, str, int], int] = {}
    visible_pos_by_id: dict[str, int] = {}
    visible_id_counts_scope: dict[str, int] = {}
    for seg in group.segments:
        visible_id_counts_scope[seg.segment_id] = visible_id_counts_scope.get(seg.segment_id, 0) + 1
    offset_cursor = 0.0
    any_unknown_visible_dur = False
    seen_conflict_offset_slots: set[tuple[str, str, int]] = set()
    for idx_seg, seg in enumerate(group.segments):
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in conflict_seg_sigs:
            eff_dur = seg.duration_seconds
            visible_offset_by_idx.append(offset_cursor)
            visible_dur_by_idx.append(eff_dur)
            slot_key = _conflict_cursor_slot_key(seg)
            if slot_key not in seen_conflict_offset_slots:
                seen_conflict_offset_slots.add(slot_key)
                offset_cursor += eff_dur
            continue
        will_merge_phone_text = sig not in verified_sigs and bool(
            (seg.existing_transcript or "").strip() or recovered_existing_texts.get(sig, "").strip()
        )
        if will_merge_phone_text and seg.duration_seconds > 0:
            tl_entry = None
        else:
            tl_entry = _audio_duration_tl_for_seg(seg)
        eff_dur = _effective_segment_duration(seg, tl_entry)
        if (isinstance(tl_entry, dict) and bool(tl_entry.get("duration_unknown"))) or eff_dur <= 0:
            if idx_seg < len(group.segments) - 1:
                any_unknown_visible_dur = True
        visible_offset_by_idx.append(offset_cursor)
        visible_dur_by_idx.append(eff_dur)
        if sig not in dup_visible_sigs:
            visible_offset_by_sig[sig] = offset_cursor
            visible_pos_by_sig[sig] = idx_seg
        if visible_id_counts_scope.get(seg.segment_id, 0) == 1:
            visible_pos_by_id[seg.segment_id] = idx_seg
        offset_cursor += eff_dur

    verified_visible_segs = [s for s in group.segments if (s.segment_id, s.sha256, s.sequence) in verified_sigs]
    verified_sig_order = [(s.segment_id, s.sha256, s.sequence) for s in verified_visible_segs]
    verified_order_matches_cache = (
        cached_sig_order is not None
        and [sig for sig in cached_sig_order if sig in verified_sigs] == verified_sig_order
    )
    has_timeline_for_verified = bool(verified_visible_segs) and all(
        _cached_offset_for_seg(s) is not None for s in verified_visible_segs
    )
    verified_seqs = [s.sequence for s in verified_visible_segs]
    max_verified_seq = max(verified_seqs, default=-1)
    max_verified_idx = max(
        (idx for idx, s in enumerate(group.segments) if (s.segment_id, s.sha256, s.sequence) in verified_sigs),
        default=-1,
    )
    preceded_by_uncached = any(
        (idx <= max_verified_idx or (s.has_explicit_sequence and s.sequence <= max_verified_seq))
        for idx, s in enumerate(group.segments)
        if (s.segment_id, s.sha256, s.sequence) in uncached_visible_sigs
    )
    evicted_all_trailing = (
        bool(verified_visible_segs)
        and verified_order_matches_cache
        and not preceded_by_uncached
        and not any(sid in multi_sig_cached_ids for sid, _, _ in omitted_cached_sigs)
        and (
            not omitted_cached_ids
            or (
                bool(seq_by_id)
                and all(sid in seq_by_id for sid in cached_ids)
                and all(seq_by_id[eid] > max_verified_seq for eid in omitted_cached_ids)
            )
        )
    )
    timestamps_rebased = (
        (has_timeline_for_verified or evicted_all_trailing)
        and not has_uncertain_offsets
        and not any_unknown_visible_dur
    )

    def _tl_entry_is_verified(entry: dict[str, Any]) -> bool:
        raw_s = entry.get("segment_id")
        if not isinstance(raw_s, str):
            return False
        s_norm = raw_s.strip().lower()
        t_sha = entry.get("sha256")
        t_seq = entry.get("sequence")
        if isinstance(t_sha, str) and isinstance(t_seq, int):
            return (s_norm, t_sha.strip().lower(), t_seq) in verified_sigs
        if isinstance(t_sha, str):
            return (s_norm, t_sha.strip().lower()) in verified_id_sha
        return s_norm in verified_ids and s_norm not in multi_sig_cached_ids

    def _visible_pos_for_tl_entry(entry: dict[str, Any]) -> int | None:
        raw_s = entry.get("segment_id")
        if not isinstance(raw_s, str):
            return None
        s_norm = raw_s.strip().lower()
        t_sha = entry.get("sha256")
        t_seq = entry.get("sequence")
        if isinstance(t_sha, str) and isinstance(t_seq, int):
            return visible_pos_by_sig.get((s_norm, t_sha.strip().lower(), t_seq))
        if s_norm not in multi_sig_cached_ids:
            return visible_pos_by_id.get(s_norm)
        return None

    _, _, _, _, _, _, exact_slots_for_scope, unresolved_gap_ids_for_scope = _match_unnumbered_segments_to_gaps(
        group.segments
    )

    def _overlaps_preserve_order_and_adjacency(entries: list[dict[str, Any]]) -> bool:
        if len(entries) <= 1:
            return True
        bounded_entries: list[tuple[float, dict[str, Any]]] = []
        for e in entries:
            e_bounds = _timeline_entry_bounds(e)
            if e_bounds is None:
                return False
            bounded_entries.append((e_bounds[0], e))
        bounded_entries.sort(key=lambda t: t[0])
        positions: list[int] = []
        deltas: list[float] = []
        for e_start, e in bounded_entries:
            pos = _visible_pos_for_tl_entry(e)
            if pos is None:
                return False
            positions.append(pos)
            if has_timeline_for_verified:
                deltas.append(visible_offset_by_idx[pos] - e_start)
        if any(positions[i + 1] != positions[i] + 1 for i in range(len(positions) - 1)):
            return False
        if any(
            not _can_join_asr_clips(
                group.segments[positions[i]],
                group.segments[positions[i + 1]],
                exact_slots=exact_slots_for_scope,
                unresolved_gap_seg_ids=unresolved_gap_ids_for_scope,
            )
            for i in range(len(positions) - 1)
        ):
            return False
        if deltas and any(abs(d - deltas[0]) > 0.02 for d in deltas[1:]):
            return False
        return True

    def _verified_entries_cover_span(entries: list[dict[str, Any]], u_s: float, u_e: float) -> tuple[bool, bool]:
        """Return `(covered, has_unbounded)` verifying whether exact bounded playback intervals of
        `entries` cover the full `[u_s, u_e]` span without gaps (within 15ms rounding guard)."""
        if u_e < u_s:
            return False, False
        eps = 0.015
        intervals: list[tuple[float, float]] = []
        for e in entries:
            bounds = _timeline_entry_bounds(e)
            if bounds is None:
                return False, True
            intervals.append(bounds)
        if not intervals:
            return False, False
        intervals.sort(key=lambda iv: (iv[0], iv[1]))
        merged_lo, merged_hi = intervals[0]
        for lo, hi in intervals[1:]:
            if lo <= merged_hi + eps:
                if hi > merged_hi:
                    merged_hi = hi
            else:
                if u_s >= merged_lo - eps and u_e <= merged_hi + eps:
                    return True, False
                merged_lo, merged_hi = lo, hi
        return (u_s >= merged_lo - eps and u_e <= merged_hi + eps), False

    omitted_multi_sig_ids = {sid for sid, _, _ in omitted_cached_sigs if sid in multi_sig_cached_ids}
    omitted_id_sha = {(sid, sha) for sid, sha, _ in omitted_cached_sigs}
    omitted_id_seq = {(sid, seq) for sid, _, seq in omitted_cached_sigs}
    selection_changed = bool(
        omitted_cached_sigs or omitted_cached_ids or not order_matches or not asr_runs_match
    )
    need_boundary_index = bool(raw_timeline and selection_changed)
    timeline_interval_index = _TimelineIntervalIndex(raw_timeline) if need_boundary_index else None
    verified_seg_by_sig: dict[tuple[str, str, int], SegmentRecord] = {}
    verified_seg_by_id_sha: dict[tuple[str, str], SegmentRecord] = {}
    verified_seg_by_id_seq: dict[tuple[str, int], SegmentRecord] = {}
    verified_seg_by_id: dict[str, SegmentRecord] = {}
    for s in verified_visible_segs:
        verified_seg_by_sig.setdefault((s.segment_id, s.sha256, s.sequence), s)
        verified_seg_by_id_sha.setdefault((s.segment_id, s.sha256), s)
        verified_seg_by_id_seq.setdefault((s.segment_id, s.sequence), s)
        verified_seg_by_id.setdefault(s.segment_id, s)
    scoped_utterances: list[dict[str, Any]] = []
    omitted_boundary_count = 0
    omitted_ambiguous_count = 0
    has_unbounded_timeline_uncertainty = False
    speech_idx = -1
    for utt in cached.get("utterances") or []:
        if not isinstance(utt, dict):
            continue
        is_speech = str(utt.get("event") or "Speech") not in NON_SPEECH_EVENTS
        if is_speech:
            speech_idx += 1
        raw_sid = utt.get("segment_id")
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            omitted_ambiguous_count += 1
            continue
        sid = raw_sid.strip().lower()
        raw_sha = utt.get("segment_sha256")
        utt_sha = raw_sha.strip().lower() if isinstance(raw_sha, str) else None
        raw_seq = utt.get("segment_sequence")
        utt_seq = raw_seq if (isinstance(raw_seq, int) and not isinstance(raw_seq, bool)) else None
        if (raw_sha is not None and utt_sha is None) or (raw_seq is not None and utt_seq is None):
            omitted_ambiguous_count += 1
            continue
        u_start = _finite_timestamp(utt.get("start", 0.0))
        u_end = _finite_timestamp(utt["end"]) if "end" in utt else u_start
        if u_start is None or u_end is None or u_start < 0.0 or u_end < 0.0 or u_end < u_start:
            omitted_ambiguous_count += 1
            continue

        # Apply acoustic boundary-spanning checks BEFORE rejecting by owning segment so an ASR
        # utterance that starts in a visible segment and whose midpoint lands in an evicted segment
        # or across a split clip boundary is counted as omitted boundary speech. Phone-text
        # utterances (`source == "existing"`) strictly belong to their verified segment signature.
        is_existing_utt = utt.get("source") == "existing"
        if not is_existing_utt and selection_changed and timeline_interval_index is None:
            # When the visible clip selection, ordering, or ASR run boundaries changed relative to
            # the cached session and `timeline_segments` playback bounds are unavailable, we cannot
            # verify that an ASR utterance's full `[u_start, u_end]` span stays inside the selected
            # clips (midpoint tagging alone would leak cross-clip speech from unselected clips).
            claims_verified_turn = (
                (
                    (sid, utt_sha) in verified_id_sha
                    and (utt_seq is None or (sid, utt_sha, utt_seq) in verified_sigs)
                )
                if utt_sha is not None
                else (
                    (sid, utt_seq) in verified_id_seq
                    if utt_seq is not None
                    else (sid in verified_ids or sid in omitted_multi_sig_ids)
                )
            )
            if claims_verified_turn:
                omitted_ambiguous_count += 1
                has_unbounded_timeline_uncertainty = True
            continue
        if not is_existing_utt and timeline_interval_index is not None:
            overlapped_entries = timeline_interval_index.overlapping(u_start, u_end)
            if overlapped_entries:
                verified_overlaps = [e for e in overlapped_entries if _tl_entry_is_verified(e)]
                omitted_overlaps = [e for e in overlapped_entries if not _tl_entry_is_verified(e)]
                has_unbounded_omitted_overlap = any(
                    timeline_interval_index.is_unbounded(e) for e in omitted_overlaps
                )
                has_unbounded_verified_overlap = any(
                    timeline_interval_index.is_unbounded(e) for e in verified_overlaps
                )
                if verified_overlaps and omitted_overlaps:
                    if has_unbounded_omitted_overlap:
                        omitted_ambiguous_count += 1
                        has_unbounded_timeline_uncertainty = True
                    else:
                        omitted_boundary_count += 1
                    continue
                if len(verified_overlaps) > 1:
                    if has_unbounded_verified_overlap and (not order_matches or not asr_runs_match):
                        omitted_ambiguous_count += 1
                        has_unbounded_timeline_uncertainty = True
                        continue
                    if not _overlaps_preserve_order_and_adjacency(verified_overlaps):
                        # Utterance spanned segments whose relative playback order or adjacency changed.
                        omitted_boundary_count += 1
                        continue
                if not verified_overlaps:
                    if has_unbounded_omitted_overlap:
                        claims_verified = (
                            (
                                (sid, utt_sha) in verified_id_sha
                                and (utt_seq is None or (sid, utt_sha, utt_seq) in verified_sigs)
                            )
                            if utt_sha is not None
                            else (
                                (sid, utt_seq) in verified_id_seq
                                if utt_seq is not None
                                else (sid in verified_ids and sid not in omitted_multi_sig_ids)
                            )
                        )
                        if claims_verified:
                            omitted_ambiguous_count += 1
                            has_unbounded_timeline_uncertainty = True
                    continue
                # For subset/reordered/split exports, require verified visible ASR playback intervals to
                # cover the turn's FULL `[u_start, u_end]` span — midpoint tagging alone is not safe
                # when an omitted clip's row is missing from `timeline_segments`.
                verified_asr_overlaps = [e for e in verified_overlaps if e.get("source") != "existing"]
                span_covered, span_unbounded = _verified_entries_cover_span(verified_asr_overlaps, u_start, u_end)
                if not span_covered:
                    if span_unbounded:
                        omitted_ambiguous_count += 1
                        has_unbounded_timeline_uncertainty = True
                    else:
                        omitted_boundary_count += 1
                    continue
                if utt_sha is not None:
                    if (sid, utt_sha) not in verified_id_sha or (
                        utt_seq is not None and (sid, utt_sha, utt_seq) not in verified_sigs
                    ):
                        omitted_boundary_count += 1
                        continue
                elif utt_seq is not None and (sid, utt_seq) not in verified_id_seq:
                    omitted_boundary_count += 1
                    continue
                elif sid in omitted_multi_sig_ids:
                    omitted_ambiguous_count += 1
                    continue
                elif sid not in verified_ids:
                    v_entry = verified_overlaps[0]
                    sid = str(v_entry.get("segment_id") or "").strip().lower()
            else:
                # Turn `[u_start, u_end]` overlaps NO timeline entry at all: if it claims a verified
                # visible segment during a subset/reordered/split export, it lacks verified playback
                # coverage (e.g. falls entirely inside an omitted clip missing from `timeline_segments`).
                if utt_sha is not None:
                    if (sid, utt_sha) in verified_id_sha and (
                        utt_seq is None or (sid, utt_sha, utt_seq) in verified_sigs
                    ):
                        omitted_boundary_count += 1
                    continue
                elif utt_seq is not None:
                    if (sid, utt_seq) in verified_id_seq:
                        omitted_boundary_count += 1
                    continue
                elif sid in omitted_multi_sig_ids:
                    omitted_ambiguous_count += 1
                    continue
                elif sid in verified_ids:
                    omitted_boundary_count += 1
                    continue
                else:
                    continue
        else:
            if utt_sha is not None:
                if (sid, utt_sha) not in verified_id_sha or (
                    utt_seq is not None and (sid, utt_sha, utt_seq) not in verified_sigs
                ):
                    is_known_omitted_sig = (
                        (sid, utt_sha, utt_seq) in omitted_cached_sigs
                        if utt_seq is not None
                        else (sid, utt_sha) in omitted_id_sha
                    )
                    if not is_known_omitted_sig:
                        omitted_ambiguous_count += 1
                    continue
            elif utt_seq is not None:
                if (sid, utt_seq) not in verified_id_seq:
                    if (sid, utt_seq) not in omitted_id_seq:
                        omitted_ambiguous_count += 1
                    continue
            elif sid in omitted_multi_sig_ids:
                # Older cache without `segment_sha256` on utterances cannot distinguish the visible
                # copy from the omitted same-ID copy -> omit ambiguous turns instead of leaking them.
                omitted_ambiguous_count += 1
                continue
            elif sid not in verified_ids:
                continue

        item = dict(utt)
        if has_timeline_for_verified:
            if utt_sha is not None and utt_seq is not None:
                matched_seg = verified_seg_by_sig.get((sid, utt_sha, utt_seq))
            elif utt_sha is not None:
                matched_seg = verified_seg_by_id_sha.get((sid, utt_sha))
            elif utt_seq is not None:
                matched_seg = verified_seg_by_id_seq.get((sid, utt_seq))
            else:
                matched_seg = verified_seg_by_id.get(sid)
            if matched_seg is not None:
                c_off = _cached_offset_for_seg(matched_seg)
                v_off = visible_offset_by_sig.get((matched_seg.segment_id, matched_seg.sha256, matched_seg.sequence))
                if c_off is not None and v_off is not None:
                    delta = v_off - c_off
                    new_start = max(0.0, round(u_start + delta, 2))
                    new_end = max(new_start, round(u_end + delta, 2))
                    item["start"] = new_start
                    item["end"] = new_end
        if is_speech:
            item["_orig_speech_idx"] = speech_idx
        scoped_utterances.append(item)

    # Merge current on-device phone text — and signature-recoverable cached phone text when a
    # local sidecar is evicted, unreadable, or in an unselected sync root — onto the visible timeline
    # so phone transcripts remain readable even before `transcribe` refreshes the cache.
    merged_existing_ids: list[str] = []
    merged_existing_indices: set[int] = set()
    remaining_uncovered_ids: list[str] = []
    remaining_uncovered_count = 0
    seen_conflict_uncovered_slots: set[tuple[str, str, int]] = set()
    unique_visible_slots = 0
    for idx_seg, seg in enumerate(group.segments):
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        if sig in conflict_seg_sigs:
            slot_key = _conflict_cursor_slot_key(seg)
            if slot_key not in seen_conflict_uncovered_slots:
                seen_conflict_uncovered_slots.add(slot_key)
                unique_visible_slots += 1
                remaining_uncovered_count += 1
            if seg.segment_id not in remaining_uncovered_ids:
                remaining_uncovered_ids.append(seg.segment_id)
            continue
        unique_visible_slots += 1
        if sig in verified_sigs:
            continue
        txt = (seg.existing_transcript or "").strip() or recovered_existing_texts.get(sig, "").strip()
        if txt:
            v_start = visible_offset_by_idx[idx_seg]
            v_end = v_start + visible_dur_by_idx[idx_seg]
            scoped_utterances.append(
                {
                    "start": round(v_start, 2),
                    "end": round(v_end, 2),
                    "lang": None,
                    "event": "Speech",
                    "emotion": None,
                    "segment_id": seg.segment_id,
                    "segment_sha256": seg.sha256,
                    "segment_sequence": seg.sequence,
                    "source": "existing",
                    "speaker": None,
                    "text": txt,
                    "_visible_seg_idx": idx_seg,
                }
            )
            merged_existing_indices.add(idx_seg)
            if seg.segment_id not in merged_existing_ids:
                merged_existing_ids.append(seg.segment_id)
        else:
            remaining_uncovered_count += 1
            if seg.segment_id not in remaining_uncovered_ids:
                remaining_uncovered_ids.append(seg.segment_id)

    def _utt_visible_seg_pos(utt_item: dict[str, Any]) -> int:
        explicit_idx = utt_item.get("_visible_seg_idx")
        if isinstance(explicit_idx, int):
            return explicit_idx
        u_sid = str(utt_item.get("segment_id") or "").strip().lower()
        u_sha = utt_item.get("segment_sha256")
        u_seq = utt_item.get("segment_sequence")
        if isinstance(u_sha, str) and isinstance(u_seq, int) and not isinstance(u_seq, bool):
            pos = visible_pos_by_sig.get((u_sid, u_sha.strip().lower(), u_seq))
            if pos is not None:
                return pos
        pos = visible_pos_by_id.get(u_sid)
        return pos if pos is not None else len(group.segments)

    if merged_existing_indices or not order_matches:
        scoped_utterances.sort(
            key=lambda u: (
                _safe_timestamp_or_zero(u.get("start")),
                _utt_visible_seg_pos(u),
                _safe_timestamp_or_zero(u.get("end")),
            )
        )

    # Re-validate `sim_to_prev` AFTER final ordering and phone-text merging so reordered or
    # interleaved turns never retain acoustic similarity scores computed against a different predecessor.
    prev_speech_orig_idx: int | None = None
    for item in scoped_utterances:
        orig_s_idx = item.pop("_orig_speech_idx", None)
        item.pop("_visible_seg_idx", None)
        if str(item.get("event") or "Speech") in NON_SPEECH_EVENTS:
            continue
        if orig_s_idx is None:
            if "sim_to_prev" in item:
                item["sim_to_prev"] = None
            prev_speech_orig_idx = None
        else:
            if prev_speech_orig_idx is None or orig_s_idx != prev_speech_orig_idx + 1:
                if "sim_to_prev" in item:
                    item["sim_to_prev"] = None
            prev_speech_orig_idx = orig_s_idx

    all_visible_from_current_timeline = (not verified_visible_segs) and bool(merged_existing_indices) and not group_conflicts
    effective_uncertain_offsets = (
        (has_uncertain_offsets if verified_visible_segs else False)
        or any_unknown_visible_dur
        or has_unbounded_timeline_uncertainty
        or bool(group_conflicts)
    )
    timestamps_rebased = (
        (has_timeline_for_verified or evicted_all_trailing or all_visible_from_current_timeline)
        and not effective_uncertain_offsets
        and not group_conflicts
    )

    scoped = dict(cached)
    scoped["utterances"] = scoped_utterances
    _sync_scoped_aggregate_text(scoped, scoped_utterances)
    if all_visible_from_current_timeline and all(u.get("source") == "existing" for u in scoped_utterances):
        scoped["engine"] = "on-device-existing"
    scoped["scoped_to_visible_segments"] = True
    scoped["partial"] = bool(
        remaining_uncovered_ids
        or omitted_boundary_count
        or omitted_ambiguous_count
        or group_conflicts
        or visible_seq_gaps
    )
    if visible_seq_gaps:
        scoped["missing_sequence_gaps"] = visible_seq_gaps
    scoped["covered_visible_segment_count"] = max(0, unique_visible_slots - remaining_uncovered_count)
    scoped["uncovered_visible_segment_count"] = remaining_uncovered_count
    scoped["verified_visible_segments"] = sorted({s.segment_id for s in verified_visible_segs})
    if group_conflicts:
        scoped["conflicting_segments"] = sorted(conflict_seg_ids)
        scoped["conflict_details"] = group_conflicts
    if merged_existing_ids:
        scoped["merged_existing_visible_segments"] = sorted(merged_existing_ids)
    if omitted_cached_ids:
        scoped["omitted_cached_segments"] = omitted_cached_ids
    if missing_cached_ids:
        scoped["missing_cached_segments"] = missing_cached_ids
    if stale_cached_ids:
        scoped["stale_cached_segments"] = stale_cached_ids
    if remaining_uncovered_ids:
        scoped["uncached_visible_segments"] = sorted(remaining_uncovered_ids)
    if omitted_boundary_count:
        scoped["omitted_boundary_utterance_count"] = omitted_boundary_count
    if omitted_ambiguous_count:
        scoped["omitted_ambiguous_utterance_count"] = omitted_ambiguous_count
    if effective_uncertain_offsets:
        scoped["timeline_offsets_uncertain"] = True
    else:
        scoped.pop("timeline_offsets_uncertain", None)
    scoped["timestamps_rebased"] = timestamps_rebased

    # Filter and rebase timeline_segments into the same coordinate system as scoped utterances;
    # keep full-session provenance strictly in the on-disk cache and export only omission counts.
    if raw_timeline:
        scoped["original_timeline_segment_count"] = len(raw_timeline)
        omitted_tl_count = max(0, len(raw_timeline) - len(verified_visible_segs))
        if omitted_tl_count:
            scoped["omitted_timeline_segment_count"] = omitted_tl_count
        rebased_timeline: list[dict[str, Any]] = []
        for idx_seg, seg in enumerate(group.segments):
            sig = (seg.segment_id, seg.sha256, seg.sequence)
            if sig in verified_sigs:
                orig_entry = _timeline_for_seg(seg)
                if orig_entry is None:
                    continue
                new_entry = dict(orig_entry)
                new_entry["started_at_ms"] = seg.started_at_ms
                new_entry["ended_at_ms"] = seg.ended_at_ms
                if has_timeline_for_verified:
                    c_off = _cached_offset_for_seg(seg)
                    v_off = visible_offset_by_idx[idx_seg]
                    if c_off is not None:
                        delta = v_off - c_off
                        orig_bounds = _timeline_entry_bounds(orig_entry)
                        if orig_bounds is not None:
                            orig_s, orig_e = orig_bounds
                        else:
                            orig_s = _finite_timestamp(orig_entry.get("offset_start"))
                            if orig_s is None:
                                orig_s = c_off
                            orig_e = _finite_timestamp(orig_entry.get("offset_end"))
                            if orig_e is None:
                                entry_dur = _finite_timestamp(orig_entry.get("duration_seconds"))
                                fallback_dur = (
                                    entry_dur
                                    if (entry_dur is not None and entry_dur > 0)
                                    else visible_dur_by_idx[idx_seg]
                                )
                                orig_e = orig_s + max(0.0, fallback_dur)
                        new_s = max(0.0, round(orig_s + delta, 3))
                        new_e = max(new_s, round(orig_e + delta, 3))
                        new_entry["offset_start"] = new_s
                        new_entry["offset_end"] = new_e
                        new_entry["duration_seconds"] = round(new_e - new_s, 3)
                rebased_timeline.append(new_entry)
            elif idx_seg in merged_existing_indices:
                v_off = visible_offset_by_idx[idx_seg]
                v_dur = visible_dur_by_idx[idx_seg]
                merged_tl_item: dict[str, Any] = {
                    "segment_id": seg.segment_id,
                    "sha256": seg.sha256,
                    "sequence": seg.sequence,
                    "started_at_ms": seg.started_at_ms,
                    "ended_at_ms": seg.ended_at_ms,
                    "offset_start": round(v_off, 3),
                    "offset_end": round(v_off + v_dur, 3),
                    "duration_seconds": round(v_dur, 3),
                    "source": "existing",
                }
                if seg.duration_seconds > 0:
                    merged_tl_item["duration_source"] = "manifest"
                elif v_dur > 0:
                    merged_tl_item["duration_source"] = "audio"
                else:
                    merged_tl_item["duration_unknown"] = True
                rebased_timeline.append(merged_tl_item)
            else:
                dur_tl = _audio_duration_tl_for_seg(seg)
                v_dur = visible_dur_by_idx[idx_seg]
                if dur_tl is not None and v_dur > 0:
                    v_off = visible_offset_by_idx[idx_seg]
                    dur_only_item: dict[str, Any] = {
                        "segment_id": seg.segment_id,
                        "sha256": seg.sha256,
                        "sequence": seg.sequence,
                        "started_at_ms": seg.started_at_ms,
                        "ended_at_ms": seg.ended_at_ms,
                        "offset_start": round(v_off, 3),
                        "offset_end": round(v_off + v_dur, 3),
                        "duration_seconds": round(v_dur, 3),
                        "duration_source": "audio",
                        "source": "duration_only",
                    }
                    csha = dur_tl.get("audio_content_sha256")
                    if isinstance(csha, str) and csha.strip():
                        dur_only_item["audio_content_sha256"] = csha.strip().lower()
                    rebased_timeline.append(dur_only_item)
        scoped["timeline_segments"] = rebased_timeline

    _scope_acoustic_evidence(cached, scoped, scoped_utterances)
    _redact_scoped_export_provenance(scoped, group, scanned_dirs=scanned_dirs)

    return scoped, omitted_cached_ids, sorted(remaining_uncovered_ids), timestamps_rebased, omitted_boundary_count


def render_group_markdown(
    group: RecordingGroup,
    cached: dict[str, Any] | None,
    speaker_map: dict[str, str],
    *,
    scanned_dirs: list[str] | set[str] | frozenset[str] | None = None,
    cli_dirs: list[Path] | list[str] | None = None,
    incomplete_paths: list[str] | set[str] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
    duration_fallback_cached: dict[str, Any] | None = None,
    conflict_issues: list[dict[str, str]] | None = None,
) -> str:
    resolved_conflicts = _group_conflicting_segment_issues(group, conflict_issues)
    conflict_seg_sigs, conflict_seg_id_set = _conflicting_segment_sigs_and_ids(group, resolved_conflicts)
    conflict_seg_ids = sorted(conflict_seg_id_set)
    (
        scoped_cached,
        omitted_ids,
        uncached_visible_ids,
        timestamps_rebased,
        omitted_boundary_count,
    ) = _scope_cached_transcript_for_group(
        cached,
        group,
        scanned_dirs=scanned_dirs,
        incomplete_paths=incomplete_paths,
        fingerprint_cache=fingerprint_cache,
        conflict_issues=resolved_conflicts,
    )
    fallback_existing = (
        _build_existing_transcript_payload(group, conflict_issues=resolved_conflicts)
        if scoped_cached is None and (group.has_existing_transcript or resolved_conflicts)
        else None
    )
    if fallback_existing is not None:
        uncached_visible_ids = list(fallback_existing.get("uncached_visible_segments") or [])
        timestamps_rebased = bool(fallback_existing.get("timestamps_rebased", True))
    is_legacy_unverified = bool(scoped_cached and scoped_cached.get("legacy_unverified_coverage"))
    omitted_ambiguous_count = int(scoped_cached.get("omitted_ambiguous_utterance_count", 0)) if scoped_cached else 0
    uncertain_offsets = bool(
        (scoped_cached and scoped_cached.get("timeline_offsets_uncertain"))
        or (fallback_existing and fallback_existing.get("timeline_offsets_uncertain"))
    )
    visible_id_set = {s.segment_id for s in group.segments}
    missing_cached_ids = (
        list(scoped_cached.get("missing_cached_segments") or [])
        if isinstance(scoped_cached, dict) and "missing_cached_segments" in scoped_cached
        else [sid for sid in omitted_ids if sid not in visible_id_set]
    )
    stale_cached_ids = (
        list(scoped_cached.get("stale_cached_segments") or [])
        if isinstance(scoped_cached, dict) and "stale_cached_segments" in scoped_cached
        else [sid for sid in omitted_ids if sid in visible_id_set]
    )

    # Use the exact same effective duration basis for highlight markers as the scoped timeline
    # so markers stay aligned when a verified ASR segment lacked `endedAt` in its manifest.
    # Never fall back by ID alone when multiple visible or cached versions share the same ID.
    visible_id_counts: dict[str, int] = {}
    visible_sig_counts: dict[tuple[str, str, int], int] = {}
    for seg in group.segments:
        visible_id_counts[seg.segment_id] = visible_id_counts.get(seg.segment_id, 0) + 1
        sig = (seg.segment_id, seg.sha256, seg.sequence)
        visible_sig_counts[sig] = visible_sig_counts.get(sig, 0) + 1
    scoped_tl_by_sig: dict[tuple[str, str, int], dict[str, Any]] = {}
    scoped_tl_by_id: dict[str, dict[str, Any]] = {}
    timeline_source = scoped_cached if scoped_cached is not None else fallback_existing
    if timeline_source is None and duration_fallback_cached is not None:
        timeline_source = _build_verified_duration_timeline(
            duration_fallback_cached,
            group,
            fingerprint_cache=fingerprint_cache,
        )
    tl_list_md = (
        timeline_source.get("timeline_segments")
        if isinstance(timeline_source, dict) and isinstance(timeline_source.get("timeline_segments"), list)
        else (
            timeline_source.get("legacy_verified_timeline_segments")
            if isinstance(timeline_source, dict)
            and isinstance(timeline_source.get("legacy_verified_timeline_segments"), list)
            else None
        )
    )
    if tl_list_md is not None:
        tl_id_counts: dict[str, int] = {}
        tl_sig_counts: dict[tuple[str, str, int], int] = {}
        for item in tl_list_md:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                sid = item["segment_id"].strip().lower()
                tl_id_counts[sid] = tl_id_counts.get(sid, 0) + 1
                tl_sha = item.get("sha256")
                tl_seq = item.get("sequence")
                if isinstance(tl_sha, str) and isinstance(tl_seq, int):
                    sig_k = (sid, tl_sha.strip().lower(), tl_seq)
                    tl_sig_counts[sig_k] = tl_sig_counts.get(sig_k, 0) + 1
        for item in tl_list_md:
            if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                sid = item["segment_id"].strip().lower()
                tl_sha = item.get("sha256")
                tl_seq = item.get("sequence")
                if isinstance(tl_sha, str) and isinstance(tl_seq, int):
                    sig_k = (sid, tl_sha.strip().lower(), tl_seq)
                    if tl_sig_counts.get(sig_k, 0) == 1 and visible_sig_counts.get(sig_k, 0) == 1:
                        scoped_tl_by_sig[sig_k] = item
                if tl_id_counts.get(sid, 0) == 1 and visible_id_counts.get(sid, 0) == 1:
                    scoped_tl_by_id[sid] = item

    lines: list[str] = []
    start_str = format_timestamp(group.started_at_ms, group.timezone_id)
    effective_total_dur = _effective_group_duration_seconds(group, timeline_source)
    missing_seq_gaps = _detect_missing_sequence_gaps([group])
    lines.append(f"## {start_str} · {_format_offset(effective_total_dur)} (`{group.group_id[:8]}`)")
    lines.append(f"- Segments: {len(group.segments)} (`{group.segments[0].segment_id}` … `{group.segments[-1].segment_id}`)")
    if (
        omitted_ids
        or uncached_visible_ids
        or is_legacy_unverified
        or omitted_boundary_count
        or omitted_ambiguous_count
        or uncertain_offsets
        or missing_seq_gaps
    ):
        note_parts: list[str] = []
        if missing_seq_gaps:
            gap_info = missing_seq_gaps[0]
            gap_missing_count = int(gap_info.get("missing_count") or 0)
            confirmed_missing = gap_info.get("missing_sequences") or []
            unassigned_slots = gap_info.get("unassigned_sequences") or []
            conflicting_seq_segs = gap_info.get("conflicting_sequence_segments") or []
            conflicting_fn_seq_segs = gap_info.get("conflicting_filename_sequence_segments") or []
            duplicate_seq_slots = gap_info.get("duplicate_sequence_slots") or []
            if gap_missing_count > 0:
                if confirmed_missing:
                    gap_seq_str = f" (e.g. sequence {', '.join(str(s) for s in confirmed_missing[:5])})"
                elif unassigned_slots:
                    preview = ", ".join(str(s) for s in unassigned_slots[:5])
                    is_truncated = (
                        len(unassigned_slots) > 5
                        or bool(gap_info.get("unassigned_sequences_truncated"))
                        or int(gap_info.get("unassigned_candidate_count") or 0) > min(5, len(unassigned_slots))
                    )
                    if is_truncated:
                        gap_seq_str = f" (unidentified slot(s), e.g. sequence {preview}, …)"
                    else:
                        gap_seq_str = f" (unidentified slot(s) among sequence {preview})"
                else:
                    gap_seq_str = ""
                note_parts.append(
                    f"Missing sequence gap detected: {gap_missing_count} segment(s) absent from this session{gap_seq_str}; "
                    "timestamps below reflect visible-subset offsets of concatenated available clips rather than the unbroken full session"
                )
            if conflicting_seq_segs:
                sample_conflicts = ", ".join(
                    f"`{str(c.get('segment_id') or '')[:8]}` ({'/'.join(str(v) for v in (c.get('sequences') or []))})"
                    for c in conflicting_seq_segs[:3]
                    if isinstance(c, dict)
                )
                note_parts.append(
                    f"Conflicting explicit sequence numbers across deduplicated sync copies ({sample_conflicts}); "
                    "session continuity and ordering are unresolved until manifests agree"
                )
            if conflicting_fn_seq_segs:
                sample_fn_conflicts = ", ".join(
                    f"`{str(c.get('segment_id') or '')[:8]}` ({'/'.join(str(v) for v in (c.get('sequences') or []))})"
                    for c in conflicting_fn_seq_segs[:3]
                    if isinstance(c, dict)
                )
                note_parts.append(
                    f"Conflicting native filename sequence numbers across deduplicated sync copies ({sample_fn_conflicts}); "
                    "session continuity and ordering are unresolved until manifests or filenames agree"
                )
            if duplicate_seq_slots:
                sample_dups = ", ".join(
                    f"sequence {d.get('sequence')} ({int(d.get('segment_count') or len(d.get('segment_ids') or []))} clips)"
                    for d in duplicate_seq_slots[:3]
                    if isinstance(d, dict)
                )
                note_parts.append(
                    f"Duplicate sequence slot claimed by multiple distinct clips ({sample_dups}); "
                    "session continuity and ordering are unresolved until clip sequences are distinct"
                )
        if is_legacy_unverified:
            if uncached_visible_ids:
                note_parts.append(
                    f"Legacy cache lacks `source_segments` metadata; coverage of {len(uncached_visible_ids)} "
                    "visible segment(s) is unverified until refreshed via `transcribe`"
                )
            else:
                note_parts.append(
                    "Legacy cache lacks `source_segments` metadata; full-session coverage is unverified until refreshed via `transcribe`"
                )
        elif uncached_visible_ids:
            if scoped_cached is None and fallback_existing is not None:
                covered_count = int(
                    fallback_existing.get(
                        "covered_visible_segment_count",
                        sum(1 for s in group.segments if (s.existing_transcript or "").strip()),
                    )
                )
                uncovered_count = int(
                    fallback_existing.get(
                        "uncovered_visible_segment_count",
                        max(0, len(group.segments) - covered_count),
                    )
                )
                total_logical_visible = covered_count + uncovered_count
                note_parts.append(
                    f"Partial on-device transcript covering {covered_count}/{total_logical_visible} visible segment(s); "
                    f"{uncovered_count} visible segment(s) have no transcript yet (sync remaining audio and run `transcribe`)"
                )
            else:
                uncovered_count = (
                    int(scoped_cached["uncovered_visible_segment_count"])
                    if isinstance(scoped_cached, dict) and isinstance(scoped_cached.get("uncovered_visible_segment_count"), int)
                    else len(uncached_visible_ids)
                )
                covered_count = (
                    int(scoped_cached["covered_visible_segment_count"])
                    if isinstance(scoped_cached, dict) and isinstance(scoped_cached.get("covered_visible_segment_count"), int)
                    else max(0, len(group.segments) - uncovered_count)
                )
                total_logical_visible = covered_count + uncovered_count
                note_parts.append(
                    f"Partial cached transcript covering {covered_count}/{total_logical_visible} visible segment(s); "
                    f"{uncovered_count} visible segment(s) are not yet cached (sync remaining audio and run `transcribe`)"
                )
        if missing_cached_ids:
            note_parts.append(
                f"{len(missing_cached_ids)} additional cached segment(s) are outside the current local selection or cloud-only (full cache preserved on disk)"
            )
        if stale_cached_ids:
            note_parts.append(
                f"{len(stale_cached_ids)} cached segment(s) are stale relative to current local files (metadata or phone text changed; rerun `transcribe` to refresh)"
            )
        if omitted_boundary_count:
            note_parts.append(
                f"{omitted_boundary_count} boundary-spanning utterance(s) crossing in-scope and out-of-scope segments were omitted"
            )
        if omitted_ambiguous_count:
            note_parts.append(
                f"{omitted_ambiguous_count} ambiguously attributed utterance(s) from duplicate segment versions were omitted"
            )
        if timestamps_rebased:
            if not is_legacy_unverified:
                note_parts.append("timestamps aligned to visible segments")
        elif is_legacy_unverified:
            if scoped_cached and scoped_cached.get("mixed_timestamp_bases"):
                note_parts.append(
                    "legacy cached turns retain original full-session timestamps while newly merged phone-text turns use visible-subset offsets (ordered by segment sequence)"
                )
            else:
                note_parts.append(
                    "legacy cache lacks segment offsets, so utterance timestamps remain on the original full-session timeline"
                )
        else:
            note_parts.append(
                "segment duration or offset alignment is uncertain (one or more segments lacked duration metadata)"
            )
        lines.append(f"- Scope Note: {'; '.join(note_parts)}.")
    if conflict_seg_ids:
        sample_cids = ", ".join(f"`{cid[:8]}`" for cid in conflict_seg_ids[:5])
        lines.append(
            f"- Sync Conflict: conflicting sync copies detected for segment(s) {sample_cids}; "
            "conflicting turns were omitted from the timeline. Select a single `--dir` or resolve the conflicting files."
        )

    loc = next(
        (s.location for s in group.segments if (s.segment_id, s.sha256, s.sequence) not in conflict_seg_sigs and s.location),
        None,
    )
    if loc:
        lat, lon = loc.get("latitude"), loc.get("longitude")
        acc = loc.get("horizontalAccuracy")
        if lat is not None and lon is not None:
            acc_text = f" (±{round(float(acc))}m)" if isinstance(acc, (int, float)) else ""
            lines.append(f"- Location: {float(lat):.5f}, {float(lon):.5f}{acc_text}")

    bio = summarize_group_biometrics(group, exclude_segment_sigs=conflict_seg_sigs)
    if bio:
        parts = []
        if bio["heart_rate_avg"] is not None:
            parts.append(f"HR avg {bio['heart_rate_avg']} bpm (min {bio['heart_rate_min']} / max {bio['heart_rate_max']})")
        if bio["resting_baseline_bpm"] is not None and bio["delta_bpm"] is not None:
            sign = "+" if bio["delta_bpm"] >= 0 else ""
            parts.append(f"14d baseline {bio['resting_baseline_bpm']} ({sign}{bio['delta_bpm']} bpm)")
        if bio["arousal_score_peak"] is not None:
            states = "/".join(bio["arousal_states"]) or "unknown"
            parts.append(f"arousal peak {bio['arousal_score_peak']}/100 ({states})")
        if bio["activity_contexts"]:
            parts.append(f"activity: {', '.join(bio['activity_contexts'])}")
        lines.append(f"- Biometrics: {' · '.join(parts)}")

    # Highlight markers (cumulative offset inside group matching the scoped timeline basis)
    marker_lines: list[str] = []
    offset_cursor = 0.0
    seen_conflict_marker_slots: set[tuple[str, str, int]] = set()
    for seg in group.segments:
        if (seg.segment_id, seg.sha256, seg.sequence) in conflict_seg_sigs:
            slot_key = _conflict_cursor_slot_key(seg)
            if slot_key not in seen_conflict_marker_slots:
                seen_conflict_marker_slots.add(slot_key)
                offset_cursor += seg.duration_seconds
            continue
        tl_entry = scoped_tl_by_sig.get((seg.segment_id, seg.sha256, seg.sequence))
        if tl_entry is None and visible_id_counts.get(seg.segment_id, 0) == 1:
            tl_entry = scoped_tl_by_id.get(seg.segment_id)
        for m in seg.markers:
            off = float(m.get("offsetSeconds", 0.0)) + offset_cursor
            marker_lines.append(f"  - ★ `{_format_offset(off)}` (segment `{seg.segment_id[:8]}`)")
        offset_cursor += _effective_segment_duration(seg, tl_entry)
    if marker_lines:
        lines.append("- Highlight Markers:")
        lines.extend(marker_lines)

    # Voiceprint cluster summary for LLM dual-factor verification
    effective_map = dict(speaker_map)
    if scoped_cached and isinstance(scoped_cached.get("speakers"), dict) and scoped_cached["speakers"]:
        lines.append("- Acoustic Voiceprint Clusters (verify jointly with dialogue context):")
        for label, info in scoped_cached["speakers"].items():
            sug = info.get("suggested_name")
            if sug and label not in effective_map:
                effective_map[label] = sug
            match_str = ""
            if info.get("voiceprint_matches"):
                top = info["voiceprint_matches"][0]
                match_str = f", voiceprint match `{top['name']}` ({top['similarity']:+.3f})"
            spk_dur = _finite_timestamp(info.get("duration_seconds"))
            spk_dur_disp = round(spk_dur, 1) if spk_dur is not None and spk_dur >= 0.0 else 0
            lines.append(
                f"  - `{label}`: {info.get('utterance_count', 0)} turns / {spk_dur_disp}s{match_str}"
            )

    lines.append("")
    if scoped_cached and scoped_cached.get("utterances"):
        langs = ", ".join(scoped_cached.get("languages") or [])
        meta = f"engine={scoped_cached.get('engine')}"
        if langs:
            meta += f", languages={langs}"
        if scoped_cached.get("speaker_count"):
            meta += f", acoustic_speakers={scoped_cached['speaker_count']}"
        if scoped_cached.get("partial") or uncached_visible_ids or missing_seq_gaps:
            meta += ", partial"
        lines.append(f"### Transcript ({meta})")
        mixed_bases = bool(scoped_cached.get("mixed_timestamp_bases"))
        for utt in scoped_cached["utterances"]:
            ts = _format_offset(_safe_timestamp_or_zero(utt.get("start")))
            if mixed_bases:
                basis = utt.get("timestamp_basis")
                if basis == "visible_subset":
                    ts = f"{ts} visible"
                elif basis == "legacy_full_session":
                    ts = f"{ts} legacy"
            event = str(utt.get("event") or "Speech")
            if event in NON_SPEECH_EVENTS:
                lines.append(f"[{ts}] _[{event}]_ {utt['text']}")
                continue
            raw_spk = utt.get("speaker")
            spk = effective_map.get(raw_spk, raw_spk) if raw_spk else None
            prefix = f"[{ts}] **{spk}**: " if spk else f"[{ts}] "
            lines.append(f"{prefix}{utt['text']}")
    elif scoped_cached is not None and (omitted_ids or omitted_boundary_count or omitted_ambiguous_count):
        total_omitted_turns = omitted_boundary_count + omitted_ambiguous_count
        if omitted_ids:
            preserved_parts: list[str] = []
            if missing_cached_ids:
                preserved_parts.append(f"{len(missing_cached_ids)} other segment(s) outside this selection")
            if stale_cached_ids:
                preserved_parts.append(f"{len(stale_cached_ids)} stale segment(s)")
            if not preserved_parts:
                preserved_parts.append(f"{len(omitted_ids)} omitted segment(s)")
            preserved_desc = " and ".join(preserved_parts)
            if (
                uncached_visible_ids
                or is_legacy_unverified
                or omitted_boundary_count
                or omitted_ambiguous_count
                or conflict_seg_sigs
                or stale_cached_ids
            ):
                extra_omitted = f" ({total_omitted_turns} turn(s) omitted)" if total_omitted_turns else ""
                lines.append(
                    f"_No cached turns were verified for the currently visible segment(s){extra_omitted}; "
                    f"cached transcript covering {preserved_desc} is preserved on disk._"
                )
            else:
                lines.append(
                    f"_No cached speech in the currently visible segment(s); cached transcript covering {preserved_desc} "
                    "is preserved on disk._"
                )
        else:
            raw_hint_dirs = (
                list(cli_dirs)
                if cli_dirs
                else (
                    sorted(str(d) for d in scanned_dirs)
                    if isinstance(scanned_dirs, (set, frozenset))
                    else (list(scanned_dirs) if scanned_dirs else [])
                )
            )
            dir_flags = (
                "".join(f" --dir {shlex.quote(str(d))}" for d in raw_hint_dirs)
                if raw_hint_dirs
                else " --dir <DIR>"
            )
            lines.append(
                f"_Cached transcript exists on disk and is preserved untouched, but none of its {total_omitted_turns} "
                f"turn(s) could be verified for export against the currently visible playback timeline—additional or "
                f"trailing segments from the original recording may be missing from the selected directory or date scope. "
                f"Ask the user to restore or confirm the complete original recording set first (running "
                f"`python3 scripts/rfa_context.py check{dir_flags}` and `python3 scripts/rfa_context.py list{dir_flags}` "
                f"checks only the currently visible subset and cannot prove no trailing segments are missing); do not "
                f"force a rebuild on an unverified subset or the preserved transcript and embeddings will be lost._"
            )
    elif (
        scoped_cached is not None
        and not is_legacy_unverified
        and not uncached_visible_ids
        and not conflict_seg_sigs
        and omitted_boundary_count == 0
        and omitted_ambiguous_count == 0
    ):
        meta = f"engine={scoped_cached.get('engine')}"
        if scoped_cached.get("partial") or missing_seq_gaps:
            meta += ", partial"
        lines.append(f"### Transcript ({meta})")
        lines.append("_Transcribed — no speech detected in this recording._")
    elif fallback_existing is not None and fallback_existing.get("utterances"):
        existing_meta = "existing, partial" if (fallback_existing.get("partial") or missing_seq_gaps) else "existing"
        lines.append(f"### Transcript ({existing_meta})")
        for utt in fallback_existing["utterances"]:
            lines.append(f"[{_format_offset(float(utt.get('start', 0.0)))}] {utt['text']}")
    elif conflict_seg_ids:
        sample_cids = ", ".join(f"`{cid[:8]}`" for cid in conflict_seg_ids[:5])
        lines.append(
            f"_Transcript omitted due to conflicting sync copies for segment(s) {sample_cids}; "
            "select a single `--dir` or resolve the conflicting files._"
        )
    else:
        lines.append("_No transcript yet. Run `python3 scripts/rfa_context.py transcribe --dir <DIR>`._")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI Commands
# ---------------------------------------------------------------------------


def _parse_dirs(raw_dirs: list[str] | None) -> list[Path]:
    if not raw_dirs:
        native_ok, native_perm_err = _safe_is_dir(DEFAULT_ICLOUD_DRIVE_DIR)
        if native_ok or native_perm_err is not None:
            # Preserve permission errors on the default iCloud Drive folder so `check` reports
            # access denial cleanly rather than crashing or silently switching folders.
            return [DEFAULT_ICLOUD_DRIVE_DIR]
        # Fallback to the legacy inbox is ONLY for an absent native folder; if the native
        # `Recordings` entry OR any ancestor component (e.g. `Documents`) is a broken symlink,
        # regular file, or inaccessible, keep it selected so `check` reports an explicit
        # reconnect diagnostic instead of silently switching to another library.
        if _inspect_broken_path_component(DEFAULT_ICLOUD_DRIVE_DIR) is not None:
            return [DEFAULT_ICLOUD_DRIVE_DIR]
        # Detect an evicted `.Recordings.icloud` OR evicted ancestor directory placeholder (e.g.
        # `.Documents.icloud` or dataless `Documents`) before falling back to the legacy inbox so
        # `check` reports a pending native download instead of switching libraries silently.
        if _inspect_evicted_ancestor_stub(DEFAULT_ICLOUD_DRIVE_DIR) is not None:
            return [DEFAULT_ICLOUD_DRIVE_DIR]
        legacy_ok, legacy_perm_err = _safe_is_dir(DEFAULT_LEGACY_INBOX_DIR)
        if legacy_ok or legacy_perm_err is not None:
            return [DEFAULT_LEGACY_INBOX_DIR]
        return [DEFAULT_ICLOUD_DRIVE_DIR]
    return [Path(d).expanduser() for d in raw_dirs]


def _is_complete_cached_transcript(
    cached: dict[str, Any] | None,
    group: RecordingGroup | None = None,
    *,
    include_existing: bool = False,
    scanned_dirs: list[str] | None = None,
    incomplete_paths: list[str] | set[str] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
    conflict_issues: list[dict[str, str]] | None = None,
) -> bool:
    """Strict completeness check deciding whether `transcribe` can skip and `check` can count full coverage."""
    if not isinstance(cached, dict) or bool(cached.get("incomplete")):
        return False
    utts = cached.get("utterances")
    if not isinstance(utts, list) or not all(_has_valid_utterance_interval(u) for u in utts):
        return False
    if group is not None:
        if _group_conflicting_segment_issues(group, conflict_issues):
            return False
        if "source_segments" not in cached:
            return False
        if fingerprint_cache is None:
            fingerprint_cache = {}
        verified_sigs = _verified_cached_segment_signatures(
            cached,
            group,
            include_existing=include_existing,
            scanned_dirs=scanned_dirs,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fingerprint_cache,
        )
        if verified_sigs is None:
            return False
        visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in group.segments}
        if not (bool(visible_sigs) and visible_sigs.issubset(verified_sigs)):
            return False
        visible_sig_order = [(s.segment_id, s.sha256, s.sequence) for s in group.segments]
        cached_sig_order = _ordered_signature_list(cached.get("source_segments"))
        if cached_sig_order is not None:
            cached_visible_order = [sig for sig in cached_sig_order if sig in visible_sigs]
            if cached_visible_order != visible_sig_order:
                return False
        stored_sigs_chk = _signature_tuples(cached.get("source_segments")) or set()
        tl_by_sig_chk, tl_by_id_chk, multi_sig_chk = _timeline_index(cached, stored_sigs_chk)
        if not _asr_run_boundaries_match_cache(
            cached, group, stored_sigs_chk, tl_by_sig_chk, tl_by_id_chk, multi_sig_chk
        ):
            return False
        # Assess boundary/ambiguous omissions against the cache as it will be exported AFTER
        # applying any requested `--include-existing` ASR override promotion.
        effective_cached = cached
        if include_existing and not bool(cached.get("include_existing", False)):
            stored_sigs = _signature_tuples(cached.get("source_segments")) or set()
            effective_cached = dict(cached)
            if stored_sigs and stored_sigs.issubset(visible_sigs):
                effective_cached["include_existing"] = True
            else:
                prior_overrides = _signature_tuples(cached.get("asr_override_signatures")) or set()
                merged_overrides = sorted(prior_overrides | visible_sigs)
                effective_cached["asr_override_signatures"] = [
                    {"segment_id": sid, "sha256": sha, "sequence": seq}
                    for sid, sha, seq in merged_overrides
                ]
        scoped, _, _, _, boundary_cnt = _scope_cached_transcript_for_group(
            effective_cached,
            group,
            scanned_dirs=scanned_dirs,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fingerprint_cache,
            coverage_probe_only=True,
        )
        if boundary_cnt > 0:
            return False
        if isinstance(scoped, dict) and int(scoped.get("omitted_ambiguous_utterance_count", 0)) > 0:
            return False
        return True
    if include_existing:
        if cached.get("reused_existing_segments"):
            return False
        if any(
            isinstance(u, dict) and u.get("source") == "existing"
            for u in (cached.get("utterances") or [])
        ):
            return False
    return True


def _is_readable_cached_transcript(
    cached: dict[str, Any] | None,
    group: RecordingGroup | None = None,
    *,
    scanned_dirs: list[str] | None = None,
    incomplete_paths: list[str] | set[str] | None = None,
    fingerprint_cache: dict[tuple[str, str], str | None] | None = None,
) -> bool:
    """Read/export check: keeps legacy caches, verified partial caches, and recoverable phone text readable."""
    if not isinstance(cached, dict) or bool(cached.get("incomplete")):
        return False
    utts = cached.get("utterances")
    if not isinstance(utts, list) or not all(isinstance(u, dict) for u in utts):
        return False
    if group is not None and "source_segments" in cached:
        if fingerprint_cache is None:
            fingerprint_cache = {}
        verified_sigs = _verified_cached_segment_signatures(
            cached,
            group,
            include_existing=False,
            scanned_dirs=scanned_dirs,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fingerprint_cache,
        )
        if verified_sigs:
            return True
        return bool(
            _extract_verified_cached_existing_texts(
                cached,
                group,
                scanned_dirs=scanned_dirs,
                incomplete_paths=incomplete_paths,
                fingerprint_cache=fingerprint_cache,
            )
        )
    return True


def _download_guidance_for_dirs(dirs: list[Path], stub_samples: list[str], stub_count: int) -> str:
    if stub_samples:
        icloud_stubs = [s for s in stub_samples if _is_icloud_drive_path(s)]
        non_icloud_stubs = [s for s in stub_samples if not _is_icloud_drive_path(s)]
        if icloud_stubs and not non_icloud_stubs:
            return (
                f"Detected {stub_count} cloud-only placeholder/dataless file(s) not yet downloaded to this Mac. "
                "Open Finder -> iCloud Drive -> Record for Agent to download them (or run `brctl download '<path>'`), "
                "then rerun `check`."
            )
        if icloud_stubs and non_icloud_stubs:
            return (
                f"Detected {stub_count} cloud-only placeholder/dataless file(s) across multiple sync folders "
                "(including iCloud Drive and another cloud-synced folder) not yet materialized locally. "
                "Open each affected folder in Finder and make the files available offline / Download Now "
                "(for iCloud Drive items you can also run `brctl download '<path>'`), then rerun `check`."
            )
        affected_roots: list[str] = []
        for d in dirs:
            if _is_icloud_drive_path(d):
                continue
            d_str = str(d)
            d_prefix = d_str.rstrip(os.sep) + os.sep
            try:
                d_res = str(d.resolve())
            except (OSError, RuntimeError):
                d_res = d_str
            d_res_prefix = d_res.rstrip(os.sep) + os.sep
            if any(
                s == d_str or s.startswith(d_prefix) or s == d_res or s.startswith(d_res_prefix)
                for s in non_icloud_stubs
            ):
                affected_roots.append(d_str)
        if not affected_roots:
            affected_roots = [str(d) for d in dirs if not _is_icloud_drive_path(d)]
        target_label = ", ".join(affected_roots) if affected_roots else "the affected sync folder"
        return (
            f"Detected {stub_count} cloud-only dataless file(s) in {target_label} not yet materialized locally. "
            "Open that folder in Finder and make the files available offline (Download Now), then rerun `check`."
        )
    uses_icloud = any(_is_icloud_drive_path(p) for p in dirs)
    if uses_icloud:
        return (
            f"Detected {stub_count} cloud-only placeholder/dataless file(s) not yet downloaded to this Mac. "
            "Open Finder -> iCloud Drive -> Record for Agent to download them (or run `brctl download '<path>'`), "
            "then rerun `check`."
        )
    target_label = ", ".join(str(d) for d in dirs) if dirs else "the selected sync folder"
    return (
        f"Detected {stub_count} cloud-only dataless file(s) in {target_label} not yet materialized locally. "
        "Open that folder in Finder and make the files available offline (Download Now), then rerun `check`."
    )


def _has_missing_eligible_speech_embedding(
    utts_list: list[Any],
    embs_list: list[Any],
    *,
    indices: Iterable[int] | None = None,
    exclude_indices: set[int] | None = None,
) -> bool:
    """Return True if any non-existing, embedding-eligible Speech utterance lacks a valid finite
    speaker vector of uniform dimension in `embs_list`."""
    dim_seen = 0
    norm_cache: dict[int, bool] = {}
    np_mod = None
    if any(e is not None for e in embs_list):
        import numpy as np_mod
    for idx_u, e_val in enumerate(embs_list):
        if e_val is None or np_mod is None:
            norm_cache[idx_u] = False
            continue
        arr16 = np_mod.asarray(e_val, dtype=np_mod.float16)
        if arr16.ndim != 1 or arr16.size == 0 or _l2_normalize(arr16) is None:
            norm_cache[idx_u] = False
            continue
        if dim_seen == 0:
            dim_seen = int(arr16.size)
        norm_cache[idx_u] = int(arr16.size) == dim_seen
    iter_indices = range(len(utts_list)) if indices is None else indices
    for idx_u in iter_indices:
        if exclude_indices and idx_u in exclude_indices:
            continue
        if idx_u < 0 or idx_u >= len(utts_list):
            continue
        u_it = utts_list[idx_u]
        if not isinstance(u_it, dict):
            continue
        if u_it.get("source") == "existing":
            continue
        if str(u_it.get("event") or "Speech") in NON_SPEECH_EVENTS:
            continue
        explicit_elig = u_it.get("embedding_eligible")
        if isinstance(explicit_elig, bool):
            if not explicit_elig:
                continue
        else:
            dur_u = _safe_timestamp_or_zero(u_it.get("end")) - _safe_timestamp_or_zero(u_it.get("start"))
            if dur_u < 0.4:
                continue
        if not norm_cache.get(idx_u, False):
            return True
    return False


def _encoded_cache_stem_could_match_prefix(stem: str, target_lower: str) -> bool:
    """Return True if an encoded `_gid-...` cache stem cannot be ruled out as belonging to a
    group ID whose lowercased value starts with `target_lower` (zero false negatives across all
    of Unicode, including `İ` -> `i\\u0307` and `K` -> `k`)."""
    if not stem.startswith("_gid-"):
        return False
    if not target_lower.isascii():
        return True
    # Only two non-ASCII Unicode code points lowercase to ASCII `[a-z0-9_-]`:
    # `U+212A` (`K` -> `k`) and `U+0130` (`İ` -> `i\u0307`, whose leading `i` can match a
    # target ending in `i`). Restrict the mandatory prefix to the portion before any `k`
    # (and drop a trailing `i`) so we never skip a matching `_gid-` file.
    safe_target = target_lower
    k_idx = safe_target.find("k")
    if k_idx >= 0:
        safe_target = safe_target[:k_idx]
    elif safe_target.endswith("i"):
        safe_target = safe_target[:-1]
    body = stem[5:]
    t_trimmed = re.sub(r"[^a-z0-9_-]+", "_", safe_target).strip("_-")
    if re.fullmatch(r"[0-9a-f]{24}", body):
        return t_trimmed == ""
    m = re.fullmatch(r"(.+)-([0-9a-f]{24})", body)
    if not m:
        return True
    if not t_trimmed:
        return True
    stem_slug = m.group(1).lower()
    return stem_slug.startswith(t_trimmed[:32])


def _find_cached_group_ids_with_unreadable(cache_dir: Path, prefix: str) -> tuple[list[str], set[str]]:
    """Return `(matches, unreadable_match_keys)` where `matches` contains either the exact cached
    group ID or all prefix-matching cached group IDs (including unreadable/malformed prefix
    candidates whose ownership cannot be proven unrelated, so ambiguity blocks prefix selection)."""
    if not cache_dir.is_dir():
        return [], set()
    raw = prefix.strip()
    target = raw.lower()
    if not target:
        return [], set()
    candidates = (target, raw) if raw != target else (target,)
    for candidate in candidates:
        stem = _cache_stem_for_group_id(candidate)
        cand_path = cache_dir / f"{stem}.json"
        cand_is_file, cand_err = _safe_is_file(cand_path)
        cand_present = cand_is_file or cand_err is not None
        if not cand_present:
            try:
                os.lstat(cand_path)
                cand_present = True
            except FileNotFoundError:
                cand_present = False
            except OSError:
                cand_present = True
        if cand_present:
            if not cand_is_file or cand_err is not None:
                # Exact canonical target exists on disk but is unreadable or non-file;
                # stop immediately instead of falling back to prefix matching another group.
                return [], set()
            try:
                data = json.loads(cand_path.read_text(encoding="utf-8"))
            except Exception:
                return [], set()
            if isinstance(data, dict):
                if stem.startswith("_gid-"):
                    stored_gid = data.get("group_id")
                    if (
                        isinstance(stored_gid, str)
                        and stored_gid.strip().lower() == candidate.lower()
                        and _cache_stem_for_group_id(stored_gid) == stem
                        and _is_owned_transcript_cache_dict(data, stored_gid, for_overwrite=False)
                    ):
                        return [stored_gid], set()
                elif _is_owned_transcript_cache_dict(data, candidate, for_overwrite=False):
                    stored_gid = data.get("group_id")
                    return [stored_gid if isinstance(stored_gid, str) and stored_gid.strip() else candidate], set()
            # Readable valid JSON proven to be an unrelated non-RFA file: ignore it cleanly.
        if stem != candidate:
            legacy_path = _legacy_single_component_cache_path(cache_dir, candidate, ".json")
            if legacy_path is not None:
                leg_status = _legacy_cache_ownership_status(cache_dir, candidate, for_deletion=False)
                if leg_status == "owned":
                    try:
                        data = json.loads(legacy_path.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and isinstance(data.get("group_id"), str):
                            return [data["group_id"]], set()
                    except Exception:
                        return [], set()
                    return [candidate], set()
                if leg_status in ("malformed", "unreadable"):
                    return [], set()
    matches: list[str] = []
    seen_matches: set[str] = set()
    unreadable_matches: set[str] = set()
    for p in sorted(cache_dir.iterdir()):
        if p.suffix != ".json" or p.name.startswith("."):
            continue
        if p.stem.startswith("_gid-"):
            if not _encoded_cache_stem_could_match_prefix(p.stem, target):
                continue
            p_is_file, p_err = _safe_is_file(p)
            if not p_is_file or p_err is not None:
                key_l = p.stem.lower()
                if key_l not in seen_matches:
                    seen_matches.add(key_l)
                    matches.append(p.stem)
                    unreadable_matches.add(key_l)
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                # An unreadable or malformed encoded `_gid-` cache whose slug could match `target`
                # MUST stay in `matches` so prefix selection refuses to silently target another group.
                key_l = p.stem.lower()
                if key_l not in seen_matches:
                    seen_matches.add(key_l)
                    matches.append(p.stem)
                    unreadable_matches.add(key_l)
                continue
            stored_gid = data.get("group_id") if isinstance(data, dict) else None
            if (
                isinstance(stored_gid, str)
                and _cache_stem_for_group_id(stored_gid) == p.stem
                and stored_gid.lower().startswith(target)
                and _is_owned_transcript_cache_dict(data, stored_gid, for_overwrite=False)
            ):
                if stored_gid.lower() not in seen_matches:
                    seen_matches.add(stored_gid.lower())
                    matches.append(stored_gid)
        elif p.stem.lower().startswith(target):
            p_is_file, p_err = _safe_is_file(p)
            if not p_is_file or p_err is not None:
                key_l = p.stem.lower()
                if key_l not in seen_matches:
                    seen_matches.add(key_l)
                    matches.append(p.stem)
                    unreadable_matches.add(key_l)
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                # A prefix-matching JSON whose ownership cannot be read or parsed MUST remain in
                # the candidate list to block ambiguous prefix selection of another healthy group.
                key_l = p.stem.lower()
                if key_l not in seen_matches:
                    seen_matches.add(key_l)
                    matches.append(p.stem)
                    unreadable_matches.add(key_l)
                continue
            if not isinstance(data, dict) or not _is_owned_transcript_cache_dict(data, p.stem, for_overwrite=False):
                continue
            stored_gid = data.get("group_id")
            matched_id = stored_gid if isinstance(stored_gid, str) and stored_gid.strip() else p.stem
            if matched_id.lower() not in seen_matches:
                seen_matches.add(matched_id.lower())
                matches.append(matched_id)
    return matches, unreadable_matches


def _find_cached_group_ids(cache_dir: Path, prefix: str) -> list[str]:
    """Return exact cached group ID (as a 1-element list) if present, else all cached group IDs
    matching `prefix` (preserving ambiguity when > 1 cached groups share `prefix`, including
    unreadable or malformed prefix-matching cache candidates)."""
    matches, _ = _find_cached_group_ids_with_unreadable(cache_dir, prefix)
    return matches


def _resolve_cached_group_id(cache_dir: Path, prefix: str) -> str | None:
    matches, unreadable = _find_cached_group_ids_with_unreadable(cache_dir, prefix)
    if len(matches) != 1 or matches[0].lower() in unreadable:
        return None
    return matches[0]


_NATIVE_FILENAME_SEQ_RE = re.compile(r"^(?:\d{2}-\d{2}-\d{2}|\d{6})_(\d+)_[0-9a-f]{6,}$", re.IGNORECASE)


def _native_recording_stem(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".manifest.json"):
        return name[:-14]
    return path.stem


def _filename_hint_sequences(seg: SegmentRecord) -> set[int]:
    """Return all distinct non-negative sequence numbers embedded in native `HH-mm-ss_SEQ_ID` or
    `HHmmss_SEQ_ID` stems across the primary and all merged alternate manifest/audio/ZIP copies."""
    found: set[int] = set()
    cand_paths: list[Path | None] = [
        seg.manifest_path,
        seg.audio_path,
        *seg.alternate_manifest_paths,
        *seg.alternate_audio_paths,
    ]
    if seg.zip_audio_member:
        member_base = seg.zip_audio_member.replace("\\", "/").rsplit("/", 1)[-1]
        if member_base:
            cand_paths.append(Path(member_base))
    for _alt_zp, alt_member in seg.alternate_zip_sources:
        if alt_member:
            member_base = alt_member.replace("\\", "/").rsplit("/", 1)[-1]
            if member_base:
                cand_paths.append(Path(member_base))
    for cand_path in cand_paths:
        if cand_path is None:
            continue
        m = _NATIVE_FILENAME_SEQ_RE.fullmatch(_native_recording_stem(cand_path))
        if m:
            try:
                val = int(m.group(1))
                if val >= 0:
                    found.add(val)
            except ValueError:
                pass
    return found


def _filename_hint_sequence(seg: SegmentRecord) -> int | None:
    """Extract an unambiguous sequence number from full native `HH-mm-ss_SEQ_ID` or
    `HHmmss_SEQ_ID` stems across the primary and all merged alternate manifest/audio copies."""
    found = _filename_hint_sequences(seg)
    if len(found) == 1:
        return next(iter(found))
    return None


def _match_unnumbered_segments_to_gaps(
    segments: list[SegmentRecord],
) -> tuple[
    list[int],
    dict[int, int],
    dict[int, int],
    int | None,
    list[list[Any]],
    dict[tuple[str, str], int],
    dict[tuple[str, str], int],
    set[tuple[str, str]],
]:
    """Compute sequence anchors (explicit manifest sequences, or unambiguous native filename
    sequences when manifest sequences are absent), declared first sequence, gap intervals,
    gap-matched inferred ordering slots, unambiguous exact sequence slots, and segment version
    keys sitting inside unresolved gaps.

    Keys anchor, inferred-slot, exact-slot, and unresolved-gap lookups by `(segment_id, sha256)`
    so distinct versions sharing a bare `segment_id` keep independent sequence anchors and gaps.
    Runs in O((G + U) log G) time and O(G + U) memory using binary search (Phase 1)
    and a min-heap sweep line (Phase 2), without allocating integer ranges over sparse gaps.
    Shared by `_order_group_segments`, `_detect_missing_sequence_gaps`, and ASR run boundary
    checks so gap detection, playback ordering, and VAD concatenation stay strictly aligned.
    """
    explicit_segs = [s for s in segments if s.has_explicit_sequence]
    anchor_pairs: list[tuple[SegmentRecord, int]] = []
    anchor_inferred_slot_by_key: dict[tuple[str, str], int] = {}
    anchor_exact_slot_by_key: dict[tuple[str, str], int] = {}
    anchor_unresolved_keys: set[tuple[str, str]] = set()
    conflicting_fn_keys: set[tuple[str, str]] = set()
    explicit_only_keys = {_segment_version_key(s) for s in explicit_segs}
    explicit_owner_keys_by_seq: dict[int, set[tuple[str, str]]] = {}
    for s in explicit_segs:
        explicit_owner_keys_by_seq.setdefault(s.sequence, set()).add(_segment_version_key(s))
    for owners in explicit_owner_keys_by_seq.values():
        if len(owners) > 1:
            anchor_unresolved_keys.update(owners)
    fn_seqs_by_key: dict[tuple[str, str], set[int]] = {}
    fn_keys_by_seq: dict[int, set[tuple[str, str]]] = {}
    for s in segments:
        vkey = _segment_version_key(s)
        if s.has_conflicting_explicit_sequence:
            conflicting_fn_keys.add(vkey)
            anchor_unresolved_keys.add(vkey)
            continue
        if s.has_explicit_sequence or vkey in explicit_only_keys:
            continue
        fn_hints = _filename_hint_sequences(s)
        if len(fn_hints) > 1:
            conflicting_fn_keys.add(vkey)
            anchor_unresolved_keys.add(vkey)
        elif len(fn_hints) == 1:
            fn_seq = next(iter(fn_hints))
            fn_seqs_by_key.setdefault(vkey, set()).add(fn_seq)
            fn_keys_by_seq.setdefault(fn_seq, set()).add(vkey)
    for vkey, cands in fn_seqs_by_key.items():
        if len(cands) > 1:
            conflicting_fn_keys.add(vkey)
            anchor_unresolved_keys.add(vkey)
    if explicit_segs:
        anchor_pairs = [(s, s.sequence) for s in explicit_segs]
        min_exp_seq = min(s.sequence for s in explicit_segs)
        max_exp_seq = max(s.sequence for s in explicit_segs)
        # Include native filename anchors strictly outside the explicit sequence range for gap
        # detection and ordering (even when multiple clips share that outer slot), while keeping
        # unique exact-slot ASR assignments restricted to single-owner slots. Any unnumbered clip
        # whose native filename claims a slot already owned by an explicit clip is marked unresolved
        # so `_can_join_asr_clips` cannot fall back to its filename hint and join it into the next clip.
        for s in segments:
            vkey = _segment_version_key(s)
            if s.has_explicit_sequence or vkey in explicit_only_keys or vkey in conflicting_fn_keys:
                continue
            cands = fn_seqs_by_key.get(vkey)
            if cands and len(cands) == 1:
                sole_seq = next(iter(cands))
                if sole_seq < min_exp_seq or sole_seq > max_exp_seq:
                    anchor_pairs.append((s, sole_seq))
                    anchor_inferred_slot_by_key[vkey] = sole_seq
                    if len(fn_keys_by_seq.get(sole_seq, ())) == 1:
                        anchor_exact_slot_by_key[vkey] = sole_seq
                    else:
                        anchor_unresolved_keys.add(vkey)
                elif sole_seq in explicit_owner_keys_by_seq:
                    anchor_unresolved_keys.add(vkey)
    else:
        # Fallback when NO manifest declares `sequence`: preserve ALL observed native filename
        # slots in `anchor_pairs` so duplicate upper slots (e.g. `1, 3, 3`) still reveal missing
        # slots (`2`), while restricting exact-slot assignments to uniquely owned slots.
        for s in segments:
            vkey = _segment_version_key(s)
            if vkey in conflicting_fn_keys:
                continue
            cands = fn_seqs_by_key.get(vkey)
            if cands and len(cands) == 1:
                sole_seq = next(iter(cands))
                anchor_pairs.append((s, sole_seq))
                anchor_inferred_slot_by_key[vkey] = sole_seq
                if len(fn_keys_by_seq.get(sole_seq, ())) == 1:
                    anchor_exact_slot_by_key[vkey] = sole_seq
                else:
                    anchor_unresolved_keys.add(vkey)

    explicit_seqs = sorted({seq_v for _, seq_v in anchor_pairs})
    if not explicit_seqs:
        return [], {}, {}, None, [], {}, {}, set(anchor_unresolved_keys)
    explicit_seg_keys = {_segment_version_key(s) for s, _ in anchor_pairs}
    min_start_by_seq: dict[int, int] = {}
    max_start_by_seq: dict[int, int] = {}
    for s, seq_v in anchor_pairs:
        if seq_v not in min_start_by_seq or s.started_at_ms < min_start_by_seq[seq_v]:
            min_start_by_seq[seq_v] = s.started_at_ms
        if seq_v not in max_start_by_seq or s.started_at_ms > max_start_by_seq[seq_v]:
            max_start_by_seq[seq_v] = s.started_at_ms

    explicit_first_seqs = {
        s.group_first_sequence for s in segments if s.group_first_sequence is not None
    }
    declared_first: int | None = None
    if len(explicit_first_seqs) == 1:
        sole_first = next(iter(explicit_first_seqs))
        # Only extend the search range backward when `firstSequence` is consistent
        # (`0 <= firstSequence <= earliest visible sequence`); a stale `firstSequence`
        # later than `explicit_seqs[0]` must never mask internal sequence gaps.
        if 0 <= sole_first <= explicit_seqs[0]:
            declared_first = sole_first
    expected_start = declared_first if declared_first is not None else explicit_seqs[0]

    # Build disjoint gap intervals `[start_seq, end_seq, lower_ms, upper_ms, claimed_by_seq]`
    # in strictly ascending sequence order.
    raw_gap_intervals: list[list[Any]] = []
    if expected_start < explicit_seqs[0]:
        raw_gap_intervals.append(
            [expected_start, explicit_seqs[0] - 1, None, min_start_by_seq[explicit_seqs[0]], {}]
        )
    for prev_seq, next_seq in zip(explicit_seqs, explicit_seqs[1:]):
        if next_seq > prev_seq + 1:
            raw_gap_intervals.append(
                [prev_seq + 1, next_seq - 1, max_start_by_seq[prev_seq], min_start_by_seq[next_seq], {}]
            )
    if not raw_gap_intervals:
        return (
            explicit_seqs,
            min_start_by_seq,
            max_start_by_seq,
            declared_first,
            [],
            dict(anchor_inferred_slot_by_key),
            dict(anchor_exact_slot_by_key),
            set(anchor_unresolved_keys),
        )

    # Collect distinct unnumbered clips (one representative per unique `(segment_id, sha256)` version).
    unnumbered_by_key: dict[tuple[str, str], SegmentRecord] = {}
    for s in segments:
        vkey = _segment_version_key(s)
        if not s.has_explicit_sequence and vkey not in explicit_seg_keys:
            unnumbered_by_key.setdefault(vkey, s)

    def _timestamp_fits_gap(ts_ms: int, lower_ms: int | None, upper_ms: int | None) -> bool:
        if lower_ms is not None and ts_ms < lower_ms:
            return False
        if upper_ms is not None and ts_ms > upper_ms:
            return False
        return True

    inferred_slot_by_key: dict[tuple[str, str], int] = dict(anchor_inferred_slot_by_key)
    exact_slot_by_key: dict[tuple[str, str], int] = dict(anchor_exact_slot_by_key)
    unresolved_gap_seg_keys: set[tuple[str, str]] = set(anchor_unresolved_keys)
    raw_gap_starts = [iv[0] for iv in raw_gap_intervals]

    # Phase 1: O(log G) lookup per filename-anchored unnumbered clip; can ONLY fill its exact
    # filename sequence slot when chronologically compatible with that gap.
    free_unnumbered: list[SegmentRecord] = []
    for seg_u in sorted(unnumbered_by_key.values(), key=lambda s: (s.started_at_ms, s.segment_id, s.sha256)):
        ukey = _segment_version_key(seg_u)
        if ukey in conflicting_fn_keys:
            # Conflicting native filename sequences across merged copies of this unnumbered clip:
            # keep unresolved rather than treating as a hint-free clip that could close a gap.
            unresolved_gap_seg_keys.add(ukey)
            continue
        fn_seq = _filename_hint_sequence(seg_u)
        if fn_seq is not None:
            matched_phase1_gap = False
            idx = bisect.bisect_right(raw_gap_starts, fn_seq) - 1
            if idx >= 0:
                iv = raw_gap_intervals[idx]
                g_s, g_e, lo_ms, hi_ms, claimed_by_seq = iv
                if g_s <= fn_seq <= g_e and _timestamp_fits_gap(seg_u.started_at_ms, lo_ms, hi_ms):
                    matched_phase1_gap = True
                    if fn_seq not in claimed_by_seq:
                        claimed_by_seq[fn_seq] = seg_u
                        inferred_slot_by_key[ukey] = fn_seq
                        if len(fn_keys_by_seq.get(fn_seq, ())) == 1:
                            exact_slot_by_key[ukey] = fn_seq
                        else:
                            unresolved_gap_seg_keys.add(ukey)
                    else:
                        unresolved_gap_seg_keys.add(ukey)
                        first_key = _segment_version_key(claimed_by_seq[fn_seq])
                        exact_slot_by_key.pop(first_key, None)
                        unresolved_gap_seg_keys.add(first_key)
            if not matched_phase1_gap:
                unresolved_gap_seg_keys.add(ukey)
        else:
            free_unnumbered.append(seg_u)

    # Split each gap interval around its Phase-1 filename-anchored clips so every remaining
    # sub-interval `[sub_s, sub_e, sub_lo_ms, sub_hi_ms, filled, free_matched, eligible]`
    # contains ONLY unclaimed slots AND treats filename-anchored clips as chronological bounds.
    # If two anchors disagree chronologically (`lo > hi`), keep the sub-interval INELIGIBLE
    # for Phase-2 inference rather than widening back to parent bounds and reversing playback.
    def _tighten_bounds(
        parent_lo: int | None,
        parent_hi: int | None,
        left_ts: int | None,
        right_ts: int | None,
    ) -> tuple[int | None, int | None, bool]:
        lo = parent_lo if left_ts is None else (left_ts if parent_lo is None else max(parent_lo, left_ts))
        hi = parent_hi if right_ts is None else (right_ts if parent_hi is None else min(parent_hi, right_ts))
        if lo is not None and hi is not None and lo > hi:
            return lo, hi, False
        return lo, hi, True

    gap_intervals: list[list[Any]] = []
    for g_s, g_e, lo_ms, hi_ms, claimed_by_seq in raw_gap_intervals:
        if not claimed_by_seq:
            eligible = not (lo_ms is not None and hi_ms is not None and lo_ms > hi_ms)
            gap_intervals.append([g_s, g_e, lo_ms, hi_ms, 0, [], eligible, False])
            continue
        cur_s = g_s
        prev_anchor_ts: int | None = None
        for anchor_seq in sorted(claimed_by_seq.keys()):
            anchor_ts = claimed_by_seq[anchor_seq].started_at_ms
            if cur_s <= anchor_seq - 1:
                sub_lo, sub_hi, eligible = _tighten_bounds(lo_ms, hi_ms, prev_anchor_ts, anchor_ts)
                gap_intervals.append([cur_s, anchor_seq - 1, sub_lo, sub_hi, 0, [], eligible, False])
            cur_s = anchor_seq + 1
            prev_anchor_ts = anchor_ts
        if cur_s <= g_e:
            sub_lo, sub_hi, eligible = _tighten_bounds(lo_ms, hi_ms, prev_anchor_ts, None)
            gap_intervals.append([cur_s, g_e, sub_lo, sub_hi, 0, [], eligible, False])

    # Phase 2: O((G + U) log G) earliest-deadline-first sweep line over eligible sub-intervals.
    # Assigns slots via O(1) arithmetic (`sub_s + filled`) without materializing sparse ranges.
    if free_unnumbered:
        free_unnumbered.sort(key=lambda s: (s.started_at_ms, s.segment_id, s.sha256))
        eligible_ivs = [iv for iv in gap_intervals if iv[6] and (iv[1] - iv[0] + 1) > 0]
        eligible_ivs.sort(key=lambda iv: (0 if iv[2] is None else 1, iv[2] or 0, iv[0]))
        active_heap: list[tuple[tuple[int, int], int, list[Any]]] = []
        iv_ptr = 0
        num_eligible = len(eligible_ivs)
        for seg_u in free_unnumbered:
            ts_u = seg_u.started_at_ms
            while iv_ptr < num_eligible:
                cand_iv = eligible_ivs[iv_ptr]
                cand_lo = cand_iv[2]
                if cand_lo is not None and cand_lo > ts_u:
                    break
                cand_hi = cand_iv[3]
                if cand_hi is None or cand_hi >= ts_u:
                    hi_key = (0, cand_hi) if cand_hi is not None else (1, 0)
                    heapq.heappush(active_heap, (hi_key, cand_iv[0], cand_iv))
                iv_ptr += 1
            while active_heap:
                top_hi_key, _top_s, top_iv = active_heap[0]
                cap = top_iv[1] - top_iv[0] + 1
                if top_iv[4] >= cap or (top_hi_key[0] == 0 and top_hi_key[1] < ts_u):
                    heapq.heappop(active_heap)
                    continue
                assigned_slot = top_iv[0] + top_iv[4]
                top_iv[4] += 1
                top_iv[5].append(seg_u)
                inferred_slot_by_key[_segment_version_key(seg_u)] = assigned_slot
                if top_iv[4] >= cap:
                    heapq.heappop(active_heap)
                break

        # Detect multi-gap ambiguity in O((G + U) log U) time:
        # Union any two eligible gap sub-intervals that share at least one timestamp-compatible
        # free unnumbered clip. Whenever a connected component has multiple intervals AND is
        # underfilled (`comp_filled < comp_cap`), every interval in that component stays
        # provisional (no clip is promoted to an exact slot and gap reporting lists all candidate
        # slots rather than guessing which specific slot is missing). Any individual clip fitting
        # multiple eligible intervals also remains provisional for ASR joining.
        free_ts = [s.started_at_ms for s in free_unnumbered]
        n_free = len(free_unnumbered)
        open_events: dict[int, list[int]] = {}
        close_events: dict[int, list[int]] = {}
        iv_cand_ranges: list[tuple[int, int] | None] = [None] * num_eligible
        for iv_i, iv in enumerate(eligible_ivs):
            lo_i, hi_i = iv[2], iv[3]
            l_idx = 0 if lo_i is None else bisect.bisect_left(free_ts, lo_i)
            r_idx = (n_free - 1) if hi_i is None else (bisect.bisect_right(free_ts, hi_i) - 1)
            if l_idx <= r_idx:
                iv_cand_ranges[iv_i] = (l_idx, r_idx)
                open_events.setdefault(l_idx, []).append(iv_i)
                close_events.setdefault(r_idx + 1, []).append(iv_i)

        dsu_parent = list(range(num_eligible))

        def _dsu_find(x: int) -> int:
            while dsu_parent[x] != x:
                dsu_parent[x] = dsu_parent[dsu_parent[x]]
                x = dsu_parent[x]
            return x

        def _dsu_union(a: int, b: int) -> None:
            ra, rb = _dsu_find(a), _dsu_find(b)
            if ra != rb:
                dsu_parent[rb] = ra

        active_open: dict[int, None] = {}
        surviving_rep: int | None = None
        ambiguous_free_keys: set[tuple[str, str]] = set()
        u_comp_rep: list[int | None] = [None] * n_free
        for u_idx in range(n_free):
            for closing_iv in close_events.get(u_idx, ()):
                active_open.pop(closing_iv, None)
                if closing_iv == surviving_rep:
                    surviving_rep = next(iter(active_open), None)
            for opening_iv in open_events.get(u_idx, ()):
                active_open[opening_iv] = None
                if surviving_rep is None:
                    surviving_rep = opening_iv
                else:
                    _dsu_union(surviving_rep, opening_iv)
            u_comp_rep[u_idx] = surviving_rep
            if len(active_open) >= 2:
                ambiguous_free_keys.add(_segment_version_key(free_unnumbered[u_idx]))

        comp_ivs: dict[int, list[tuple[int, list[Any]]]] = {}
        for iv_i, iv in enumerate(eligible_ivs):
            comp_ivs.setdefault(_dsu_find(iv_i), []).append((iv_i, iv))

        comp_unique_candidates: dict[int, int] = {}
        for u_idx in range(n_free):
            rep = u_comp_rep[u_idx]
            if rep is not None:
                root_c = _dsu_find(rep)
                comp_unique_candidates[root_c] = comp_unique_candidates.get(root_c, 0) + 1

        # Track overbooked intervals / components (where more unnumbered clips fit the available
        # slots than capacity, e.g. two clips competing for slot 1 between explicit 0 and 2) in
        # O(G + U) via a difference array so BOTH matched and unmatched competing clips stay
        # provisional and are never joined across clips in ASR.
        overbooked_diff = [0] * (n_free + 1)
        for g_s, g_e, lo_ms, hi_ms, claimed_by_seq in raw_gap_intervals:
            if not claimed_by_seq:
                continue
            raw_cap = g_e - g_s + 1
            l_idx = 0 if lo_ms is None else bisect.bisect_left(free_ts, lo_ms)
            r_idx = (n_free - 1) if hi_ms is None else (bisect.bisect_right(free_ts, hi_ms) - 1)
            free_in_raw = (r_idx - l_idx + 1) if l_idx <= r_idx else 0
            if free_in_raw > 0 and len(claimed_by_seq) + free_in_raw > raw_cap:
                overbooked_diff[l_idx] += 1
                overbooked_diff[r_idx + 1] -= 1
                for claimed_seg in claimed_by_seq.values():
                    ckey = _segment_version_key(claimed_seg)
                    exact_slot_by_key.pop(ckey, None)
                    unresolved_gap_seg_keys.add(ckey)
        for root_c, iv_pairs in comp_ivs.items():
            comp_cap = sum(iv[1] - iv[0] + 1 for _, iv in iv_pairs)
            comp_filled = sum(iv[4] for _, iv in iv_pairs)
            comp_overbooked = comp_unique_candidates.get(root_c, 0) > comp_cap
            if len(iv_pairs) >= 2 and comp_filled < comp_cap and comp_filled > 0:
                for _, iv in iv_pairs:
                    iv[7] = True
            for iv_i, iv in iv_pairs:
                rng = iv_cand_ranges[iv_i]
                if rng is None:
                    continue
                l_idx, r_idx = rng
                iv_cap = iv[1] - iv[0] + 1
                if comp_overbooked or (r_idx - l_idx + 1) > iv_cap:
                    overbooked_diff[l_idx] += 1
                    overbooked_diff[r_idx + 1] -= 1

        competing_free_keys: set[tuple[str, str]] = set()
        running_overbooked = 0
        for u_idx in range(n_free):
            running_overbooked += overbooked_diff[u_idx]
            if running_overbooked > 0:
                vkey_u = _segment_version_key(free_unnumbered[u_idx])
                competing_free_keys.add(vkey_u)
                unresolved_gap_seg_keys.add(vkey_u)

        # Distinguish unambiguously filled sub-intervals from underfilled, overbooked/competing,
        # or multi-gap-ambiguous intervals whose clips must stay provisional for ASR joining.
        for iv in gap_intervals:
            sub_s, sub_e, _lo, _hi, filled, free_matched, _elig, is_provisional = iv
            if not free_matched:
                continue
            cap = sub_e - sub_s + 1
            # Multiple clips sharing the exact same start timestamp inside a multi-slot gap cannot
            # be uniquely ordered into slots either.
            tied_ts = {
                free_matched[i].started_at_ms
                for i in range(1, len(free_matched))
                if free_matched[i].started_at_ms == free_matched[i - 1].started_at_ms
            }
            if filled == cap and not is_provisional:
                for idx_m, seg_m in enumerate(free_matched):
                    vkey_m = _segment_version_key(seg_m)
                    if (
                        vkey_m in ambiguous_free_keys
                        or vkey_m in competing_free_keys
                        or seg_m.started_at_ms in tied_ts
                    ):
                        unresolved_gap_seg_keys.add(vkey_m)
                    else:
                        exact_slot_by_key[vkey_m] = sub_s + idx_m
            else:
                for seg_m in free_matched:
                    unresolved_gap_seg_keys.add(_segment_version_key(seg_m))

    return (
        explicit_seqs,
        min_start_by_seq,
        max_start_by_seq,
        declared_first,
        gap_intervals,
        inferred_slot_by_key,
        exact_slot_by_key,
        unresolved_gap_seg_keys,
    )


def _order_group_segments(segs: list[SegmentRecord]) -> list[SegmentRecord]:
    """Order segments for playback timeline construction in O(N log N) time without treating
    inferred slots as explicit manifest sequence metadata."""
    if len(segs) <= 1:
        return list(segs)
    if all(s.has_explicit_sequence for s in segs):
        return sorted(segs, key=lambda s: (s.sequence, s.started_at_ms, s.segment_id, s.sha256))
    explicit_seqs, min_start_by_seq, _max_start_by_seq, _declared_first, _gaps, inferred_slot_by_key, _exact, _unres = (
        _match_unnumbered_segments_to_gaps(segs)
    )
    if not explicit_seqs:
        return sorted(segs, key=lambda s: (s.started_at_ms, s.segment_id, s.sha256))

    anchor_min_start: dict[int, int] = dict(min_start_by_seq)
    for s in segs:
        vkey = _segment_version_key(s)
        if not s.has_explicit_sequence and vkey in inferred_slot_by_key:
            slot = inferred_slot_by_key[vkey]
            if slot not in anchor_min_start or s.started_at_ms < anchor_min_start[slot]:
                anchor_min_start[slot] = s.started_at_ms
    anchor_seqs = sorted(anchor_min_start.keys())
    # Precompute non-decreasing suffix minima of anchor timestamps so finding the highest
    # anchor sequence with `anchor_min_start[seq_k] <= ts` is O(log N) via `bisect_right`
    # instead of an O(N) linear scan per unnumbered clip.
    n_anchors = len(anchor_seqs)
    suffix_min_ts = [0] * n_anchors
    running_min = anchor_min_start[anchor_seqs[-1]]
    for idx in range(n_anchors - 1, -1, -1):
        ts_val = anchor_min_start[anchor_seqs[idx]]
        if ts_val < running_min:
            running_min = ts_val
        suffix_min_ts[idx] = running_min
    first_anchor = anchor_seqs[0]

    def _sort_key(s: SegmentRecord) -> tuple[int, int, int, str, str]:
        if s.has_explicit_sequence:
            return (s.sequence, 0, s.started_at_ms, s.segment_id, s.sha256)
        inferred = inferred_slot_by_key.get(_segment_version_key(s))
        if inferred is not None:
            return (inferred, 0, s.started_at_ms, s.segment_id, s.sha256)
        anchor_idx = bisect.bisect_right(suffix_min_ts, s.started_at_ms) - 1
        if anchor_idx < 0:
            return (first_anchor, -1, s.started_at_ms, s.segment_id, s.sha256)
        return (anchor_seqs[anchor_idx], 1, s.started_at_ms, s.segment_id, s.sha256)

    return sorted(segs, key=_sort_key)


def _detect_missing_sequence_gaps(groups: list[RecordingGroup]) -> list[dict[str, Any]]:
    """Detect missing clip sequences explicitly proven by manifest sequence metadata (or
    unambiguous native filename sequences when manifest sequences are absent):
    - Missing predecessors when a group declares a consistent `recordingGroup.firstSequence`
      (e.g. `firstSequence: 0` with only `sequence: 1` arrived).
    - Internal gaps between explicit/filename sequences (e.g. `sequence: 0` and `sequence: 2` without `1`).
    Never guesses missing predecessors for groups that omit `recordingGroup.firstSequence` or
    lack sequence metadata. An unnumbered clip only closes a missing slot when its native
    filename sequence (if any) AND recording timestamp are compatible with that specific gap;
    unrelated/later unnumbered clips never mask a gap.
    """
    gaps: list[dict[str, Any]] = []
    for g in groups:
        explicit_seqs, _min_start, _max_start, declared_first, gap_intervals, _inferred, _exact, _unres = (
            _match_unnumbered_segments_to_gaps(g.segments)
        )
        conflicting_seq_segs = [s for s in g.segments if s.has_conflicting_explicit_sequence]
        slot_owners_by_seq: dict[int, dict[tuple[str, str], SegmentRecord]] = {}
        explicit_vkeys = {_segment_version_key(s) for s in g.segments if s.has_explicit_sequence}
        fn_hints_by_vkey: dict[tuple[str, str], set[int]] = {}
        rep_by_vkey: dict[tuple[str, str], SegmentRecord] = {}
        for s in g.segments:
            vkey = _segment_version_key(s)
            rep_by_vkey.setdefault(vkey, s)
            if s.has_explicit_sequence:
                slot_owners_by_seq.setdefault(s.sequence, {}).setdefault(vkey, s)
            elif not s.has_conflicting_explicit_sequence and vkey not in explicit_vkeys:
                fn_hints = _filename_hint_sequences(s)
                if fn_hints:
                    fn_hints_by_vkey.setdefault(vkey, set()).update(fn_hints)
        conflicting_filename_seq_segs: list[tuple[SegmentRecord, list[int]]] = []
        for vkey, hints in fn_hints_by_vkey.items():
            if len(hints) == 1:
                sole_fn_seq = next(iter(hints))
                slot_owners_by_seq.setdefault(sole_fn_seq, {}).setdefault(vkey, rep_by_vkey[vkey])
            elif len(hints) > 1:
                conflicting_filename_seq_segs.append((rep_by_vkey[vkey], sorted(hints)))
        duplicate_sequence_slots = [
            {
                "sequence": seq_v,
                "segment_ids": sorted({seg_o.segment_id for seg_o in owners.values()}),
                "segment_count": len(owners),
            }
            for seq_v, owners in sorted(slot_owners_by_seq.items())
            if len(owners) > 1
        ]
        if (
            not conflicting_seq_segs
            and not conflicting_filename_seq_segs
            and not duplicate_sequence_slots
            and (not explicit_seqs or not gap_intervals)
        ):
            continue

        total_unaccounted = 0
        total_unfilled_candidate_slots = 0
        matched_unnumbered_in_unfilled_gaps = 0
        missing_sample: list[int] = []
        unassigned_sample: list[int] = []
        for g_s, g_e, _lo, _hi, filled, _free_matched, _elig, is_provisional in gap_intervals:
            cap = g_e - g_s + 1
            remaining = cap - filled
            if remaining <= 0 and not is_provisional:
                continue
            total_unaccounted += max(0, remaining)
            total_unfilled_candidate_slots += cap
            matched_unnumbered_in_unfilled_gaps += filled
            sample_target = unassigned_sample if (filled > 0 or is_provisional) else missing_sample
            need_samples = 20 - (len(missing_sample) + len(unassigned_sample))
            if need_samples > 0:
                scan_upper = min(g_e + 1, g_s + need_samples)
                for seq_num in range(g_s, scan_upper):
                    sample_target.append(seq_num)
        if (
            total_unaccounted <= 0
            and not conflicting_seq_segs
            and not conflicting_filename_seq_segs
            and not duplicate_sequence_slots
        ):
            continue
        entry: dict[str, Any] = {
            "group_id": g.group_id,
            "present_sequences": explicit_seqs[:20],
            "missing_count": total_unaccounted,
        }
        if total_unaccounted > 0:
            if matched_unnumbered_in_unfilled_gaps > 0:
                entry["unnumbered_segments"] = matched_unnumbered_in_unfilled_gaps
                sampled_unassigned = (missing_sample + unassigned_sample)[:20]
                entry["unassigned_sequences"] = sampled_unassigned
                entry["unassigned_candidate_count"] = total_unfilled_candidate_slots
                if total_unfilled_candidate_slots > len(sampled_unassigned):
                    entry["unassigned_sequences_truncated"] = True
            else:
                entry["missing_sequences"] = missing_sample[:20]
        if conflicting_seq_segs:
            entry["unresolved_sequence_conflict"] = True
            entry["conflicting_sequence_segments"] = [
                {
                    "segment_id": s.segment_id,
                    "sequences": sorted(s.conflicting_explicit_sequences),
                }
                for s in sorted(conflicting_seq_segs, key=lambda x: (x.segment_id, x.sha256))
            ]
        if conflicting_filename_seq_segs:
            entry["unresolved_sequence_conflict"] = True
            entry["conflicting_filename_sequence_segments"] = [
                {
                    "segment_id": s.segment_id,
                    "sequences": seqs,
                }
                for s, seqs in sorted(conflicting_filename_seq_segs, key=lambda x: (x[0].segment_id, x[0].sha256))
            ]
        if duplicate_sequence_slots:
            entry["unresolved_sequence_conflict"] = True
            entry["duplicate_sequence_slots"] = duplicate_sequence_slots
        if declared_first is not None:
            entry["first_sequence"] = declared_first
        gaps.append(entry)
    return gaps


def _is_inventory_complete(
    groups: list[RecordingGroup],
    stats: dict[str, Any],
) -> bool:
    """Single canonical completeness predicate shared across `check` and `transcribe`."""
    pending_audio_segments = sum(len(g.pending_audio_segment_ids) for g in groups)
    missing_audio_segments = sum(len(g.missing_audio_segment_ids) for g in groups)
    missing_sequence_gaps = _detect_missing_sequence_gaps(groups)
    return (
        bool(stats["scanned_dirs"])
        and not stats["missing_dirs"]
        and not stats["unreadable_dirs"]
        and not stats.get("empty_roots")
        and not stats.get("cloud_only_roots")
        and not stats.get("unreadable_only_roots")
        and not stats.get("pending_sync_only_roots")
        and not any(
            not bool(item.get("unrelated_json"))
            for item in stats["unreadable_files"]
            if isinstance(item, dict)
        )
        and not stats["unpaired_audio_files"]
        and not stats["unpaired_transcript_files"]
        and stats["icloud_pending_download_stubs"] == 0
        and pending_audio_segments == 0
        and missing_audio_segments == 0
        and not missing_sequence_gaps
    )


def cmd_check(args: argparse.Namespace) -> int:
    dirs = _parse_dirs(args.dir)
    fp_cache: dict[tuple[str, str], str | None] = {}
    groups, stats = discover_groups(dirs, fingerprint_cache=fp_cache)
    cache_dir = default_transcript_cache_dir()
    models = resolve_model_paths(Path(args.models_dir) if args.models_dir else None)
    vps = load_voiceprints()

    total_segments = sum(len(g.segments) for g in groups)
    pending_audio_segments = sum(len(g.pending_audio_segment_ids) for g in groups)
    missing_audio_segments = sum(len(g.missing_audio_segment_ids) for g in groups)
    readable_cached_groups = 0
    verified_complete_cached_groups = 0
    walked_roots = _NormalizedPathSet(
        stats["walked_roots"],
        pinned_roots=stats.get("walked_root_identities") or (),
    )
    incomplete_paths = _incomplete_path_set_from_stats(stats)
    hashless_conflicts_by_group: dict[str, list[dict[str, str]]] = stats.get("hashless_conflict_groups") or {}
    existing_tx_groups = 0
    marker_total = 0
    bio_groups = 0
    loc_groups = 0
    missing_sequence_gaps = _detect_missing_sequence_gaps(groups)
    gapped_group_ids = {
        str(gap.get("group_id") or "")
        for gap in missing_sequence_gaps
        if isinstance(gap, dict) and gap.get("group_id")
    }
    for g in groups:
        group_conflicts = _group_conflicting_segment_issues(g, hashless_conflicts_by_group.get(g.group_id))
        conflict_seg_sigs, _ = _conflicting_segment_sigs_and_ids(g, group_conflicts)
        non_conflicting_segs = [s for s in g.segments if (s.segment_id, s.sha256, s.sequence) not in conflict_seg_sigs]
        if any(bool((s.existing_transcript or "").strip()) for s in non_conflicting_segs):
            existing_tx_groups += 1
        marker_total += sum(len(s.markers) for s in non_conflicting_segs)
        if any(s.biometrics is not None for s in non_conflicting_segs):
            bio_groups += 1
        if any(s.location is not None for s in non_conflicting_segs):
            loc_groups += 1
        raw_c = load_cached_transcript(cache_dir, g.group_id)
        if _is_readable_cached_transcript(
            raw_c,
            g,
            scanned_dirs=walked_roots,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fp_cache,
        ):
            scoped_c, _, _, _, _ = _scope_cached_transcript_for_group(
                raw_c,
                g,
                scanned_dirs=walked_roots,
                incomplete_paths=incomplete_paths,
                fingerprint_cache=fp_cache,
                conflict_issues=group_conflicts,
                coverage_probe_only=True,
            )
            if isinstance(scoped_c, dict):
                if bool(scoped_c.get("legacy_unverified_coverage")):
                    has_cached_visible_coverage = bool(scoped_c.get("cached_turns_retained", False))
                elif bool(scoped_c.get("scoped_to_visible_segments")):
                    has_cached_visible_coverage = bool(scoped_c.get("verified_visible_segments"))
                else:
                    has_cached_visible_coverage = True
                if has_cached_visible_coverage:
                    readable_cached_groups += 1
        if g.group_id not in gapped_group_ids and _is_complete_cached_transcript(
            raw_c,
            g,
            scanned_dirs=walked_roots,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fp_cache,
            conflict_issues=group_conflicts,
        ):
            verified_complete_cached_groups += 1

    report = {
        "connected": bool(stats["scanned_dirs"]) and total_segments > 0,
        "inventory_complete": _is_inventory_complete(groups, stats),
        "scanned_dirs": stats["scanned_dirs"],
        "scan_time_roots": list(stats.get("scan_time_roots") or []),
        "empty_roots": list(stats.get("empty_roots") or []),
        "cloud_only_roots": list(stats.get("cloud_only_roots") or []),
        "unreadable_only_roots": list(stats.get("unreadable_only_roots") or []),
        "pending_sync_only_roots": list(stats.get("pending_sync_only_roots") or []),
        "unavailable_roots": list(stats.get("unavailable_roots") or []),
        "missing_dirs": stats["missing_dirs"],
        "unreadable_dirs": stats["unreadable_dirs"],
        "unreadable_files": stats["unreadable_files"],
        "unpaired_audio_files": stats["unpaired_audio_files"],
        "unpaired_transcript_files": stats["unpaired_transcript_files"],
        "missing_sequence_gaps": missing_sequence_gaps,
        "recording_groups": len(groups),
        "segments": total_segments,
        "segments_with_pending_audio": pending_audio_segments,
        "segments_with_missing_audio": missing_audio_segments,
        "duplicates_merged": stats["duplicates_merged"],
        "restricted_segments_excluded": stats.get("restricted_segments_excluded", 0),
        "icloud_pending_download_stubs": stats["icloud_pending_download_stubs"],
        "date_span": {
            "earliest": format_timestamp(groups[0].started_at_ms, groups[0].timezone_id) if groups else None,
            "latest": format_timestamp(groups[-1].ended_at_ms, groups[-1].timezone_id) if groups else None,
        },
        "coverage": {
            "groups_with_existing_transcript": existing_tx_groups,
            "groups_with_cached_local_transcript": readable_cached_groups,
            "groups_with_verified_complete_cache": verified_complete_cached_groups,
            "highlight_markers": marker_total,
            "groups_with_biometrics": bio_groups,
            "groups_with_location": loc_groups,
        },
        "enrolled_voiceprints": sorted(vps.keys()),
        "local_models": models,
    }
    if stats["requested_dirs"]:
        report["requested_dirs"] = stats["requested_dirs"]
    if stats["icloud_pending_download_stubs"] > 0:
        report["icloud_pending_stub_samples"] = stats["icloud_pending_stub_samples"]
        affected_pending_paths = (
            stats.get("pending_download_affected_paths") or stats["icloud_pending_stub_samples"]
        )
        report["download_hint"] = _download_guidance_for_dirs(
            dirs,
            affected_pending_paths,
            stats["icloud_pending_download_stubs"],
        )
    if not report["connected"]:
        if stats["unreadable_dirs"]:
            perm_items = [item for item in stats["unreadable_dirs"] if item.get("kind") == "permission_denied"]
            io_items = [item for item in stats["unreadable_dirs"] if item.get("kind") != "permission_denied"]
            if perm_items and not io_items:
                denied_paths = ", ".join(item["path"] for item in perm_items)
                report["next_step"] = (
                    f"Access denied while reading {denied_paths}. Grant macOS folder / Full Disk Access "
                    "permission to this terminal or agent (System Settings -> Privacy & Security -> Files & Folders / Full Disk Access), "
                    "or pass --dir pointing to an accessible Google Drive / WebDAV / local recording folder."
                )
            elif io_items and not perm_items:
                io_desc = "; ".join(f"{item['path']}: {item['error']}" for item in io_items[:3])
                report["next_step"] = (
                    f"I/O error while reading sync directory ({io_desc}). Verify the drive, network mount, or cloud "
                    "provider volume is mounted and readable, then rerun `check` (or pass another --dir)."
                )
            else:
                all_desc = "; ".join(f"{item['path']}: {item['error']}" for item in stats["unreadable_dirs"][:3])
                report["next_step"] = (
                    f"Could not read one or more sync directories ({all_desc}). Check macOS folder permissions and "
                    "ensure any network/cloud volume is mounted, then rerun `check`."
                )
        elif stats["unreadable_files"]:
            file_desc = "; ".join(
                f"{item['path']} ({item['error']})" for item in stats["unreadable_files"][:3]
            )
            extra = (
                f" (+{len(stats['unreadable_files']) - 3} more)"
                if len(stats["unreadable_files"]) > 3
                else ""
            )
            stub_note = ""
            if stats["icloud_pending_download_stubs"] > 0:
                stub_note = " " + _download_guidance_for_dirs(
                    dirs,
                    stats.get("pending_download_affected_paths") or stats["icloud_pending_stub_samples"],
                    stats["icloud_pending_download_stubs"],
                )
            report["next_step"] = (
                f"No readable recording manifests found; encountered {len(stats['unreadable_files'])} "
                f"unreadable or corrupt file(s): {file_desc}{extra}. Inspect, fix permissions on, or resync "
                f"those file(s) from your iPhone / cloud provider, then rerun `check`.{stub_note}"
            )
        elif stats["unpaired_audio_files"]:
            sample_audio = ", ".join(stats["unpaired_audio_files"][:3])
            report["next_step"] = (
                f"Detected {len(stats['unpaired_audio_files'])} recording audio file(s) whose matching `.json` "
                f"manifest has not arrived yet ({sample_audio}). Wait for iCloud / cloud sync to finish "
                "delivering the metadata JSON files, then rerun `check`."
            )
        elif stats["unpaired_transcript_files"]:
            sample_tx = ", ".join(stats["unpaired_transcript_files"][:3])
            report["next_step"] = (
                f"Detected {len(stats['unpaired_transcript_files'])} recording transcript sidecar(s) whose matching "
                f"`.json` manifest has not arrived yet ({sample_tx}). Wait for iCloud / cloud sync to finish "
                "delivering the metadata JSON and audio files, then rerun `check`."
            )
        elif stats["scanned_dirs"] and stats["icloud_pending_download_stubs"] > 0:
            report["next_step"] = (
                "Sync directory is visible, but all detected files are still cloud-only placeholders. "
                + _download_guidance_for_dirs(
                    dirs,
                    stats.get("pending_download_affected_paths") or stats["icloud_pending_stub_samples"],
                    stats["icloud_pending_download_stubs"],
                )
            )
        else:
            report["next_step"] = (
                "Directory is missing or empty. Enable iCloud Drive in Record for Agent on iPhone "
                "(saves directly to Finder -> iCloud Drive -> Record for Agent -> Recordings/, no Mac companion required), "
                "verify macOS iCloud Drive is signed in and accessible, or pass --dir pointing to your "
                "Google Drive / WebDAV / local recording folder."
            )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["connected"] else 2


def cmd_setup(args: argparse.Namespace) -> int:
    status = download_models(
        Path(args.models_dir) if args.models_dir else None,
        include_diarization=not args.no_diarize,
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if status["sensevoice_ready"] else 1


def _emit_unavailable_roots_error(command_name: str, stats: dict[str, Any]) -> int:
    """Fail closed when any requested root is missing, cloud-only/evicted, pending-sync-only, unreadable, or empty during `list`/`export`."""
    unavailable = list(stats.get("unavailable_roots") or [])
    unreadable_only_roots = list(stats.get("unreadable_only_roots") or [])
    pending_sync_only_roots = list(stats.get("pending_sync_only_roots") or [])
    cloud_only_roots = list(stats.get("cloud_only_roots") or [])
    empty_roots = list(stats.get("empty_roots") or [])
    unreadable_files = list(stats.get("unreadable_files") or [])
    unreadable_dirs = list(stats.get("unreadable_dirs") or [])
    scan_roots = list(stats.get("scan_time_roots") or [])
    dir_flags = " ".join(f"--dir {shlex.quote(d)}" for d in scan_roots)
    check_cmd = f"python3 scripts/rfa_context.py check {dir_flags}".strip()
    problem_parts: list[str] = []
    if unavailable:
        names = ", ".join(str(item.get("path") or "") for item in unavailable[:5])
        problem_parts.append(f"{len(unavailable)} requested sync root(s) unavailable ({names})")
    if unreadable_only_roots:
        unr_names = ", ".join(str(p) for p in unreadable_only_roots[:5])
        bad_paths = [
            str(item.get("path") or "")
            for item in (unreadable_files + unreadable_dirs)
            if isinstance(item, dict) and item.get("path")
        ]
        detail = f"; failing paths: {', '.join(bad_paths[:5])}" if bad_paths else ""
        problem_parts.append(
            f"{len(unreadable_only_roots)} requested sync root(s) had only unreadable recordings/directories ({unr_names}{detail})"
        )
    if pending_sync_only_roots:
        pend_names = ", ".join(str(p) for p in pending_sync_only_roots[:5])
        problem_parts.append(
            f"{len(pending_sync_only_roots)} requested sync root(s) contain only unpaired audio/transcript files awaiting matching `.json` manifests ({pend_names})"
        )
    if cloud_only_roots:
        cloud_names = ", ".join(str(p) for p in cloud_only_roots[:5])
        problem_parts.append(f"{len(cloud_only_roots)} requested sync root(s) contain only cloud-only placeholders awaiting download ({cloud_names})")
    if empty_roots:
        empty_names = ", ".join(str(p) for p in empty_roots[:5])
        problem_parts.append(f"{len(empty_roots)} requested sync root(s) empty ({empty_names})")
    has_evicted = (
        bool(cloud_only_roots)
        or int(stats.get("icloud_pending_download_stubs") or 0) > 0
        or any(item.get("kind") == "evicted_cloud_root" for item in unavailable)
    )
    evicted_guidance: str | None = None
    if has_evicted:
        evicted_paths: list[str] = []
        seen_evicted: set[str] = set()
        for raw_p in (
            list(stats.get("pending_download_affected_paths") or [])
            + list(stats.get("icloud_pending_stub_samples") or [])
            + [str(p) for p in cloud_only_roots]
            + [
                str(item.get("stub_path") or item.get("path") or "")
                for item in unavailable
                if isinstance(item, dict) and item.get("kind") == "evicted_cloud_root"
            ]
        ):
            if raw_p and raw_p not in seen_evicted:
                seen_evicted.add(raw_p)
                evicted_paths.append(raw_p)
        evicted_dirs = [Path(d) for d in scan_roots if d]
        stub_count = max(
            int(stats.get("icloud_pending_download_stubs") or 0),
            len(cloud_only_roots),
            sum(
                1
                for item in unavailable
                if isinstance(item, dict) and item.get("kind") == "evicted_cloud_root"
            ),
        )
        evicted_guidance = _download_guidance_for_dirs(evicted_dirs, evicted_paths, stub_count)
    action_parts: list[str] = []
    if any(item.get("kind") != "evicted_cloud_root" for item in unavailable):
        action_parts.append("restore the missing/unreadable root(s)")
    if unreadable_only_roots:
        action_parts.append("repair or re-sync the unreadable recording file(s)/folder(s)")
    if pending_sync_only_roots:
        action_parts.append("wait for matching `.json` manifests to finish syncing")
    if empty_roots:
        action_parts.append("remount or populate the empty sync root(s)")
    guidance_sentences: list[str] = []
    if evicted_guidance:
        guidance_sentences.append(evicted_guidance)
    if action_parts:
        action_verb = " and ".join(action_parts)
        action_verb = action_verb[0].upper() + action_verb[1:]
        guidance_sentences.append(
            f"{action_verb}, then rerun `{check_cmd}` so partial or empty results are not mistaken for a complete library."
        )
    elif evicted_guidance:
        guidance_sentences.append(
            f"Then rerun `{check_cmd}` so partial or empty results are not mistaken for a complete library."
        )
    else:
        guidance_sentences.append(
            f"Restore the sync root(s), then rerun `{check_cmd}` so partial or empty results are not mistaken for a complete library."
        )
    payload: dict[str, Any] = {
        "error": (
            f"Cannot complete `{command_name}`: {'; '.join(problem_parts)}. "
            + " ".join(guidance_sentences)
        ),
        "unavailable_roots": unavailable,
        "unreadable_only_roots": unreadable_only_roots,
        "pending_sync_only_roots": pending_sync_only_roots,
        "cloud_only_roots": cloud_only_roots,
        "empty_roots": empty_roots,
        "missing_dirs": list(stats.get("missing_dirs") or []),
        "unreadable_dirs": unreadable_dirs,
        "unreadable_files": unreadable_files,
        "unpaired_audio_files": list(stats.get("unpaired_audio_files") or []),
        "unpaired_transcript_files": list(stats.get("unpaired_transcript_files") or []),
        "scanned_dirs": list(stats.get("scanned_dirs") or []),
        "next_step": check_cmd,
    }
    if int(stats.get("icloud_pending_download_stubs") or 0) > 0:
        payload["icloud_pending_download_stubs"] = int(stats["icloud_pending_download_stubs"])
    print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
    return 2


def _emit_partial_scan_warning_if_incomplete(
    command_name: str,
    groups: list[RecordingGroup],
    stats: dict[str, Any],
) -> None:
    """Warn on stderr when `list` or `export` scanned a partially unreadable or cloud-evicted library."""
    if _is_inventory_complete(groups, stats):
        return
    reasons: list[str] = []
    unreadable_dirs = [item for item in (stats.get("unreadable_dirs") or []) if isinstance(item, dict)]
    if unreadable_dirs:
        sample = ", ".join(str(item.get("path") or "") for item in unreadable_dirs[:3] if item.get("path"))
        suffix = f" ({sample})" if sample else ""
        reasons.append(f"{len(unreadable_dirs)} unreadable directory/folder(s){suffix}")
    unreadable_files = [
        item
        for item in (stats.get("unreadable_files") or [])
        if isinstance(item, dict) and not bool(item.get("unrelated_json"))
    ]
    if unreadable_files:
        sample = ", ".join(str(item.get("path") or "") for item in unreadable_files[:3] if item.get("path"))
        suffix = f" ({sample})" if sample else ""
        reasons.append(f"{len(unreadable_files)} unreadable file(s){suffix}")
    stub_count = int(stats.get("icloud_pending_download_stubs") or 0)
    if stub_count > 0:
        stub_samples = list(stats.get("icloud_pending_stub_samples") or [])
        sample = ", ".join(str(p) for p in stub_samples[:3] if p)
        suffix = f" ({sample})" if sample else ""
        reasons.append(f"{stub_count} cloud-only placeholder(s) pending download{suffix}")
    unpaired_audio = list(stats.get("unpaired_audio_files") or [])
    if unpaired_audio:
        reasons.append(f"{len(unpaired_audio)} unpaired audio file(s) awaiting manifests")
    unpaired_tx = list(stats.get("unpaired_transcript_files") or [])
    if unpaired_tx:
        reasons.append(f"{len(unpaired_tx)} unpaired transcript file(s) awaiting manifests")
    pending_audio = sum(len(g.pending_audio_segment_ids) for g in groups)
    if pending_audio > 0:
        reasons.append(f"{pending_audio} segment(s) with pending cloud audio")
    missing_audio = sum(len(g.missing_audio_segment_ids) for g in groups)
    if missing_audio > 0:
        reasons.append(f"{missing_audio} segment(s) missing local audio")
    seq_gaps = _detect_missing_sequence_gaps(groups)
    if seq_gaps:
        reasons.append(f"{len(seq_gaps)} session(s) with missing or conflicting sequence gaps")
    if not reasons:
        reasons.append("incomplete sync directory inventory")
    scan_roots = list(stats.get("scan_time_roots") or stats.get("scanned_dirs") or [])
    dir_flags = " ".join(f"--dir {shlex.quote(str(d))}" for d in scan_roots if d)
    check_cmd = f"python3 scripts/rfa_context.py check {dir_flags}".strip()
    print(
        f"Warning: `{command_name}` scan is incomplete (inventory_complete=false): "
        f"{'; '.join(reasons)}. Output reflects only the currently readable local subset; "
        f"rerun `{check_cmd}` to inspect omitted or cloud-only recordings.",
        file=sys.stderr,
    )


def cmd_list(args: argparse.Namespace) -> int:
    dirs = _parse_dirs(args.dir)
    fp_cache: dict[tuple[str, str], str | None] = {}
    groups, stats = discover_groups(dirs, fingerprint_cache=fp_cache)
    if (
        stats.get("unavailable_roots")
        or stats.get("empty_roots")
        or stats.get("cloud_only_roots")
        or stats.get("unreadable_only_roots")
        or stats.get("pending_sync_only_roots")
    ):
        return _emit_unavailable_roots_error("list", stats)
    _emit_partial_scan_warning_if_incomplete("list", groups, stats)
    walked_roots = _NormalizedPathSet(
        stats["walked_roots"],
        pinned_roots=stats.get("walked_root_identities") or (),
    )
    incomplete_paths = _incomplete_path_set_from_stats(stats)
    hashless_conflicts_by_group: dict[str, list[dict[str, str]]] = stats.get("hashless_conflict_groups") or {}
    cache_dir = default_transcript_cache_dir()
    if args.date:
        groups = [g for g in groups if g.local_date_str() == args.date]
    groups = list(reversed(groups))
    if args.limit and args.limit > 0:
        groups = groups[: args.limit]

    items = []
    for g in groups:
        group_conflicts = _group_conflicting_segment_issues(g, hashless_conflicts_by_group.get(g.group_id))
        conflict_seg_sigs, conflict_seg_id_set = _conflicting_segment_sigs_and_ids(g, group_conflicts)
        conflict_seg_ids = sorted(conflict_seg_id_set)
        raw_cached = load_cached_transcript(cache_dir, g.group_id)
        is_readable_cached = _is_readable_cached_transcript(
            raw_cached,
            g,
            scanned_dirs=walked_roots,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fp_cache,
        )
        has_duration_only_cache = (
            (not is_readable_cached)
            and g.has_existing_transcript
            and _has_verified_audio_duration_for_export(
                raw_cached, g, fingerprint_cache=fp_cache
            )
        )
        valid_cached = raw_cached if (is_readable_cached or has_duration_only_cache) else None
        scoped_cached, omitted_cached_ids, uncached_vis, _, boundary_cnt = _scope_cached_transcript_for_group(
            valid_cached,
            g,
            scanned_dirs=walked_roots,
            incomplete_paths=incomplete_paths,
            fingerprint_cache=fp_cache,
            conflict_issues=group_conflicts,
        )
        is_legacy_unverified = bool(scoped_cached and scoped_cached.get("legacy_unverified_coverage"))
        ambiguous_cnt = int(scoped_cached.get("omitted_ambiguous_utterance_count", 0)) if scoped_cached else 0
        scoped_has_utterances = bool(scoped_cached and scoped_cached.get("utterances"))
        has_verified_or_merged_visible_coverage = (
            is_readable_cached
            or (
                has_duration_only_cache
                and scoped_has_utterances
                and not bool(scoped_cached.get("partial") if isinstance(scoped_cached, dict) else True)
            )
        )
        combined_visible_complete = (
            bool(scoped_cached)
            and has_verified_or_merged_visible_coverage
            and not group_conflicts
            and not is_legacy_unverified
            and not uncached_vis
            and boundary_cnt == 0
            and ambiguous_cnt == 0
        )
        non_conflicting_segs = [s for s in g.segments if (s.segment_id, s.sha256, s.sequence) not in conflict_seg_sigs]
        non_conflicting_existing = any(bool((s.existing_transcript or "").strip()) for s in non_conflicting_segs)
        # Apply the on-device phone-text fallback when export uses it (`scoped_cached is None`),
        # OR when a legacy cache retained zero turns and export emitted current phone text for
        # every non-conflicting visible clip (keeping `legacy_cache_unverified: true` separate).
        legacy_phone_fallback_complete = (
            bool(scoped_cached)
            and is_legacy_unverified
            and not bool(scoped_cached.get("cached_turns_retained", True))
            and scoped_has_utterances
            and all(
                bool(u.get("phone_fallback_only"))
                for u in (scoped_cached.get("utterances") or [])
                if isinstance(u, dict)
            )
            and g.all_segments_have_existing_transcript
        )
        group_seq_gaps = _detect_missing_sequence_gaps([g])
        visible_complete_transcript = (
            False
            if group_conflicts
            else (
                (combined_visible_complete or legacy_phone_fallback_complete)
                if scoped_cached is not None
                else g.all_segments_have_existing_transcript
            )
        )
        has_complete_transcript = visible_complete_transcript and not bool(group_seq_gaps)
        scoped_has_partial_verified_coverage = (
            scoped_cached is not None
            and is_readable_cached
            and not is_legacy_unverified
            and bool(uncached_vis)
            and int(scoped_cached.get("covered_visible_segment_count", 0)) > 0
        )
        has_partial_transcript = (not has_complete_transcript) and (
            visible_complete_transcript
            or (
                (scoped_has_utterances or scoped_has_partial_verified_coverage)
                if scoped_cached is not None
                else non_conflicting_existing
            )
        )
        duration_source = (
            scoped_cached
            if scoped_cached is not None
            else _build_verified_duration_timeline(raw_cached, g, fingerprint_cache=fp_cache)
        )
        entry_item: dict[str, Any] = {
            "group_id": g.group_id,
            "started_at": format_timestamp(g.started_at_ms, g.timezone_id),
            "duration_seconds": round(_effective_group_duration_seconds(g, duration_source), 1),
            "segments": len(g.segments),
            "markers": sum(len(s.markers) for s in non_conflicting_segs),
            "has_biometrics": any(s.biometrics is not None for s in non_conflicting_segs),
            "has_location": any(s.location is not None for s in non_conflicting_segs),
            "pending_audio_segments": len(g.pending_audio_segment_ids),
            "missing_audio_segments": len(g.missing_audio_segment_ids),
            "transcribed": has_complete_transcript,
            "partially_transcribed": has_partial_transcript,
            "speakers": scoped_cached.get("speaker_count") if (is_readable_cached and scoped_cached) else None,
        }
        if group_seq_gaps:
            entry_item["missing_sequence_gaps"] = group_seq_gaps
        if has_complete_transcript and not scoped_has_utterances and is_readable_cached and scoped_cached is not None:
            entry_item["no_speech_detected"] = True
        if is_legacy_unverified:
            entry_item["legacy_cache_unverified"] = True
        if group_conflicts:
            entry_item["has_conflicting_copies"] = True
            entry_item["conflicting_segments"] = conflict_seg_ids
            entry_item["conflict_details"] = group_conflicts
        items.append(entry_item)
    print(json.dumps(items, ensure_ascii=False, indent=2))
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    dirs = _parse_dirs(args.dir)
    cache_dir = default_transcript_cache_dir()
    overlap_dir = _cache_dir_overlaps_source_dirs(cache_dir, dirs)
    if overlap_dir is not None:
        print(
            json.dumps(
                {
                    "error": (
                        f"Refusing to write transcript cache inside or overlapping read-only recording source "
                        f"directory (`RFA_TRANSCRIPTS_DIR={cache_dir}` overlaps `{overlap_dir}`). "
                        "Point `RFA_TRANSCRIPTS_DIR` to a separate cache directory outside sync folders."
                    )
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    rebuild_embeddings = bool(getattr(args, "rebuild_embeddings", False))
    if rebuild_embeddings and args.no_diarize:
        print(
            json.dumps(
                {"error": "`--rebuild-embeddings` cannot be combined with `--no-diarize`."},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    if rebuild_embeddings and args.force:
        print(
            json.dumps(
                {
                    "error": (
                        "`--rebuild-embeddings` cannot be combined with `--force` "
                        "(`--rebuild-embeddings` preserves cached segment-membership verification, whereas `--force` bypasses it). "
                        "Use `--rebuild-embeddings` for a safe voiceprint rebuild, or `--force` alone to intentionally overwrite the cache."
                    )
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    fp_cache: dict[tuple[str, str], Any] = {}
    groups, stats = discover_groups(dirs, fingerprint_cache=fp_cache)
    overlap_walked = _cache_dir_overlaps_source_dirs(
        cache_dir, list(stats["scanned_dirs"]) + list(stats["walked_roots"])
    )
    if overlap_walked is not None:
        print(
            json.dumps(
                {
                    "error": (
                        f"Refusing to write transcript cache inside or overlapping read-only recording source "
                        f"directory (`RFA_TRANSCRIPTS_DIR={cache_dir}` overlaps `{overlap_walked}`). "
                        "Point `RFA_TRANSCRIPTS_DIR` to a separate cache directory outside sync folders."
                    )
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1
    inventory_complete = _is_inventory_complete(groups, stats)
    # Build recovery/pinned selection paths strictly from the scan-time root mapping captured
    # during `discover_groups` (resolved path for each available root; original requested path
    # for each unavailable root or dangling symlink) without re-resolving symlinks post-scan.
    pinned_selection_dirs: list[str] = list(stats.get("scan_time_roots") or [])
    if not pinned_selection_dirs:
        pinned_selection_dirs = [str(d) for d in dirs]
    pinned_dir_flags_hint = " ".join(f"--dir {shlex.quote(d)}" for d in pinned_selection_dirs)
    pinned_dir_part = f"{pinned_dir_flags_hint} " if pinned_dir_flags_hint else ""

    # Record all paths attached to ANY discovered group BEFORE `--date`/`--group`/`--limit`
    # filtering so `--limit` batches never misclassify an older group's attached file as a
    # pre-group discovery failure while STILL surfacing ungrouped corrupt files/dirs.
    all_discovered_group_paths: set[str] = set()
    for grp in groups:
        for seg in grp.segments:
            for ref_p in (
                seg.manifest_path,
                *seg.alternate_manifest_paths,
                seg.audio_path,
                *seg.alternate_audio_paths,
                seg.zip_packet_path,
                *(zp for zp, _ in seg.alternate_zip_sources),
                seg.transcript_source_path,
            ):
                if ref_p is not None:
                    all_discovered_group_paths.add(str(ref_p))
            for attr_p in seg.attributed_error_paths:
                if attr_p:
                    all_discovered_group_paths.add(attr_p)

    all_discovered_groups = list(groups)
    if args.date:
        groups = [g for g in groups if g.local_date_str() == args.date]
    if args.group is not None:
        raw_target_group = args.group.strip()
        target_group = raw_target_group.lower()
        if not target_group:
            print(
                json.dumps(
                    {"error": f"Invalid --group value {args.group!r}: expected a non-empty group ID or prefix."},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 1
        exact_cached_target, exact_cached_digest = _load_cached_transcript_with_digest(cache_dir, target_group)
        if (
            exact_cached_target is None
            and exact_cached_digest in (None, _CACHE_DIGEST_UNRELATED)
            and raw_target_group != target_group
        ):
            alt_target, alt_digest = _load_cached_transcript_with_digest(cache_dir, raw_target_group)
            if alt_target is not None or alt_digest not in (None, _CACHE_DIGEST_UNRELATED):
                exact_cached_target, exact_cached_digest = alt_target, alt_digest
        # Resolve exact group IDs against ALL discovered groups BEFORE applying `--date` so an
        # exact match on another date never silently degenerates into a prefix match on a different
        # recording (e.g. `--group meeting --date Tuesday` hitting `meeting-notes`).
        all_exact_matches = [g for g in all_discovered_groups if g.group_id == target_group]
        exact_matches = [g for g in all_exact_matches if not args.date or g.local_date_str() == args.date]
        if exact_matches:
            groups = exact_matches
        elif all_exact_matches:
            if (
                rebuild_embeddings
                or exact_cached_target is not None
                or (exact_cached_digest is not None and exact_cached_digest is not _CACHE_DIGEST_UNRELATED)
            ):
                print(
                    json.dumps(
                        {
                            "error": (
                                f"Requested group '{raw_target_group}' exists in the selected source directories "
                                f"on another date and does not match --date '{args.date}'. "
                                "Refusing to substitute another recording via prefix match."
                            )
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                )
                return 1
            groups = []
        elif exact_cached_target is not None or (
            exact_cached_digest is not None and exact_cached_digest is not _CACHE_DIGEST_UNRELATED
        ):
            if isinstance(exact_cached_digest, _MalformedCacheDigest):
                err_msg = (
                    f"Requested cached group '{raw_target_group}' has a malformed cache file AND is not currently "
                    "visible in the selected source directories (it may be evicted, offline, or outside `--dir`/`--date`). "
                    "Refusing to substitute another group; restore the source directory before running `--force` repair."
                )
            elif exact_cached_digest is _CACHE_DIGEST_UNREADABLE:
                err_msg = (
                    f"Requested cached group '{raw_target_group}' could not be read from cache AND is not currently "
                    "visible in the selected source directories. Refusing to substitute another group."
                )
            else:
                err_msg = (
                    f"Requested cached group '{raw_target_group}' is not currently visible in the selected "
                    "source directories (it may be evicted, offline, or outside `--dir`/`--date`). "
                    "Run `check` to inspect directory availability instead of substituting another group."
                )
            print(
                json.dumps({"error": err_msg}, ensure_ascii=False),
                file=sys.stderr,
            )
            return 1
        else:
            prefix_matches = [g for g in groups if g.group_id.startswith(target_group)]
            if args.force or rebuild_embeddings:
                try:
                    cached_prefix_matches = _find_cached_group_ids(cache_dir, raw_target_group)
                except OSError as exc:
                    print(
                        json.dumps(
                            {
                                "error": (
                                    f"Could not enumerate transcript cache directory '{cache_dir}' to resolve "
                                    f"--group prefix '{raw_target_group}' safely ({exc}). "
                                    "Fix cache directory permissions or pass the exact full group ID."
                                )
                            },
                            ensure_ascii=False,
                        ),
                        file=sys.stderr,
                    )
                    return 1
                visible_ids = {g.group_id for g in prefix_matches}
                cached_ids = {cid.lower(): cid for cid in cached_prefix_matches}
                all_candidate_ids = sorted(visible_ids | set(cached_ids.keys()))
                mode_flag = "--rebuild-embeddings" if rebuild_embeddings else "--force"
                if len(all_candidate_ids) > 1:
                    print(
                        json.dumps(
                            {
                                "error": (
                                    f"Ambiguous --group prefix '{args.group}' matched {len(all_candidate_ids)} groups "
                                    f"(including cached/offline groups) under {mode_flag} ({', '.join(all_candidate_ids[:5])}). "
                                    "Pass the exact full group ID."
                                )
                            },
                            ensure_ascii=False,
                        ),
                        file=sys.stderr,
                    )
                    return 1
                if len(cached_prefix_matches) == 1 and cached_prefix_matches[0].lower() not in visible_ids:
                    print(
                        json.dumps(
                            {
                                "error": (
                                    f"Requested cached group '{cached_prefix_matches[0]}' (matched by --group '{raw_target_group}') "
                                    "is not currently visible in the selected source directories (it may be evicted, offline, "
                                    "or outside `--dir`/`--date`). Run `check` to inspect directory availability."
                                )
                            },
                            ensure_ascii=False,
                        ),
                        file=sys.stderr,
                    )
                    return 1
            if rebuild_embeddings and not prefix_matches:
                print(
                    json.dumps(
                        {
                            "error": (
                                f"No visible recording group matched --group '{raw_target_group}' for "
                                "`--rebuild-embeddings` in the selected source directories. "
                                "Verify `--dir`/`--date` and run `check` to confirm recordings are local/downloaded."
                            )
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                )
                return 1
            groups = prefix_matches
    if args.limit and args.limit > 0:
        groups = groups[-args.limit :]

    if args.sim_threshold is not None and not _is_valid_sim_threshold(args.sim_threshold):
        print(
            json.dumps({"error": f"Invalid --sim-threshold {args.sim_threshold!r}: expected a finite float in [-1.0, 1.0]."}),
            file=sys.stderr,
        )
        return 1

    models_dir_path = Path(args.models_dir) if args.models_dir else None
    models_status = resolve_model_paths(models_dir_path)
    pipeline = LocalAudioPipeline(
        models_dir_path,
        enable_diarization=not args.no_diarize,
        num_threads=args.threads,
        sim_threshold=float(args.sim_threshold) if args.sim_threshold is not None else DEFAULT_SIM_THRESHOLD,
        num_speakers=args.num_speakers,
    )

    walked_roots = _NormalizedPathSet(
        stats["walked_roots"],
        pinned_roots=stats.get("walked_root_identities") or (),
    )
    incomplete_paths = _incomplete_path_set_from_stats(stats)
    hashless_conflicts_by_group: dict[str, list[dict[str, str]]] = stats.get("hashless_conflict_groups") or {}
    processed = 0
    skipped = 0
    deferred_pending_audio: list[dict[str, Any]] = []
    failed_embedding_rebuilds: list[dict[str, Any]] = []
    explicit_group_rebuild = bool(rebuild_embeddings and args.group is not None)

    def _record_group_deferral(item: dict[str, Any], *, rebuild_failure: bool = False) -> None:
        if rebuild_failure or explicit_group_rebuild:
            if rebuild_embeddings and not item.get("embeddings_not_rebuilt"):
                item = dict(item, embeddings_not_rebuilt=True)
            failed_embedding_rebuilds.append(item)
        else:
            deferred_pending_audio.append(item)

    for g in groups:
        dup_group_sigs = _duplicate_signatures_in_group(g)
        hashless_id_counts: dict[str, int] = {}
        for seg in g.segments:
            if not seg.sha256:
                hashless_id_counts[seg.segment_id] = hashless_id_counts.get(seg.segment_id, 0) + 1
        dup_hashless_ids = {sid for sid, cnt in hashless_id_counts.items() if cnt > 1}
        discovery_conflicts = hashless_conflicts_by_group.get(g.group_id, [])
        if dup_group_sigs or dup_hashless_ids or discovery_conflicts:
            conflict_items: list[dict[str, Any]] = list(discovery_conflicts)
            seen_conflict_keys = {(c.get("segment_id"), c.get("path"), c.get("reason")) for c in conflict_items}
            for seg in g.segments:
                if (seg.segment_id, seg.sha256, seg.sequence) in dup_group_sigs or (
                    not seg.sha256 and seg.segment_id in dup_hashless_ids
                ):
                    item = {
                        "segment_id": seg.segment_id,
                        "path": str(seg.manifest_path or seg.audio_path or seg.segment_id),
                        "reason": "conflicting_duplicate_segment_signature",
                    }
                    ck = (item["segment_id"], item["path"], item["reason"])
                    if ck not in seen_conflict_keys:
                        seen_conflict_keys.add(ck)
                        conflict_items.append(item)
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": conflict_items,
                }
            )
            bad_paths = ", ".join(str(c.get("path") or c.get("segment_id")) for c in conflict_items[:3])
            print(
                f"Deferred {g.group_id[:8]}: conflicting hashless segment(s) across sync roots or audio copies "
                f"({bad_paths}); select a single --dir or resolve the conflicting files before running `transcribe`.",
                file=sys.stderr,
            )
            continue
        existing_embeddings: list[Any] | None = None
        embeddings_loaded = False
        if rebuild_embeddings:
            existing_cached, existing_embeddings, existing_cached_digest = _load_cached_transcript_and_embeddings_with_digest(
                cache_dir, g.group_id
            )
            embeddings_loaded = True
            needs_embedding_rebuild = (
                existing_embeddings is None
                or (isinstance(existing_cached, dict) and bool(existing_cached.get("embeddings_incomplete")))
                or (
                    isinstance(existing_cached, dict)
                    and isinstance(existing_cached.get("utterances"), list)
                    and _has_missing_eligible_speech_embedding(
                        existing_cached.get("utterances") or [],
                        existing_embeddings,
                    )
                )
            )
        else:
            existing_cached, existing_cached_digest = _load_cached_transcript_with_digest(cache_dir, g.group_id)
            needs_embedding_rebuild = False
        if existing_cached_digest is _CACHE_DIGEST_UNRELATED:
            colliding_cache_path = cache_dir / f"{_cache_stem_for_group_id(g.group_id)}.json"
            if not colliding_cache_path.is_file():
                legacy_cand = _legacy_single_component_cache_path(cache_dir, g.group_id, ".json")
                if legacy_cand is not None and legacy_cand.is_file():
                    colliding_cache_path = legacy_cand
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(colliding_cache_path),
                            "reason": "unrelated_cache_file_collision",
                        }
                    ],
                },
                rebuild_failure=bool(needs_embedding_rebuild),
            )
            print(
                f"Deferred {g.group_id[:8]}: unrelated JSON file '{colliding_cache_path}' occupies the transcript cache path; "
                "refusing to overwrite it. Move or rename that file, or choose a separate `RFA_TRANSCRIPTS_DIR` "
                "before rerunning `transcribe`.",
                file=sys.stderr,
            )
            continue
        if existing_cached_digest is _CACHE_DIGEST_UNREADABLE:
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(cache_dir),
                            "reason": "unreadable_cache_file",
                        }
                    ],
                },
                rebuild_failure=bool(needs_embedding_rebuild),
            )
            print(
                f"Deferred {g.group_id[:8]}: existing transcript cache in {cache_dir} could not be read "
                "(permission error, I/O error, or non-file obstacle); repair permissions or inspect "
                f"{cache_dir} before rerunning `transcribe`.",
                file=sys.stderr,
            )
            continue
        if isinstance(existing_cached_digest, _MalformedCacheDigest) and not args.force:
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(cache_dir),
                            "reason": "malformed_cache_file",
                        }
                    ],
                },
                rebuild_failure=bool(needs_embedding_rebuild),
            )
            print(
                f"Deferred {g.group_id[:8]}: existing transcript cache in {cache_dir} contains malformed JSON; "
                f"inspect it or rerun with `transcribe {pinned_dir_part}--force --group={shlex.quote(g.group_id)}` to rebuild.",
                file=sys.stderr,
            )
            continue
        if isinstance(existing_cached, dict) and not _is_owned_transcript_cache_dict(
            existing_cached, g.group_id, for_overwrite=True
        ):
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(cache_dir),
                            "reason": "unowned_cache_file",
                        }
                    ],
                },
                rebuild_failure=bool(needs_embedding_rebuild),
            )
            print(
                f"Deferred {g.group_id[:8]}: existing JSON in {cache_dir} lacks matching RFA cache ownership "
                f"(`group_id`); refusing to overwrite a potentially unrelated file. Inspect or move it before rerunning.",
                file=sys.stderr,
            )
            continue
        if needs_embedding_rebuild:
            blocking_emb = _blocking_unowned_embeddings_sidecar(cache_dir, g.group_id)
            if blocking_emb is not None:
                _record_group_deferral(
                    {
                        "group_id": g.group_id,
                        "embeddings_not_rebuilt": True,
                        "reason": "unreadable_embeddings_sidecar",
                        "path": str(blocking_emb),
                    },
                    rebuild_failure=True,
                )
                print(
                    f"Deferred {g.group_id[:8]}: existing embeddings sidecar '{blocking_emb}' is unreadable, "
                    "corrupted, or unowned; refusing to overwrite it. Inspect or move aside that file before "
                    "rerunning `--rebuild-embeddings`.",
                    file=sys.stderr,
                )
                continue
        audio_replaced_in_place = False
        if not args.force:
            if not needs_embedding_rebuild and _is_complete_cached_transcript(
                existing_cached,
                g,
                include_existing=args.include_existing,
                scanned_dirs=walked_roots,
                incomplete_paths=incomplete_paths,
                fingerprint_cache=fp_cache,
            ):
                # When `--include-existing` reuses an ASR cache originally created in default mode,
                # scope the persisted override strictly to the selected visible segments; only set
                # the group-wide `include_existing: True` flag when the selection covers the whole cache.
                override_conflict = False
                if (
                    args.include_existing
                    and isinstance(existing_cached, dict)
                    and not bool(existing_cached.get("include_existing", False))
                ):
                    visible_sigs = {(s.segment_id, s.sha256, s.sequence) for s in g.segments}
                    stored_sigs = _signature_tuples(existing_cached.get("source_segments")) or set()
                    updated_override = dict(existing_cached)
                    try:
                        if stored_sigs and stored_sigs.issubset(visible_sigs):
                            updated_override["include_existing"] = True
                            save_cached_transcript(
                                cache_dir,
                                g.group_id,
                                updated_override,
                                source_dirs=dirs,
                                expected_cache_digest=existing_cached_digest,
                            )
                        else:
                            prior_overrides = _signature_tuples(existing_cached.get("asr_override_signatures")) or set()
                            merged_overrides = sorted(prior_overrides | visible_sigs)
                            if merged_overrides != sorted(prior_overrides):
                                updated_override["asr_override_signatures"] = [
                                    {"segment_id": sid, "sha256": sha, "sequence": seq}
                                    for sid, sha, seq in merged_overrides
                                ]
                                save_cached_transcript(
                                    cache_dir,
                                    g.group_id,
                                    updated_override,
                                    source_dirs=dirs,
                                    expected_cache_digest=existing_cached_digest,
                                )
                    except ValueError as exc:
                        override_conflict = True
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "pending_audio_segments": [],
                                "missing_audio_segments": [],
                                "corrupted_audio_segments": [
                                    {
                                        "segment_id": g.group_id,
                                        "path": str(cache_dir),
                                        "reason": "unowned_cache_file",
                                    }
                                ],
                            }
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: {exc} Preserved existing file on disk.",
                            file=sys.stderr,
                        )
                    except CacheConflictError as exc:
                        override_conflict = True
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "pending_audio_segments": [],
                                "missing_audio_segments": [],
                                "corrupted_audio_segments": [
                                    {
                                        "segment_id": g.group_id,
                                        "path": str(cache_dir),
                                        "reason": "concurrent_cache_modification",
                                    }
                                ],
                            }
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: {exc} Rerun `transcribe` to apply `--include-existing` metadata.",
                            file=sys.stderr,
                        )
                    except OSError as exc:
                        override_conflict = True
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "pending_audio_segments": [],
                                "missing_audio_segments": [],
                                "corrupted_audio_segments": [
                                    {
                                        "segment_id": g.group_id,
                                        "path": str(getattr(exc, "filename", None) or cache_dir),
                                        "reason": _classify_os_error(exc),
                                        "error": str(exc),
                                    }
                                ],
                            },
                            rebuild_failure=bool(rebuild_embeddings),
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: failed to update transcript cache metadata ({exc}); continuing remaining groups.",
                            file=sys.stderr,
                        )
                if not override_conflict:
                    skipped += 1
                continue
            if g.all_segments_have_existing_transcript and not args.include_existing and not needs_embedding_rebuild:
                # Preserve non-empty legacy (pre-`source_segments`) acoustic caches & embeddings
                # during normal upgrades rather than replacing them with a text-only cache without
                # `--force`. For uncached phone-text-only groups, still build a text-only timeline
                # cache when any segment lacks `endedAt` and has local audio to probe its duration.
                has_legacy_utts = (
                    isinstance(existing_cached, dict)
                    and not bool(existing_cached.get("incomplete"))
                    and "source_segments" not in existing_cached
                    and isinstance(existing_cached.get("utterances"), list)
                    and any(isinstance(u, dict) for u in existing_cached["utterances"])
                )
                needs_duration_probe = any(
                    s.duration_seconds <= 0 and bool(_all_local_audio_stamps(s))
                    for s in g.segments
                )
                if (existing_cached is None and not needs_duration_probe) or has_legacy_utts:
                    skipped += 1
                    continue
            # Preservation guard: never overwrite an existing complete cache when some
            # previously cached segment IDs or distinct SHA versions are absent locally or live
            # in an unselected sync root (or when a legacy pre-`source_segments` cache cannot
            # have its full coverage verified).
            if isinstance(existing_cached, dict) and not bool(existing_cached.get("incomplete")):
                current_ids = {s.segment_id for s in g.segments}
                stored_sig = (
                    _signature_tuples(existing_cached.get("source_segments"))
                    if "source_segments" in existing_cached
                    else None
                )
                if stored_sig is not None:
                    stored_manifest_paths: dict[tuple[str, str, int], list[str]] = {}
                    stored_content_shas: dict[tuple[str, str, int], set[str]] = {}
                    raw_src_segs = existing_cached.get("source_segments")
                    if isinstance(raw_src_segs, list):
                        for item in raw_src_segs:
                            if not isinstance(item, dict):
                                continue
                            sid = item.get("segment_id")
                            sha = item.get("sha256")
                            seq = item.get("sequence")
                            if not (isinstance(sid, str) and isinstance(sha, str) and isinstance(seq, int)):
                                continue
                            sig_k = (sid, sha, seq)
                            paths_for_sig: list[str] = []
                            mpath = item.get("source_manifest_path")
                            if isinstance(mpath, str) and mpath.strip():
                                norm_mp = _normalize_entry_path(mpath)
                                if norm_mp:
                                    paths_for_sig.append(norm_mp)
                            mpaths = item.get("source_manifest_paths")
                            if isinstance(mpaths, list):
                                for mp in mpaths:
                                    if isinstance(mp, str) and mp.strip():
                                        norm_mp = _normalize_entry_path(mp)
                                        if norm_mp and norm_mp not in paths_for_sig:
                                            paths_for_sig.append(norm_mp)
                            if paths_for_sig:
                                stored_manifest_paths[sig_k] = paths_for_sig
                            csha = item.get("audio_content_sha256")
                            if isinstance(csha, str) and csha.strip():
                                stored_content_shas.setdefault(sig_k, set()).add(csha.strip().lower())
                    raw_tl_segs = existing_cached.get("timeline_segments")
                    if isinstance(raw_tl_segs, list):
                        for item in raw_tl_segs:
                            if not isinstance(item, dict):
                                continue
                            sid = item.get("segment_id")
                            sha = item.get("sha256")
                            seq = item.get("sequence")
                            csha = item.get("audio_content_sha256")
                            if (
                                isinstance(sid, str)
                                and isinstance(sha, str)
                                and isinstance(seq, int)
                                and isinstance(csha, str)
                                and csha.strip()
                            ):
                                stored_content_shas.setdefault((sid, sha, seq), set()).add(csha.strip().lower())
                    stored_by_id: dict[str, set[tuple[str, str, int]]] = {}
                    for sig_t in stored_sig:
                        stored_by_id.setdefault(sig_t[0], set()).add(sig_t)
                    current_by_id: dict[str, set[tuple[str, str, int]]] = {}
                    current_segs_by_id: dict[str, list[SegmentRecord]] = {}
                    current_manifest_paths_by_id: dict[str, set[str]] = {}
                    for s in g.segments:
                        current_by_id.setdefault(s.segment_id, set()).add((s.segment_id, s.sha256, s.sequence))
                        current_segs_by_id.setdefault(s.segment_id, []).append(s)
                        for mp in [s.manifest_path] + list(s.alternate_manifest_paths):
                            if mp is not None:
                                norm_mp = _normalize_entry_path(mp)
                                if norm_mp:
                                    current_manifest_paths_by_id.setdefault(s.segment_id, set()).add(norm_mp)
                    missing_cached_ids: list[str] = []

                    def _is_in_place_verified(seg_id_key: str, sig_key: tuple[str, str, int]) -> bool:
                        orig_paths = stored_manifest_paths.get(sig_key, [])
                        cur_paths = current_manifest_paths_by_id.get(seg_id_key, set())
                        if not (
                            inventory_complete
                            and bool(orig_paths)
                            and all(
                                _is_normalized_path_within_set(p, walked_roots)
                                and not _is_normalized_path_within_set(p, incomplete_paths)
                                for p in orig_paths
                            )
                        ):
                            return False
                        if not _same_directory_entry_paths(orig_paths, cur_paths):
                            return False
                        cur_segs = current_segs_by_id.get(seg_id_key, [])
                        if not cur_segs:
                            return False
                        for cs in cur_segs:
                            if cs.sha256:
                                cshas = _all_audio_content_sha256s_for_seg(cs, fingerprint_cache=fp_cache)
                                if cs.sha256 not in cshas:
                                    return False
                            else:
                                sole_cs, cs_conflict = _single_verified_audio_content_sha256(
                                    cs, fingerprint_cache=fp_cache
                                )
                                if cs_conflict or sole_cs is None:
                                    return False
                        return True

                    def _verified_content_shas_for_hashless_match(seg_id_key: str) -> set[str]:
                        """Return verified audio identity digests for `seg_id_key` without letting a
                        stale local audio file satisfy a replacement manifest declaring a different sha256."""
                        matched: set[str] = set()
                        for cs in current_segs_by_id.get(seg_id_key, []):
                            if cs.sha256:
                                cshas = _all_audio_content_sha256s_for_seg(cs, fingerprint_cache=fp_cache)
                                if cshas and cs.sha256 not in cshas:
                                    # Materialized local audio disagrees with the manifest's declared
                                    # digest (e.g. replacement manifest synced before its audio): refuse
                                    # to treat stale disk bytes as a content match.
                                    return set()
                                matched.add(cs.sha256)
                            else:
                                sole_cs, cs_conflict = _single_verified_audio_content_sha256(
                                    cs, fingerprint_cache=fp_cache
                                )
                                if cs_conflict:
                                    return set()
                                if sole_cs:
                                    matched.add(sole_cs)
                        return matched

                    stored_tl_by_sig, stored_tl_by_id, stored_multi_sig_ids = _timeline_index(
                        existing_cached, stored_sig
                    )
                    stored_reused_sigs, stored_reused_ids, stored_reused_hashes_by_sig = _reused_signatures_index(
                        existing_cached, stored_tl_by_sig, stored_tl_by_id, stored_multi_sig_ids
                    )
                    stored_reused_hashes = (
                        existing_cached.get("reused_existing_hashes")
                        if isinstance(existing_cached.get("reused_existing_hashes"), dict)
                        else {}
                    )

                    def _is_unchanged_reused_hashless_phone_text(
                        seg_id_key: str, sig_key: tuple[str, str, int]
                    ) -> bool:
                        """Allow refreshing a group when a previously cached hashless phone-text segment
                        keeps its exact signature, manifest provenance, and text hash (so refresh reuses
                        phone text without needing cloud-only audio), while keeping strict checks for ASR."""
                        if args.include_existing or sig_key[1]:
                            return False
                        tl_entry = stored_tl_by_sig.get(sig_key)
                        if tl_entry is None and seg_id_key not in stored_multi_sig_ids:
                            tl_entry = stored_tl_by_id.get(seg_id_key)
                        if sig_key in stored_reused_sigs:
                            was_reused = True
                        elif isinstance(tl_entry, dict) and isinstance(tl_entry.get("source"), str):
                            was_reused = tl_entry.get("source") == "existing"
                        elif seg_id_key not in stored_multi_sig_ids:
                            was_reused = seg_id_key in stored_reused_ids
                        else:
                            was_reused = False
                        if not was_reused:
                            return False
                        expected_hash: str | None = None
                        if isinstance(tl_entry, dict) and isinstance(tl_entry.get("existing_text_sha256"), str):
                            expected_hash = tl_entry["existing_text_sha256"]
                        elif _sig_key(*sig_key) in stored_reused_hashes_by_sig:
                            expected_hash = stored_reused_hashes_by_sig[_sig_key(*sig_key)]
                        elif seg_id_key not in stored_multi_sig_ids and isinstance(
                            stored_reused_hashes.get(seg_id_key), str
                        ):
                            expected_hash = stored_reused_hashes[seg_id_key]
                        if not isinstance(expected_hash, str) or not expected_hash:
                            return False
                        orig_paths = stored_manifest_paths.get(sig_key, [])
                        if not orig_paths:
                            return False
                        v_cshas = stored_content_shas.get(sig_key, set())
                        for cs in current_segs_by_id.get(seg_id_key, []):
                            if (cs.segment_id, cs.sha256, cs.sequence) != sig_key:
                                continue
                            cur_txt = (cs.existing_transcript or "").strip()
                            if not cur_txt or _text_sha256_short(cur_txt) != expected_hash:
                                continue
                            cs_paths = {
                                norm_mp
                                for mp in ([cs.manifest_path] + list(cs.alternate_manifest_paths))
                                if mp is not None and (norm_mp := _normalize_entry_path(mp))
                            }
                            if not _same_directory_entry_paths(orig_paths, cs_paths):
                                continue
                            sole_cs, cs_conflict = _single_verified_audio_content_sha256(
                                cs, fingerprint_cache=fp_cache
                            )
                            if cs_conflict:
                                return False
                            if v_cshas and sole_cs is not None and sole_cs not in v_cshas:
                                return False
                            return True
                        return False

                    for sid, s_versions in sorted(stored_by_id.items()):
                        cur_versions = current_by_id.get(sid, set())
                        if not cur_versions:
                            missing_cached_ids.append(sid)
                        else:
                            stored_shas = {sha for _, sha, _ in s_versions if sha}
                            cur_shas = {sha for _, sha, _ in cur_versions if sha}
                            cur_hashless_cshas: set[str] = set()
                            if stored_shas and bool(stored_shas - cur_shas):
                                for cs in current_segs_by_id.get(sid, []):
                                    if cs.sha256:
                                        continue
                                    sole_cs, cs_conflict = _single_verified_audio_content_sha256(
                                        cs, fingerprint_cache=fp_cache
                                    )
                                    if not cs_conflict and sole_cs:
                                        cur_hashless_cshas.add(sole_cs)
                            effective_cur_shas = cur_shas | cur_hashless_cshas
                            if len(s_versions) > 1:
                                hashless_mismatch = False
                                verified_cur_for_hashless: set[str] | None = None
                                for v_sig in s_versions:
                                    if v_sig[1]:
                                        continue
                                    v_cshas = stored_content_shas.get(v_sig, set())
                                    if verified_cur_for_hashless is None:
                                        verified_cur_for_hashless = _verified_content_shas_for_hashless_match(sid)
                                    if (
                                        not (v_cshas and bool(v_cshas & verified_cur_for_hashless))
                                        and not _is_unchanged_reused_hashless_phone_text(sid, v_sig)
                                    ):
                                        if rebuild_embeddings or not _is_in_place_verified(sid, v_sig):
                                            hashless_mismatch = True
                                            break
                                        audio_replaced_in_place = True
                                if (
                                    (stored_shas and bool(stored_shas - effective_cur_shas))
                                    or len(cur_versions) < len(s_versions)
                                    or hashless_mismatch
                                ):
                                    missing_cached_ids.append(sid)
                            elif stored_shas and bool(stored_shas - effective_cur_shas):
                                # A different nonempty SHA (or unverified/missing hashless audio) is
                                # a distinct version under ID+SHA identity. Allow in-place replacement
                                # without `--force` ONLY for ordinary refreshes when inventory is
                                # complete, every originally cached manifest path was cleanly scanned,
                                # and the current version lives at the SAME manifest path; embedding
                                # rebuilds strictly require the cached audio content identity.
                                sole_sig = next(iter(s_versions))
                                if rebuild_embeddings or not _is_in_place_verified(sid, sole_sig):
                                    missing_cached_ids.append(sid)
                                else:
                                    audio_replaced_in_place = True
                            elif not stored_shas:
                                # Hashless cached segment (`sha256 == ""`): preserve another root's
                                # cache unless the current segment matches the stored audio content
                                # fingerprint (with materialized audio agreeing with any declared
                                # `sha256`), is an unchanged reused phone-text segment from the same
                                # manifest, OR (during ordinary refresh only) is verified as an in-place
                                # edit of the original manifest.
                                sole_sig = next(iter(s_versions))
                                v_cshas = stored_content_shas.get(sole_sig, set())
                                verified_cur_for_hashless = _verified_content_shas_for_hashless_match(sid)
                                content_matched = bool(v_cshas) and bool(v_cshas & verified_cur_for_hashless)
                                if (
                                    not content_matched
                                    and not _is_unchanged_reused_hashless_phone_text(sid, sole_sig)
                                ):
                                    if rebuild_embeddings or not _is_in_place_verified(sid, sole_sig):
                                        missing_cached_ids.append(sid)
                                    else:
                                        audio_replaced_in_place = True
                    if missing_cached_ids:
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "missing_previously_cached_segments": missing_cached_ids,
                            }
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: {len(missing_cached_ids)} previously cached segment(s) are not "
                            "currently local; preserving existing transcript cache until all segments are downloaded "
                            "(or pass --force to replace).",
                            file=sys.stderr,
                        )
                        continue
                else:
                    legacy_ids = _extract_utterance_segment_ids(existing_cached)
                    missing_legacy_ids = sorted(legacy_ids - current_ids)
                    if missing_legacy_ids:
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "missing_previously_cached_segments": missing_legacy_ids,
                                "legacy_cache": True,
                            }
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: legacy cache references {len(missing_legacy_ids)} segment(s) "
                            "not currently local; preserving existing transcript cache until all segments are downloaded "
                            "(or pass --force to replace).",
                            file=sys.stderr,
                        )
                        continue
                    has_legacy_turns = isinstance(existing_cached.get("utterances"), list) and any(
                        isinstance(u, dict) for u in existing_cached["utterances"]
                    )
                    if has_legacy_turns:
                        # A non-empty legacy cache lacks `source_segments` SHA/manifest provenance,
                        # so matching segment IDs alone cannot verify that the selected `--dir`
                        # contains the same audio version that built the cache. Preserve it unless
                        # the caller explicitly passes `--force`.
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "unverified_legacy_cache": True,
                                "legacy_cache": True,
                            }
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: preserving non-empty legacy transcript cache & embeddings "
                            "whose source audio identity cannot be verified without `source_segments` "
                            "(pass --force with the original --dir to rebuild).",
                            file=sys.stderr,
                        )
                        continue
                    if not inventory_complete:
                        _record_group_deferral(
                            {
                                "group_id": g.group_id,
                                "unverified_legacy_cache": True,
                            }
                        )
                        print(
                            f"Deferred {g.group_id[:8]}: preserving legacy transcript cache while sync inventory is "
                            "incomplete (cloud-only or unreadable files present); resolve them first or pass --force.",
                            file=sys.stderr,
                        )
                        continue
        # Preserve explicit `--include-existing` ASR overrides on previously verified segments
        # when refreshing a group after new segments arrive under default options.
        preserved_asr_sigs: set[tuple[str, str, int]] = set()
        if (
            not args.force
            and not args.include_existing
            and isinstance(existing_cached, dict)
            and not bool(existing_cached.get("incomplete"))
            and "source_segments" in existing_cached
        ):
            verified_asr_sigs = (
                _verified_cached_segment_signatures(
                    existing_cached,
                    g,
                    include_existing=True,
                    scanned_dirs=walked_roots,
                    incomplete_paths=incomplete_paths,
                    fingerprint_cache=fp_cache,
                )
                or set()
            )
            stored_sigs_for_ovr = _signature_tuples(existing_cached.get("source_segments")) or set()
            tl_by_sig_ovr, tl_by_id_ovr, multi_sig_ovr = _timeline_index(existing_cached, stored_sigs_for_ovr)
            if bool(existing_cached.get("include_existing", False)):
                reused_sigs_ovr, _, _ = _reused_signatures_index(
                    existing_cached, tl_by_sig_ovr, tl_by_id_ovr, multi_sig_ovr
                )
                cached_override_sigs = stored_sigs_for_ovr - reused_sigs_ovr
                preserved_asr_sigs = set(verified_asr_sigs)
            else:
                prior_overrides = _signature_tuples(existing_cached.get("asr_override_signatures")) or set()
                cached_override_sigs = prior_overrides
                preserved_asr_sigs = verified_asr_sigs & prior_overrides

            # Carry explicit ASR overrides across playback-order (`sequence`-only) edits and
            # hashless <-> declared-SHA manifest transitions when the segment ID and verified
            # audio digest (declared `sha256` or cached `audio_content_sha256`) match unambiguously
            # without a colliding non-override copy. Skip completely when there are no cached
            # overrides, and pre-index `source_segments` content digests in O(N) when there are.
            unverifiable_hashless_overrides: list[str] = []
            if cached_override_sigs:
                source_csha_by_sig: dict[tuple[str, str, int], str] = {}
                raw_src_ovr = existing_cached.get("source_segments")
                if isinstance(raw_src_ovr, list):
                    for src_item in raw_src_ovr:
                        if not isinstance(src_item, dict):
                            continue
                        s_sid = src_item.get("segment_id")
                        s_sha = src_item.get("sha256")
                        s_seq = src_item.get("sequence")
                        s_csha = src_item.get("audio_content_sha256")
                        if (
                            isinstance(s_sid, str)
                            and isinstance(s_sha, str)
                            and isinstance(s_seq, int)
                            and not isinstance(s_seq, bool)
                            and isinstance(s_csha, str)
                            and s_csha.strip()
                        ):
                            sig_k = (s_sid.strip().lower(), s_sha.strip().lower(), s_seq)
                            source_csha_by_sig.setdefault(sig_k, s_csha.strip().lower())

                def _digests_for_cached_sig(c_sig: tuple[str, str, int]) -> set[str]:
                    c_sid, c_sha, _c_seq = c_sig
                    digests: set[str] = set()
                    if c_sha:
                        digests.add(c_sha)
                    c_tl = tl_by_sig_ovr.get(c_sig)
                    if c_tl is None and c_sid not in multi_sig_ovr:
                        c_tl = tl_by_id_ovr.get(c_sid)
                    c_csha: str | None = None
                    if isinstance(c_tl, dict) and isinstance(c_tl.get("audio_content_sha256"), str):
                        val = c_tl["audio_content_sha256"].strip().lower()
                        if val:
                            c_csha = val
                    if not c_csha:
                        c_csha = source_csha_by_sig.get(c_sig)
                    if c_csha:
                        digests.add(c_csha)
                    return digests

                non_override_id_digests: set[tuple[str, str]] = set()
                for n_sig in (stored_sigs_for_ovr - cached_override_sigs):
                    for d in _digests_for_cached_sig(n_sig):
                        non_override_id_digests.add((n_sig[0], d))

                override_id_digests: set[tuple[str, str]] = set()
                override_digests_by_id: dict[str, set[str]] = {}
                override_hashless_ids: set[str] = set()
                for o_sig in cached_override_sigs:
                    o_sid, o_sha, _o_seq = o_sig
                    if not o_sha:
                        override_hashless_ids.add(o_sid)
                    for d in _digests_for_cached_sig(o_sig):
                        if (o_sid, d) not in non_override_id_digests:
                            override_id_digests.add((o_sid, d))
                            override_digests_by_id.setdefault(o_sid, set()).add(d)

                # If a previously ASR-overridden hashless segment currently lacks materialized audio
                # (or has conflicting local audio candidates), its override cannot be verified or
                # safely re-transcribed. Defer refresh instead of silently downgrading the diarized
                # cache to phone text and removing embeddings without `--force`.
                for seg in g.segments:
                    sig_ovr = (seg.segment_id, seg.sha256, seg.sequence)
                    if sig_ovr in preserved_asr_sigs:
                        continue
                    if seg.sha256:
                        if (seg.segment_id, seg.sha256) in override_id_digests:
                            preserved_asr_sigs.add(sig_ovr)
                    elif (
                        sig_ovr in cached_override_sigs
                        or seg.segment_id in override_hashless_ids
                        or seg.segment_id in override_digests_by_id
                    ):
                        sole_csha, has_conflict = _single_verified_audio_content_sha256(
                            seg, fingerprint_cache=fp_cache
                        )
                        expected_digests = override_digests_by_id.get(seg.segment_id, set())
                        if not has_conflict and sole_csha is not None and sole_csha in expected_digests:
                            preserved_asr_sigs.add(sig_ovr)
                        elif has_conflict or sole_csha is None:
                            unverifiable_hashless_overrides.append(seg.segment_id)
            if unverifiable_hashless_overrides:
                _record_group_deferral(
                    {
                        "group_id": g.group_id,
                        "unverifiable_asr_override_segments": sorted(set(unverifiable_hashless_overrides)),
                    }
                )
                print(
                    f"Deferred {g.group_id[:8]}: {len(unverifiable_hashless_overrides)} previously ASR-overridden "
                    "hashless segment(s) lack verified unambiguous local audio to confirm or re-run ASR; "
                    "preserving existing diarized cache until audio is resolved (or pass --force).",
                    file=sys.stderr,
                )
                continue

        fallback_existing_texts = (
            _extract_verified_cached_existing_texts(
                existing_cached,
                g,
                scanned_dirs=walked_roots,
                incomplete_paths=incomplete_paths,
                fingerprint_cache=fp_cache,
            )
            if not args.include_existing
            else {}
        )
        fallback_existing_source_paths = (
            _extract_cached_existing_source_paths(existing_cached, g, fingerprint_cache=fp_cache)
            if fallback_existing_texts
            else {}
        )
        fallback_audio_durations = (
            _extract_verified_cached_audio_durations(
                existing_cached,
                g,
                fingerprint_cache=fp_cache,
            )
            if not args.include_existing
            else {}
        )
        # Retain explicit diarization tuning (`forced_num_speakers` and custom `sim_threshold`
        # from `recluster` or prior `transcribe`) during automatic cache refreshes unless the
        # caller explicitly passed overrides or `--force`.
        effective_num_speakers = args.num_speakers
        effective_sim_threshold = args.sim_threshold
        if (
            not args.force
            and isinstance(existing_cached, dict)
            and not bool(existing_cached.get("incomplete"))
        ):
            if effective_num_speakers is None:
                cached_forced_k = existing_cached.get("forced_num_speakers")
                if isinstance(cached_forced_k, int) and not isinstance(cached_forced_k, bool) and cached_forced_k > 0:
                    effective_num_speakers = cached_forced_k
            if effective_sim_threshold is None:
                cached_sim_threshold = existing_cached.get("sim_threshold")
                if _is_valid_sim_threshold(cached_sim_threshold):
                    effective_sim_threshold = float(cached_sim_threshold)
        if effective_sim_threshold is None:
            effective_sim_threshold = DEFAULT_SIM_THRESHOLD

        asr_target_segs = g.segments_needing_asr(
            include_existing=args.include_existing,
            fallback_existing_texts=fallback_existing_texts,
            force_asr_signatures=preserved_asr_sigs,
        )
        if not args.force and not args.include_existing and isinstance(existing_cached, dict):
            asr_target_sigs = {(s.segment_id, s.sha256, s.sequence) for s in asr_target_segs}
            losing_dur_ids = _segments_losing_cached_audio_duration(
                existing_cached,
                g,
                fallback_audio_durations,
                asr_target_sigs,
                fingerprint_cache=fp_cache,
            )
            if losing_dur_ids:
                _record_group_deferral(
                    {
                        "group_id": g.group_id,
                        "unverified_audio_duration_segments": losing_dur_ids,
                    }
                )
                print(
                    f"Deferred {g.group_id[:8]}: {len(losing_dur_ids)} segment(s) lack `endedAt` and local audio "
                    "to verify previously cached clip duration; preserving existing cache until audio is downloaded "
                    "(or pass --force).",
                    file=sys.stderr,
                )
                continue
        def _existing_cache_has_diarization() -> bool:
            nonlocal existing_embeddings, embeddings_loaded
            if not isinstance(existing_cached, dict) or bool(existing_cached.get("incomplete")):
                return False
            if bool(existing_cached.get("diarized")):
                return True
            if not embeddings_loaded:
                existing_embeddings = load_cached_embeddings(
                    cache_dir, g.group_id, cached_transcript=existing_cached
                )
                embeddings_loaded = True
            return existing_embeddings is not None

        if rebuild_embeddings and not asr_target_segs:
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "embeddings_not_rebuilt": True,
                    "reason": "phone_transcript_only_requires_include_existing",
                },
                rebuild_failure=True,
            )
            print(
                f"Deferred {g.group_id[:8]}: all segments reuse existing phone transcripts, so "
                "`--rebuild-embeddings` cannot extract voiceprint vectors without `--include-existing`; "
                f"rerun with `transcribe {pinned_dir_part}--rebuild-embeddings --include-existing --group={shlex.quote(g.group_id)}`.",
                file=sys.stderr,
            )
            continue
        if (
            rebuild_embeddings
            and not args.include_existing
            and _existing_cache_has_diarization()
            and isinstance(existing_cached, dict)
        ):
            asr_target_sigs_reb = {(s.segment_id, s.sha256, s.sequence) for s in asr_target_segs}
            skipped_existing_segs_reb = [
                s for s in g.segments if (s.segment_id, s.sha256, s.sequence) not in asr_target_sigs_reb
            ]
            if skipped_existing_segs_reb:
                cached_asr_sigs_reb: set[tuple[str, str, int]] = set()
                cached_asr_ids_reb: set[str] = set()
                has_untagged_asr_utts_reb = False
                raw_tl_reb = existing_cached.get("timeline_segments")
                if isinstance(raw_tl_reb, list):
                    for tl_item in raw_tl_reb:
                        if not isinstance(tl_item, dict):
                            continue
                        if str(tl_item.get("source") or "").strip().lower() in ("existing", "duration_only"):
                            continue
                        tl_sid = str(tl_item.get("segment_id") or "").strip().lower()
                        if not tl_sid:
                            continue
                        tl_sha = tl_item.get("sha256")
                        tl_seq = tl_item.get("sequence")
                        if isinstance(tl_sha, str) and isinstance(tl_seq, int) and not isinstance(tl_seq, bool):
                            cached_asr_sigs_reb.add((tl_sid, tl_sha.strip().lower(), tl_seq))
                        else:
                            cached_asr_ids_reb.add(tl_sid)
                raw_utts_reb = existing_cached.get("utterances")
                if isinstance(raw_utts_reb, list):
                    for u_item in raw_utts_reb:
                        if not isinstance(u_item, dict):
                            continue
                        if str(u_item.get("source") or "").strip().lower() == "existing":
                            continue
                        u_sid = str(u_item.get("segment_id") or "").strip().lower()
                        if not u_sid:
                            has_untagged_asr_utts_reb = True
                            continue
                        u_sha = u_item.get("segment_sha256")
                        u_seq = u_item.get("segment_sequence")
                        if isinstance(u_sha, str) and isinstance(u_seq, int) and not isinstance(u_seq, bool):
                            cached_asr_sigs_reb.add((u_sid, u_sha.strip().lower(), u_seq))
                        else:
                            cached_asr_ids_reb.add(u_sid)
                affected_diarized_ids = sorted(
                    {
                        s.segment_id
                        for s in skipped_existing_segs_reb
                        if (
                            has_untagged_asr_utts_reb
                            or (s.segment_id, s.sha256, s.sequence) in cached_asr_sigs_reb
                            or s.segment_id in cached_asr_ids_reb
                        )
                    }
                )
                if affected_diarized_ids:
                    _record_group_deferral(
                        {
                            "group_id": g.group_id,
                            "embeddings_not_rebuilt": True,
                            "reason": "mixed_phone_transcript_requires_include_existing",
                            "skipped_diarized_segments": affected_diarized_ids,
                        },
                        rebuild_failure=True,
                    )
                    print(
                        f"Deferred {g.group_id[:8]}: {len(affected_diarized_ids)} previously diarized segment(s) "
                        "now have phone transcripts and would lose cached speaker evidence under `--rebuild-embeddings` "
                        "without `--include-existing`; rerun with "
                        f"`transcribe {pinned_dir_part}--rebuild-embeddings --include-existing --group={shlex.quote(g.group_id)}`.",
                        file=sys.stderr,
                    )
                    continue

        if (
            not args.force
            and not args.no_diarize
            and not args.include_existing
            and not rebuild_embeddings
            and not audio_replaced_in_place
            and _existing_cache_has_diarization()
        ):
            stored_sigs_pres = _signature_tuples(existing_cached.get("source_segments")) or set()
            visible_sigs_pres = {(s.segment_id, s.sha256, s.sequence) for s in g.segments}
            visible_sig_order_pres = [(s.segment_id, s.sha256, s.sequence) for s in g.segments]
            cached_sig_order_pres = _ordered_signature_list(existing_cached.get("source_segments"))
            order_matches_pres = (
                cached_sig_order_pres is not None
                and [sig for sig in cached_sig_order_pres if sig in visible_sigs_pres] == visible_sig_order_pres
            )
            all_visible_cached_pres = bool(visible_sigs_pres) and visible_sigs_pres.issubset(stored_sigs_pres)
            if not asr_target_segs and all_visible_cached_pres and order_matches_pres:
                # Newly arrived phone transcripts are already preferred during `export` and `list`
                # without touching disk; keep the existing diarized acoustic cache & `.embeddings.npz`
                # intact so `recluster`/`enroll` keep working (even if audio is later evicted to iCloud)
                # unless the user explicitly asks to downgrade via `--no-diarize` or `--force`.
                skipped += 1
                print(
                    f"Skipped {g.group_id[:8]}: preserving existing diarized acoustic cache & embeddings "
                    "(newly arrived phone transcripts are already preferred during `export`; pass "
                    "`--no-diarize` or `--force` to replace the cache with phone text only, or "
                    "`--include-existing` to re-run ASR).",
                    file=sys.stderr,
                )
                continue
            if asr_target_segs and all_visible_cached_pres and order_matches_pres:
                asr_target_sig_set_pres = {(s.segment_id, s.sha256, s.sequence) for s in asr_target_segs}
                tl_by_sig_pres, tl_by_id_pres, multi_sig_pres = _timeline_index(existing_cached, stored_sigs_pres)
                asr_runs_match_pres = _asr_run_boundaries_match_cache(
                    existing_cached,
                    g,
                    stored_sigs_pres,
                    tl_by_sig_pres,
                    tl_by_id_pres,
                    multi_sig_pres,
                    active_asr_sigs=asr_target_sig_set_pres,
                )
                verified_for_preserve = (
                    _verified_cached_segment_signatures(
                        existing_cached,
                        g,
                        include_existing=False,
                        scanned_dirs=walked_roots,
                        incomplete_paths=incomplete_paths,
                        fingerprint_cache=fp_cache,
                    )
                    or set()
                )
                if asr_runs_match_pres and all(
                    (s.segment_id, s.sha256, s.sequence) in verified_for_preserve for s in asr_target_segs
                ):
                    scoped_pres, _, _, _, boundary_cnt_pres = _scope_cached_transcript_for_group(
                        existing_cached,
                        g,
                        scanned_dirs=walked_roots,
                        incomplete_paths=incomplete_paths,
                        fingerprint_cache=fp_cache,
                        coverage_probe_only=True,
                    )
                    ambiguous_cnt_pres = (
                        int(scoped_pres.get("omitted_ambiguous_utterance_count", 0))
                        if isinstance(scoped_pres, dict)
                        else 0
                    )
                    if boundary_cnt_pres == 0 and ambiguous_cnt_pres == 0:
                        skipped += 1
                        print(
                            f"Skipped {g.group_id[:8]}: preserving existing diarized acoustic cache & embeddings "
                            "(all non-phone-text segments are already verified in cache and newly arrived phone "
                            "transcripts are preferred during `export`; pass `--no-diarize` or `--force` to replace).",
                            file=sys.stderr,
                        )
                        continue

        if (
            asr_target_segs
            and not args.force
            and not args.no_diarize
            and not models_status["diarization_ready"]
            and (_existing_cache_has_diarization() or rebuild_embeddings)
        ):
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "diarization_model_missing": True,
                },
                rebuild_failure=bool(rebuild_embeddings),
            )
            if rebuild_embeddings:
                print(
                    f"Deferred {g.group_id[:8]}: `--rebuild-embeddings` requires the 3D-Speaker model, "
                    "which is unavailable in the selected models directory; run `setup` first.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"Deferred {g.group_id[:8]}: existing cache has speaker labels/embeddings, but the 3D-Speaker model "
                    "is unavailable in the selected models directory; run `setup` first or pass `--no-diarize` / `--force` "
                    "to explicitly downgrade.",
                    file=sys.stderr,
                )
            continue

        pending_ids = g.pending_audio_ids_for(
            include_existing=args.include_existing,
            fallback_existing_texts=fallback_existing_texts,
            force_asr_signatures=preserved_asr_sigs,
        )
        missing_ids = g.missing_audio_ids_for(
            include_existing=args.include_existing,
            fallback_existing_texts=fallback_existing_texts,
            force_asr_signatures=preserved_asr_sigs,
        )
        if pending_ids or missing_ids:
            broken_zip_packets: list[dict[str, Any]] = []
            unreadable_audio_items: list[dict[str, Any]] = []
            loose_missing_ids: list[str] = []
            seen_unreadable_audio_keys: set[tuple[str, str, str]] = set()
            for s in asr_target_segs:
                if RecordingGroup._has_local_audio_source(s) or s.audio_pending_download:
                    continue
                is_hard_missing = False
                if s.zip_packet_path is not None and not s.zip_audio_member:
                    broken_zip_packets.append(
                        {
                            "segment_id": s.segment_id,
                            "path": str(s.zip_packet_path),
                            "reason": "zip_missing_audio_member",
                        }
                    )
                    seen_unreadable_audio_keys.add((s.segment_id, str(s.zip_packet_path), "zip_missing_audio_member"))
                    is_hard_missing = True
                if s.unreadable_audio_errors:
                    for err_item in s.unreadable_audio_errors:
                        err_path = str(err_item.get("path") or "")
                        err_reason = str(err_item.get("reason") or "io_error")
                        err_key = (s.segment_id, err_path, err_reason)
                        if err_key in seen_unreadable_audio_keys:
                            continue
                        seen_unreadable_audio_keys.add(err_key)
                        unreadable_audio_items.append(
                            {
                                "segment_id": s.segment_id,
                                "path": err_path,
                                "reason": err_reason,
                                "error": str(err_item.get("error") or ""),
                            }
                        )
                    is_hard_missing = True
                if not is_hard_missing:
                    loose_missing_ids.append(s.segment_id)
            corrupted_audio_items = broken_zip_packets + unreadable_audio_items
            defer_entry: dict[str, Any] = {
                "group_id": g.group_id,
                "pending_audio_segments": pending_ids,
                "missing_audio_segments": loose_missing_ids,
            }
            if corrupted_audio_items:
                defer_entry["corrupted_audio_segments"] = corrupted_audio_items
            _record_group_deferral(defer_entry)
            if unreadable_audio_items and not broken_zip_packets and not pending_ids and not loose_missing_ids:
                bad_audio = ", ".join(str(item["path"]) for item in unreadable_audio_items[:3])
                print(
                    f"Deferred {g.group_id[:8]}: {len(unreadable_audio_items)} local audio file(s) could not be read "
                    f"({bad_audio}); check file permissions or disk I/O errors before rerunning `transcribe`.",
                    file=sys.stderr,
                )
            elif broken_zip_packets and not unreadable_audio_items and not pending_ids and not loose_missing_ids:
                bad_zips = ", ".join(str(item["path"]) for item in broken_zip_packets[:3])
                print(
                    f"Deferred {g.group_id[:8]}: {len(broken_zip_packets)} incomplete ZIP recording packet(s) "
                    f"missing an audio member ({bad_zips}); replace or resync the affected packet(s) before rerunning `transcribe`.",
                    file=sys.stderr,
                )
            else:
                parts: list[str] = []
                if pending_ids:
                    parts.append(f"{len(pending_ids)} cloud-only placeholder(s)")
                if loose_missing_ids:
                    parts.append(f"{len(loose_missing_ids)} audio file(s) not yet present")
                if unreadable_audio_items:
                    bad_audio = ", ".join(str(item["path"]) for item in unreadable_audio_items[:3])
                    parts.append(f"{len(unreadable_audio_items)} unreadable local audio file(s) ({bad_audio})")
                if broken_zip_packets:
                    bad_zips = ", ".join(str(item["path"]) for item in broken_zip_packets[:3])
                    parts.append(f"{len(broken_zip_packets)} incomplete ZIP packet(s) missing audio ({bad_zips})")
                if unreadable_audio_items and broken_zip_packets:
                    guidance = (
                        "Fix unreadable audio permissions/I/O errors, replace or resync the incomplete ZIP packet(s), "
                        "and wait for any remaining cloud files before rerunning `transcribe`."
                    )
                elif unreadable_audio_items:
                    guidance = (
                        "Fix file permissions or disk I/O errors on the unreadable audio file(s) and wait for any remaining "
                        "files to finish syncing, then rerun `transcribe`."
                    )
                elif broken_zip_packets:
                    guidance = (
                        "Replace or resync the incomplete ZIP packet(s) and wait for remaining files to finish syncing, "
                        "then rerun `transcribe`."
                    )
                else:
                    guidance = "Wait for sync / download via Finder, then rerun `transcribe`."
                print(
                    f"Deferred {g.group_id[:8]}: {', '.join(parts)}. {guidance}",
                    file=sys.stderr,
                )
            continue
        result, embeddings = pipeline.transcribe_group(
            g,
            include_existing=args.include_existing,
            fallback_existing_texts=fallback_existing_texts,
            fallback_existing_source_paths=fallback_existing_source_paths,
            fallback_audio_durations=fallback_audio_durations,
            force_asr_signatures=preserved_asr_sigs,
            num_speakers=effective_num_speakers,
            sim_threshold=effective_sim_threshold,
            scanned_dirs=walked_roots,
            requested_dirs=pinned_selection_dirs,
        )
        if result.get("incomplete"):
            corrupted_list = result.get("corrupted_audio_segments") or []
            timed_out_list = result.get("timed_out_audio_segments") or []
            entry_info: dict[str, Any] = {
                "group_id": g.group_id,
                "pending_audio_segments": result.get("pending_audio_segments") or [],
                "missing_audio_segments": result.get("missing_audio_segments") or [],
            }
            if corrupted_list:
                entry_info["corrupted_audio_segments"] = corrupted_list
                bad_paths = ", ".join(str(c.get("path") or c.get("segment_id")) for c in corrupted_list[:3])
                print(
                    f"Deferred {g.group_id[:8]}: {len(corrupted_list)} audio file(s) failed integrity verification "
                    f"({bad_paths}); repair or re-sync the affected file(s) before rerunning `transcribe`.",
                    file=sys.stderr,
                )
            if timed_out_list:
                entry_info["timed_out_audio_segments"] = timed_out_list
                slow_paths = ", ".join(str(c.get("path") or c.get("segment_id")) for c in timed_out_list[:3])
                print(
                    f"Deferred {g.group_id[:8]}: {len(timed_out_list)} audio file(s) timed out during decoding "
                    f"({slow_paths}); wait for slow storage/network mount to settle and retry `transcribe`.",
                    file=sys.stderr,
                )
            _record_group_deferral(entry_info)
            continue
        if (
            not args.force
            and not args.include_existing
            and isinstance(existing_cached, dict)
            and not bool(existing_cached.get("incomplete"))
            and "source_segments" in existing_cached
        ):
            zeroed_dur_ids: list[str] = []
            res_tl = result.get("timeline_segments")
            if isinstance(res_tl, list):
                stored_sigs_post = _signature_tuples(existing_cached.get("source_segments")) or set()
                tl_by_sig_post, tl_by_id_post, multi_sig_post = _timeline_index(existing_cached, stored_sigs_post)
                for item in res_tl:
                    if not isinstance(item, dict):
                        continue
                    dur_v = _finite_timestamp(item.get("duration_seconds"))
                    if not bool(item.get("duration_unknown")) and dur_v is not None and dur_v > 0.0:
                        continue
                    sid = str(item.get("segment_id") or "").strip().lower()
                    sha = str(item.get("sha256") or "").strip().lower()
                    seq = item.get("sequence")
                    if not sid or not isinstance(seq, int):
                        continue
                    prev_tl = tl_by_sig_post.get((sid, sha, seq))
                    if prev_tl is None and sid not in multi_sig_post:
                        prev_tl = tl_by_id_post.get(sid)
                    if not isinstance(prev_tl, dict) or bool(prev_tl.get("duration_unknown")):
                        continue
                    prev_dur = _finite_timestamp(prev_tl.get("duration_seconds"))
                    if (
                        prev_dur is not None
                        and prev_dur > 0.0
                        and (prev_tl.get("source") == "asr" or prev_tl.get("duration_source") == "audio")
                        and sid not in zeroed_dur_ids
                    ):
                        zeroed_dur_ids.append(sid)
            if zeroed_dur_ids:
                _record_group_deferral(
                    {
                        "group_id": g.group_id,
                        "unverified_audio_duration_segments": zeroed_dur_ids,
                    }
                )
                print(
                    f"Deferred {g.group_id[:8]}: {len(zeroed_dur_ids)} segment(s) failed duration probing and "
                    "would replace previously verified cached clip timing with 0s; repair/re-sync audio or pass --force.",
                    file=sys.stderr,
                )
                continue
        has_asr_speech_result = any(
            isinstance(u, dict)
            and u.get("source") != "existing"
            and str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
            for u in (result.get("utterances") or [])
        )
        has_any_embedding = any(e is not None for e in (embeddings or []))
        result_missing_eligible_emb = (
            not args.no_diarize
            and _has_missing_eligible_speech_embedding(
                result.get("utterances") or [],
                embeddings if isinstance(embeddings, list) else [],
            )
        )
        if rebuild_embeddings and (not has_any_embedding or result_missing_eligible_emb):
            # Model readiness was already verified before transcription. Never replace the old
            # cache with a vector-free or partially embedded rebuild; preserve existing cache/
            # embeddings and fail the rebuild so `recluster` cannot operate on partial vectors.
            defer_reason = "no_embeddable_speech" if not has_any_embedding else "partial_embeddings_rebuild"
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "embeddings_not_rebuilt": True,
                    "reason": defer_reason,
                },
                rebuild_failure=True,
            )
            if not has_any_embedding:
                print(
                    f"Deferred {g.group_id[:8]}: recording contains no embeddable speech (silent, non-speech, or speech "
                    "clips shorter than 0.4s); no `.embeddings.npz` was written and `recluster` is unavailable.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"Deferred {g.group_id[:8]}: speaker embedding rebuild produced vectors for only a subset of "
                    "eligible speech turns; preserved existing cache so partial embeddings are not marked complete.",
                    file=sys.stderr,
                )
            continue
        if has_any_embedding and result_missing_eligible_emb:
            result["embeddings_incomplete"] = True
        if (
            not args.force
            and not args.no_diarize
            and not bool(result.get("diarized"))
            and not has_any_embedding
            and _existing_cache_has_diarization()
            and asr_target_segs
            and result_missing_eligible_emb
        ):
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "diarization_model_missing": True,
                }
            )
            print(
                f"Deferred {g.group_id[:8]}: speaker embedding model did not produce embeddings during refresh; "
                "preserving existing transcript (run `setup` to install 3D-Speaker or pass `--no-diarize`/`--force`).",
                file=sys.stderr,
            )
            continue

        if (
            not args.force
            and not args.no_diarize
            and not args.include_existing
            and not rebuild_embeddings
            and not audio_replaced_in_place
            and _existing_cache_has_diarization()
            and isinstance(existing_cached, dict)
            and isinstance(existing_cached.get("source_segments"), list)
        ):
            # When earlier diarized ASR segments gained late phone transcripts (so `pipeline.transcribe_group`
            # did not re-run ASR on them) while other segments were added, edited, or transcribed, preserve
            # the superseded segments' acoustic utterances and `.embeddings.npz` vectors merged in exact
            # `g.segments` playback order and re-cluster all embeddings together. `export` still prefers
            # the newly arrived phone text because `include_existing` stays False and those signatures are
            # not added to `asr_override_signatures`.
            if not embeddings_loaded:
                existing_embeddings = load_cached_embeddings(
                    cache_dir, g.group_id, cached_transcript=existing_cached
                )
                embeddings_loaded = True
            stored_sigs_merge = _signature_tuples(existing_cached.get("source_segments")) or set()
            dup_sigs_merge = (
                _duplicate_signatures_in_entries(existing_cached.get("source_segments"))
                | _duplicate_signatures_in_entries(existing_cached.get("timeline_segments"))
                | _duplicate_signatures_in_group(g)
            )
            tl_by_sig_merge, tl_by_id_merge, multi_sig_merge = _timeline_index(existing_cached, stored_sigs_merge)
            src_csha_merge, src_paths_merge = _source_segment_index(existing_cached)
            verified_asr_sigs_merge = (
                _verified_cached_segment_signatures(
                    existing_cached,
                    g,
                    include_existing=True,
                    scanned_dirs=walked_roots,
                    incomplete_paths=incomplete_paths,
                    fingerprint_cache=fp_cache,
                )
                or set()
            )
            asr_target_sig_set = {(s.segment_id, s.sha256, s.sequence) for s in asr_target_segs}
            existing_utts_raw = existing_cached.get("utterances")
            if not isinstance(existing_utts_raw, list):
                existing_utts_raw = []
            has_aligned_existing_embs = (
                existing_embeddings is not None and len(existing_embeddings) == len(existing_utts_raw)
            )
            def _build_unique_sig_lookups(
                sigs: set[tuple[str, str, int]],
                multi_ids: set[str],
            ) -> tuple[
                dict[str, tuple[str, str, int]],
                dict[tuple[str, str], tuple[str, str, int]],
                dict[tuple[str, int], tuple[str, str, int]],
            ]:
                by_id: dict[str, tuple[str, str, int]] = {}
                by_id_sha: dict[tuple[str, str], tuple[str, str, int]] = {}
                ambig_id_sha: set[tuple[str, str]] = set()
                by_id_seq: dict[tuple[str, int], tuple[str, str, int]] = {}
                ambig_id_seq: set[tuple[str, int]] = set()
                for s_sig in sigs:
                    sid_k, sha_k, seq_k = s_sig
                    if sid_k not in multi_ids:
                        by_id.setdefault(sid_k, s_sig)
                    id_sha_k = (sid_k, sha_k)
                    if id_sha_k in ambig_id_sha:
                        pass
                    elif id_sha_k in by_id_sha and by_id_sha[id_sha_k] != s_sig:
                        by_id_sha.pop(id_sha_k, None)
                        ambig_id_sha.add(id_sha_k)
                    else:
                        by_id_sha[id_sha_k] = s_sig
                    id_seq_k = (sid_k, seq_k)
                    if id_seq_k in ambig_id_seq:
                        pass
                    elif id_seq_k in by_id_seq and by_id_seq[id_seq_k] != s_sig:
                        by_id_seq.pop(id_seq_k, None)
                        ambig_id_seq.add(id_seq_k)
                    else:
                        by_id_seq[id_seq_k] = s_sig
                return by_id, by_id_sha, by_id_seq

            (
                existing_unique_sig_by_id,
                existing_unique_sig_by_id_sha,
                existing_unique_sig_by_id_seq,
            ) = _build_unique_sig_lookups(stored_sigs_merge, multi_sig_merge)

            def _match_utt_sig_merge(
                utt_it: dict[str, Any],
                valid_sigs: set[tuple[str, str, int]],
                multi_ids: set[str],
                unique_by_id: dict[str, tuple[str, str, int]],
                unique_by_id_sha: dict[tuple[str, str], tuple[str, str, int]],
                unique_by_id_seq: dict[tuple[str, int], tuple[str, str, int]],
            ) -> tuple[str, str, int] | None:
                u_sid = str(utt_it.get("segment_id") or "").strip().lower()
                if not u_sid:
                    return None
                u_sha_raw = utt_it.get("segment_sha256")
                u_seq_raw = utt_it.get("segment_sequence")
                u_sha = u_sha_raw.strip().lower() if isinstance(u_sha_raw, str) else None
                u_seq = u_seq_raw if (isinstance(u_seq_raw, int) and not isinstance(u_seq_raw, bool)) else None
                if (u_sha_raw is not None and u_sha is None) or (u_seq_raw is not None and u_seq is None):
                    return None
                if u_sha is not None and u_seq is not None:
                    cand = (u_sid, u_sha, u_seq)
                    return cand if cand in valid_sigs else None
                if u_sha is not None:
                    return unique_by_id_sha.get((u_sid, u_sha))
                if u_seq is not None:
                    return unique_by_id_seq.get((u_sid, u_seq))
                if u_sid not in multi_ids:
                    return unique_by_id.get(u_sid)
                return None

            existing_utts_by_sig: dict[tuple[str, str, int], list[tuple[dict[str, Any], Any, int | None]]] = {}
            next_existing_speech_idx = 0
            for e_idx, e_utt in enumerate(existing_utts_raw):
                if not isinstance(e_utt, dict):
                    continue
                is_e_speech = str(e_utt.get("event") or "Speech") not in NON_SPEECH_EVENTS
                e_speech_idx = next_existing_speech_idx if is_e_speech else None
                if is_e_speech:
                    next_existing_speech_idx += 1
                sig_k = _match_utt_sig_merge(
                    e_utt,
                    stored_sigs_merge,
                    multi_sig_merge,
                    existing_unique_sig_by_id,
                    existing_unique_sig_by_id_sha,
                    existing_unique_sig_by_id_seq,
                )
                if sig_k is None:
                    continue
                e_emb = existing_embeddings[e_idx] if has_aligned_existing_embs else None
                existing_utts_by_sig.setdefault(sig_k, []).append((e_utt, e_emb, e_speech_idx))

            candidate_superseded_sigs: set[tuple[str, str, int]] = set()
            for seg in g.segments:
                sig = (seg.segment_id, seg.sha256, seg.sequence)
                if sig in asr_target_sig_set or sig not in stored_sigs_merge or sig in dup_sigs_merge:
                    continue
                prev_tl = tl_by_sig_merge.get(sig)
                if prev_tl is None and seg.segment_id not in multi_sig_merge:
                    prev_tl = tl_by_id_merge.get(seg.segment_id)
                if not isinstance(prev_tl, dict) or prev_tl.get("source") == "existing":
                    continue
                ident_ok = sig in verified_asr_sigs_merge or (
                    not seg.sha256
                    and _hashless_segment_identity_verified(
                        existing_cached,
                        prev_tl,
                        seg,
                        fingerprint_cache=fp_cache,
                        src_csha_by_sig=src_csha_merge,
                        src_paths_by_sig=src_paths_merge,
                    )
                )
                if not ident_ok:
                    continue
                if existing_utts_by_sig.get(sig):
                    candidate_superseded_sigs.add(sig)

            # Pre-filter cross-boundary turns to a fixed point: if a cached turn overlapped a
            # replaced/non-retained segment or extended across a broken/reordered ASR run boundary,
            # DROP the turn and its embedding (never clamp its timestamps to forge single-clip
            # evidence). If a candidate segment has zero surviving speech turns/embeddings after
            # dropping cross-boundary turns, drop it from `superseded_diarized_sigs` so it cleanly
            # uses `result`'s phone-text entry instead of creating an empty retained ASR clip.
            def _retained_prev_tl_for_seg(s_rec: SegmentRecord) -> dict[str, Any] | None:
                s_sig = (s_rec.segment_id, s_rec.sha256, s_rec.sequence)
                tl = tl_by_sig_merge.get(s_sig)
                if tl is None and s_rec.segment_id not in multi_sig_merge:
                    tl = tl_by_id_merge.get(s_rec.segment_id)
                return tl if isinstance(tl, dict) else None

            def _retained_tl_bounds(tl_dict: dict[str, Any], s_rec: SegmentRecord) -> tuple[float, float]:
                b = _timeline_entry_bounds(tl_dict)
                if b is not None:
                    return b
                o_s = _finite_timestamp(tl_dict.get("offset_start")) or 0.0
                d_raw = _finite_timestamp(tl_dict.get("duration_seconds"))
                d_s = d_raw if (d_raw is not None and d_raw >= 0.0) else max(0.0, s_rec.duration_seconds)
                return (o_s, o_s + d_s)

            _, _, _, _, _, _, exact_slots_merge, unresolved_gap_ids_merge = _match_unnumbered_segments_to_gaps(
                g.segments
            )
            existing_tl_entries_merge: list[dict[str, Any]] = [
                ex_tl for ex_tl in (existing_cached.get("timeline_segments") or []) if isinstance(ex_tl, dict)
            ]
            existing_tl_sig_by_id: dict[int, tuple[str, str, int] | None] = {}
            existing_tl_bounds_by_id: dict[int, tuple[float, float] | None] = {}
            for ex_tl in existing_tl_entries_merge:
                ex_sid = str(ex_tl.get("segment_id") or "").strip().lower()
                ex_sha = str(ex_tl.get("sha256") or "").strip().lower()
                ex_seq = ex_tl.get("sequence")
                existing_tl_sig_by_id[id(ex_tl)] = (
                    (ex_sid, ex_sha, ex_seq)
                    if (ex_sid and isinstance(ex_seq, int) and not isinstance(ex_seq, bool))
                    else None
                )
                existing_tl_bounds_by_id[id(ex_tl)] = _timeline_entry_bounds(ex_tl)
            existing_tl_index_merge = _TimelineIntervalIndex(existing_tl_entries_merge)

            clean_retained_utts_by_sig: dict[tuple[str, str, int], list[tuple[dict[str, Any], Any, int | None]]] = {}
            dropped_any_retained_turn = False
            while candidate_superseded_sigs:
                clean_pass: dict[tuple[str, str, int], list[tuple[dict[str, Any], Any, int | None]]] = {}
                removed_sigs: set[tuple[str, str, int]] = set()
                pass_dropped_turn = False
                for seg_i, seg in enumerate(g.segments):
                    sig = (seg.segment_id, seg.sha256, seg.sequence)
                    if sig not in candidate_superseded_sigs:
                        continue
                    prev_tl = _retained_prev_tl_for_seg(seg)
                    if prev_tl is None:
                        removed_sigs.add(sig)
                        continue
                    orig_s, orig_e = _retained_tl_bounds(prev_tl, seg)
                    old_run = prev_tl.get("asr_run_id")
                    has_int_run = isinstance(old_run, int) and not isinstance(old_run, bool)

                    keep_prev_run = False
                    if seg_i > 0 and has_int_run:
                        p_seg = g.segments[seg_i - 1]
                        p_sig = (p_seg.segment_id, p_seg.sha256, p_seg.sequence)
                        if p_sig in candidate_superseded_sigs and _can_join_asr_clips(
                            p_seg,
                            seg,
                            exact_slots=exact_slots_merge,
                            unresolved_gap_seg_ids=unresolved_gap_ids_merge,
                        ):
                            p_tl = _retained_prev_tl_for_seg(p_seg)
                            if p_tl is not None and p_tl.get("asr_run_id") == old_run:
                                _, p_e = _retained_tl_bounds(p_tl, p_seg)
                                if abs(orig_s - p_e) <= 0.05:
                                    keep_prev_run = True

                    keep_next_run = False
                    if seg_i + 1 < len(g.segments) and has_int_run:
                        n_seg = g.segments[seg_i + 1]
                        n_sig = (n_seg.segment_id, n_seg.sha256, n_seg.sequence)
                        if n_sig in candidate_superseded_sigs and _can_join_asr_clips(
                            seg,
                            n_seg,
                            exact_slots=exact_slots_merge,
                            unresolved_gap_seg_ids=unresolved_gap_ids_merge,
                        ):
                            n_tl = _retained_prev_tl_for_seg(n_seg)
                            if n_tl is not None and n_tl.get("asr_run_id") == old_run:
                                n_s, _ = _retained_tl_bounds(n_tl, n_seg)
                                if abs(n_s - orig_e) <= 0.05:
                                    keep_next_run = True

                    kept_pairs: list[tuple[dict[str, Any], Any, int | None]] = []
                    for e_utt, e_emb, e_speech_idx in existing_utts_by_sig.get(sig, ()):
                        u_s = _finite_timestamp(e_utt.get("start"))
                        u_e = _finite_timestamp(e_utt.get("end"))
                        if u_s is None or u_e is None or u_e < u_s:
                            pass_dropped_turn = True
                            continue
                        overlaps_non_retained = False
                        for ov_tl in existing_tl_index_merge.overlapping(u_s, u_e):
                            if existing_tl_sig_by_id.get(id(ov_tl)) in candidate_superseded_sigs:
                                continue
                            nb = existing_tl_bounds_by_id.get(id(ov_tl))
                            if nb is not None and u_e > nb[0] + 0.015 and u_s < nb[1] - 0.015:
                                overlaps_non_retained = True
                                break
                        if overlaps_non_retained:
                            pass_dropped_turn = True
                            continue
                        if not keep_prev_run and u_s < orig_s - 0.015:
                            pass_dropped_turn = True
                            continue
                        if not keep_next_run and u_e > orig_e + 0.015:
                            pass_dropped_turn = True
                            continue
                        kept_pairs.append((e_utt, e_emb, e_speech_idx))

                    has_surviving_speech_or_emb = any(
                        e_emb is not None
                        or (
                            e_utt.get("source") != "existing"
                            and str(e_utt.get("event") or "Speech") not in NON_SPEECH_EVENTS
                        )
                        for e_utt, e_emb, _ in kept_pairs
                    )
                    if has_surviving_speech_or_emb:
                        clean_pass[sig] = kept_pairs
                    else:
                        removed_sigs.add(sig)

                if removed_sigs:
                    candidate_superseded_sigs -= removed_sigs
                    continue
                clean_retained_utts_by_sig = clean_pass
                dropped_any_retained_turn = pass_dropped_turn
                break

            superseded_diarized_sigs = candidate_superseded_sigs

            if superseded_diarized_sigs:
                existing_src_by_sig: dict[tuple[str, str, int], dict[str, Any]] = {}
                for src_it in (existing_cached.get("source_segments") or []):
                    if not isinstance(src_it, dict):
                        continue
                    s_sid = str(src_it.get("segment_id") or "").strip().lower()
                    s_sha = str(src_it.get("sha256") or "").strip().lower()
                    s_seq = src_it.get("sequence")
                    if s_sid and isinstance(s_seq, int) and not isinstance(s_seq, bool):
                        existing_src_by_sig.setdefault((s_sid, s_sha, s_seq), src_it)

                result_src_by_sig: dict[tuple[str, str, int], deque[dict[str, Any]]] = {}
                result_sigs_all: set[tuple[str, str, int]] = set()
                result_id_counts: dict[str, int] = {}
                for src_it in (result.get("source_segments") or []):
                    if not isinstance(src_it, dict):
                        continue
                    s_sid = str(src_it.get("segment_id") or "").strip().lower()
                    s_sha = str(src_it.get("sha256") or "").strip().lower()
                    s_seq = src_it.get("sequence")
                    if s_sid and isinstance(s_seq, int) and not isinstance(s_seq, bool):
                        sig_k = (s_sid, s_sha, s_seq)
                        result_src_by_sig.setdefault(sig_k, deque()).append(src_it)
                        result_sigs_all.add(sig_k)
                        result_id_counts[s_sid] = result_id_counts.get(s_sid, 0) + 1
                result_multi_ids = {sid for sid, cnt in result_id_counts.items() if cnt > 1}
                (
                    result_unique_sig_by_id,
                    result_unique_sig_by_id_sha,
                    result_unique_sig_by_id_seq,
                ) = _build_unique_sig_lookups(result_sigs_all, result_multi_ids)

                result_tl_by_sig: dict[tuple[str, str, int], deque[dict[str, Any]]] = {}
                for tl_it in (result.get("timeline_segments") or []):
                    if not isinstance(tl_it, dict):
                        continue
                    t_sid = str(tl_it.get("segment_id") or "").strip().lower()
                    t_sha = str(tl_it.get("sha256") or "").strip().lower()
                    t_seq = tl_it.get("sequence")
                    if t_sid and isinstance(t_seq, int) and not isinstance(t_seq, bool):
                        result_tl_by_sig.setdefault((t_sid, t_sha, t_seq), deque()).append(tl_it)

                result_utts_raw = result.get("utterances") or []
                result_embs_raw = embeddings if isinstance(embeddings, list) else []
                result_utts_by_sig: dict[tuple[str, str, int], list[tuple[dict[str, Any], Any, int | None]]] = {}
                next_result_speech_idx = 0
                for r_idx, r_utt in enumerate(result_utts_raw):
                    if not isinstance(r_utt, dict):
                        continue
                    is_r_speech = str(r_utt.get("event") or "Speech") not in NON_SPEECH_EVENTS
                    r_speech_idx = next_result_speech_idx if is_r_speech else None
                    if is_r_speech:
                        next_result_speech_idx += 1
                    sig_k = _match_utt_sig_merge(
                        r_utt,
                        result_sigs_all,
                        result_multi_ids,
                        result_unique_sig_by_id,
                        result_unique_sig_by_id_sha,
                        result_unique_sig_by_id_seq,
                    )
                    if sig_k is None:
                        continue
                    r_emb = result_embs_raw[r_idx] if r_idx < len(result_embs_raw) else None
                    result_utts_by_sig.setdefault(sig_k, []).append((r_utt, r_emb, r_speech_idx))

                merged_source_segments: list[dict[str, Any]] = []
                merged_timeline_segments: list[dict[str, Any]] = []
                merged_utts: list[dict[str, Any]] = []
                merged_embs: list[Any] = []
                merged_utt_origins: list[tuple[str, int] | None] = []
                retained_utt_indices: set[int] = set()
                consumed_result_utt_sigs: set[tuple[str, str, int]] = set()
                cursor_s = 0.0
                next_run_id = 0
                prev_block_kind: str | None = None
                prev_existing_old_run: Any = None
                prev_existing_assigned_run: int | None = None
                prev_existing_orig_end: float | None = None
                result_block_run_map: dict[Any, int] = {}

                for seg_idx, seg in enumerate(g.segments):
                    sig = (seg.segment_id, seg.sha256, seg.sequence)
                    if sig in superseded_diarized_sigs:
                        src_entry = existing_src_by_sig.get(sig)
                        if src_entry is None:
                            q_src = result_src_by_sig.get(sig)
                            src_entry = q_src.popleft() if q_src else None
                        else:
                            q_src = result_src_by_sig.get(sig)
                            if q_src:
                                q_src.popleft()
                        if src_entry is not None:
                            merged_source_segments.append(copy.deepcopy(src_entry))

                        q_res_tl = result_tl_by_sig.get(sig)
                        if q_res_tl:
                            q_res_tl.popleft()
                        prev_tl = _retained_prev_tl_for_seg(seg)
                        assert isinstance(prev_tl, dict)
                        new_tl = copy.deepcopy(prev_tl)
                        new_tl["started_at_ms"] = seg.started_at_ms
                        new_tl["ended_at_ms"] = seg.ended_at_ms
                        orig_s, orig_e = _retained_tl_bounds(prev_tl, seg)
                        dur_s = max(0.0, orig_e - orig_s)
                        seg_start = cursor_s
                        seg_end = cursor_s + dur_s
                        new_tl["offset_start"] = round(seg_start, 3)
                        new_tl["offset_end"] = round(seg_end, 3)
                        old_run = prev_tl.get("asr_run_id")
                        same_prev_run = (
                            prev_block_kind == "existing"
                            and seg_idx > 0
                            and isinstance(old_run, int)
                            and not isinstance(old_run, bool)
                            and old_run == prev_existing_old_run
                            and prev_existing_assigned_run is not None
                            and prev_existing_orig_end is not None
                            and abs(orig_s - prev_existing_orig_end) <= 0.05
                            and _can_join_asr_clips(
                                g.segments[seg_idx - 1],
                                seg,
                                exact_slots=exact_slots_merge,
                                unresolved_gap_seg_ids=unresolved_gap_ids_merge,
                            )
                        )
                        if same_prev_run:
                            assigned_run = prev_existing_assigned_run
                        else:
                            assigned_run = next_run_id
                            next_run_id += 1
                        new_tl["asr_run_id"] = assigned_run
                        prev_block_kind = "existing"
                        prev_existing_old_run = old_run
                        prev_existing_assigned_run = assigned_run
                        prev_existing_orig_end = orig_e
                        result_block_run_map.clear()
                        merged_timeline_segments.append(new_tl)

                        delta_s = seg_start - orig_s
                        for e_utt, e_emb, e_speech_idx in clean_retained_utts_by_sig.get(sig, ()):
                            new_utt = copy.deepcopy(e_utt)
                            u_s = _finite_timestamp(new_utt.get("start"))
                            if u_s is None:
                                u_s = orig_s
                            u_e = _finite_timestamp(new_utt.get("end"))
                            if u_e is None:
                                u_e = u_s
                            new_s = max(0.0, round(u_s + delta_s, 2))
                            new_e = max(new_s, round(u_e + delta_s, 2))
                            new_utt["start"] = new_s
                            new_utt["end"] = new_e
                            new_utt["segment_id"] = seg.segment_id
                            new_utt["segment_sha256"] = seg.sha256
                            new_utt["segment_sequence"] = seg.sequence
                            new_utt["source"] = "asr"
                            retained_utt_indices.add(len(merged_utts))
                            merged_utts.append(new_utt)
                            merged_embs.append(e_emb)
                            merged_utt_origins.append(("existing", e_speech_idx) if e_speech_idx is not None else None)
                        cursor_s = seg_end
                    else:
                        prev_existing_orig_end = None
                        q_src = result_src_by_sig.get(sig)
                        if q_src:
                            merged_source_segments.append(copy.deepcopy(q_src.popleft()))
                        q_res_tl = result_tl_by_sig.get(sig)
                        res_tl = q_res_tl.popleft() if q_res_tl else None
                        if isinstance(res_tl, dict):
                            new_tl = copy.deepcopy(res_tl)
                            tl_bounds = _timeline_entry_bounds(res_tl)
                            if tl_bounds is not None:
                                orig_s, orig_e = tl_bounds
                                dur_s = max(0.0, orig_e - orig_s)
                            else:
                                orig_s = _finite_timestamp(res_tl.get("offset_start")) or 0.0
                                dur_raw = _finite_timestamp(res_tl.get("duration_seconds"))
                                dur_s = dur_raw if (dur_raw is not None and dur_raw >= 0.0) else max(0.0, seg.duration_seconds)
                            seg_start = cursor_s
                            seg_end = cursor_s + dur_s
                            new_tl["offset_start"] = round(seg_start, 3)
                            new_tl["offset_end"] = round(seg_end, 3)
                            if new_tl.get("source") != "existing":
                                if prev_block_kind != "result":
                                    result_block_run_map.clear()
                                old_r_run = res_tl.get("asr_run_id")
                                if isinstance(old_r_run, int) and not isinstance(old_r_run, bool):
                                    if old_r_run not in result_block_run_map:
                                        result_block_run_map[old_r_run] = next_run_id
                                        next_run_id += 1
                                    new_tl["asr_run_id"] = result_block_run_map[old_r_run]
                                else:
                                    new_tl["asr_run_id"] = next_run_id
                                    next_run_id += 1
                                prev_block_kind = "result"
                            else:
                                prev_block_kind = "existing_phone"
                                result_block_run_map.clear()
                            merged_timeline_segments.append(new_tl)
                            delta_s = seg_start - orig_s
                        else:
                            seg_start = cursor_s
                            dur_s = max(0.0, seg.duration_seconds)
                            seg_end = cursor_s + dur_s
                            delta_s = 0.0
                            prev_block_kind = "other"
                            result_block_run_map.clear()

                        if sig not in consumed_result_utt_sigs:
                            consumed_result_utt_sigs.add(sig)
                            for r_utt, r_emb, r_speech_idx in result_utts_by_sig.get(sig, ()):
                                new_utt = copy.deepcopy(r_utt)
                                u_s = _finite_timestamp(new_utt.get("start"))
                                if u_s is None:
                                    u_s = seg_start
                                u_e = _finite_timestamp(new_utt.get("end"))
                                if u_e is None:
                                    u_e = u_s
                                new_s = max(0.0, round(u_s + delta_s, 2))
                                new_e = max(new_s, round(u_e + delta_s, 2))
                                new_utt["start"] = new_s
                                new_utt["end"] = new_e
                                merged_utts.append(new_utt)
                                merged_embs.append(r_emb)
                                merged_utt_origins.append(("result", r_speech_idx) if r_speech_idx is not None else None)
                        cursor_s = seg_end

                # Rebuild `reused_existing_*` metadata excluding `superseded_diarized_sigs` (which
                # retain `source == "asr"` in the merged cache so `export` still prefers late phone text).
                merged_reused_sigs: list[dict[str, Any]] = []
                merged_reused_id_set: set[str] = set()
                for item in (result.get("reused_existing_signatures") or []):
                    if not isinstance(item, dict):
                        continue
                    r_sid = str(item.get("segment_id") or "").strip().lower()
                    r_sha = str(item.get("sha256") or "").strip().lower()
                    r_seq = item.get("sequence")
                    if r_sid and isinstance(r_seq, int) and not isinstance(r_seq, bool):
                        if (r_sid, r_sha, r_seq) in superseded_diarized_sigs:
                            continue
                        merged_reused_sigs.append(copy.deepcopy(item))
                        merged_reused_id_set.add(r_sid)
                merged_reused_segments = [
                    sid for sid in (result.get("reused_existing_segments") or [])
                    if isinstance(sid, str) and sid.strip().lower() in merged_reused_id_set
                ]
                merged_reused_hashes = {
                    k: v
                    for k, v in (result.get("reused_existing_hashes") or {}).items()
                    if isinstance(k, str) and k.strip().lower() in merged_reused_id_set
                }
                superseded_sig_keys = {_sig_key(*s) for s in superseded_diarized_sigs}
                merged_reused_hashes_by_sig = {
                    k: v
                    for k, v in (result.get("reused_existing_hashes_by_sig") or {}).items()
                    if isinstance(k, str) and k not in superseded_sig_keys
                }

                merged_languages = sorted(
                    {
                        str(u.get("lang")).strip()
                        for u in merged_utts
                        if isinstance(u, dict)
                        and u.get("lang")
                        and str(u.get("event") or "Speech") not in NON_SPEECH_EVENTS
                    }
                )
                merged_scanned = sorted(
                    set(existing_cached.get("scanned_dirs") or ())
                    | set(result.get("scanned_dirs") or ())
                )
                merged_payload: dict[str, Any] = {
                    "schema_version": 2,
                    "group_id": g.group_id,
                    "engine": "sensevoice-small",
                    "languages": merged_languages,
                    "source_segments": merged_source_segments,
                    "timeline_segments": merged_timeline_segments,
                    "include_existing": False,
                    "reused_existing_segments": merged_reused_segments,
                    "reused_existing_signatures": merged_reused_sigs,
                    "reused_existing_hashes": merged_reused_hashes,
                    "reused_existing_hashes_by_sig": merged_reused_hashes_by_sig,
                    "incomplete": False,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "elapsed_ms": result.get("elapsed_ms", 0),
                }
                if result.get("asr_override_signatures"):
                    merged_payload["asr_override_signatures"] = copy.deepcopy(result["asr_override_signatures"])
                if any(
                    bool(tl.get("duration_unknown"))
                    for tl in merged_timeline_segments
                    if isinstance(tl, dict)
                ):
                    merged_payload["timeline_offsets_uncertain"] = True
                if merged_scanned:
                    merged_payload["scanned_dirs"] = merged_scanned
                raw_merged_requested = result.get("requested_dirs") or pinned_selection_dirs
                norm_merged_requested: list[str] = []
                seen_merged_req: set[str] = set()
                for d_req in raw_merged_requested:
                    p_req = str(d_req)
                    if p_req and p_req not in seen_merged_req:
                        seen_merged_req.add(p_req)
                        norm_merged_requested.append(p_req)
                if norm_merged_requested and norm_merged_requested != merged_scanned:
                    merged_payload["requested_dirs"] = norm_merged_requested

                def _rebuild_speakers_from_utts(
                    utts_list: list[dict[str, Any]],
                    vp_hints: dict[str, dict[str, Any]] | None = None,
                ) -> dict[str, dict[str, Any]]:
                    grouped: dict[str, list[dict[str, Any]]] = {}
                    for u_it in utts_list:
                        if not isinstance(u_it, dict):
                            continue
                        if str(u_it.get("event") or "Speech") in NON_SPEECH_EVENTS:
                            continue
                        spk = u_it.get("speaker")
                        if not isinstance(spk, str) or not spk.strip():
                            continue
                        grouped.setdefault(spk.strip(), []).append(u_it)
                    rebuilt: dict[str, dict[str, Any]] = {}
                    for spk_label, members in grouped.items():
                        total_dur = sum(
                            max(
                                0.0,
                                _safe_timestamp_or_zero(m.get("end")) - _safe_timestamp_or_zero(m.get("start")),
                            )
                            for m in members
                        )
                        best_m = max(members, key=lambda m: len(str(m.get("text") or "")))
                        rep_quote = {
                            "start": best_m.get("start"),
                            "text": str(best_m.get("text") or "")[:120],
                        }
                        hint = (vp_hints or {}).get(spk_label) if isinstance(vp_hints, dict) else None
                        suggested = hint.get("suggested_name") if isinstance(hint, dict) else None
                        vp_matches = (
                            copy.deepcopy(hint.get("voiceprint_matches"))
                            if isinstance(hint, dict) and isinstance(hint.get("voiceprint_matches"), list)
                            else []
                        )
                        rebuilt[spk_label] = {
                            "utterance_count": len(members),
                            "duration_seconds": round(total_dur, 1),
                            "suggested_name": suggested,
                            "voiceprint_matches": vp_matches,
                            "representative_quote": rep_quote,
                        }
                    return rebuilt

                def _revalidate_fallback_sim_to_prev(
                    utts_list: list[dict[str, Any]],
                    embs_list: list[Any],
                    origins_list: list[tuple[str, int] | None],
                    *,
                    allow_result_origins: bool,
                ) -> None:
                    """Preserve `sim_to_prev` ONLY when consecutive speech turns remain strictly
                    adjacent in their original order; otherwise recompute from paired normalized
                    embeddings when available or clear to `None`."""
                    np_mod = None
                    if any(e is not None for e in embs_list):
                        import numpy as np_mod
                    prev_origin: tuple[str, int] | None = None
                    prev_norm: Any = None
                    for idx_u, u_it in enumerate(utts_list):
                        if str(u_it.get("event") or "Speech") in NON_SPEECH_EVENTS:
                            u_it["sim_to_prev"] = None
                            continue
                        cur_origin = origins_list[idx_u] if idx_u < len(origins_list) else None
                        if cur_origin is not None and cur_origin[0] == "result" and not allow_result_origins:
                            cur_origin = None
                        cur_norm = None
                        raw_e = embs_list[idx_u] if idx_u < len(embs_list) else None
                        if raw_e is not None and np_mod is not None:
                            arr16 = np_mod.asarray(raw_e, dtype=np_mod.float16)
                            if arr16.ndim == 1 and arr16.size > 0:
                                cur_norm = _l2_normalize(arr16)
                        same_original_pair = (
                            prev_origin is not None
                            and cur_origin is not None
                            and cur_origin[0] == prev_origin[0]
                            and cur_origin[1] == prev_origin[1] + 1
                        )
                        if not same_original_pair:
                            if (
                                cur_norm is not None
                                and prev_norm is not None
                                and cur_norm.shape == prev_norm.shape
                            ):
                                u_it["sim_to_prev"] = round(float(np_mod.dot(cur_norm, prev_norm)), 3)
                            else:
                                u_it["sim_to_prev"] = None
                        prev_origin = cur_origin
                        prev_norm = cur_norm

                has_any_merged_emb = any(e is not None for e in merged_embs)
                merged_emb_dims: set[int] = set()
                if has_any_merged_emb:
                    try:
                        import numpy as np_dim_chk
                    except Exception:
                        np_dim_chk = None
                    if np_dim_chk is not None:
                        for e_vec in merged_embs:
                            if e_vec is None:
                                continue
                            arr_chk = np_dim_chk.asarray(e_vec, dtype=np_dim_chk.float16)
                            if arr_chk.ndim == 1 and arr_chk.size > 0 and _l2_normalize(arr_chk) is not None:
                                merged_emb_dims.add(int(arr_chk.size))
                has_incompatible_emb_dims = len(merged_emb_dims) > 1
                retained_have_embs = has_aligned_existing_embs and any(
                    merged_embs[i] is not None for i in retained_utt_indices
                )
                retained_missing_any_emb = (
                    not retained_have_embs
                    or _has_missing_eligible_speech_embedding(
                        merged_utts, merged_embs, indices=retained_utt_indices
                    )
                )
                new_missing_any_emb = _has_missing_eligible_speech_embedding(
                    merged_utts, merged_embs, exclude_indices=retained_utt_indices
                )
                if has_any_merged_emb and not retained_missing_any_emb and not has_incompatible_emb_dims:
                    clustered_merged = cluster_utterance_embeddings(
                        merged_utts,
                        merged_embs,
                        sim_threshold=effective_sim_threshold,
                        num_speakers=effective_num_speakers,
                    )
                    merged_payload["diarized"] = clustered_merged["diarized"]
                    merged_payload["speaker_count"] = clustered_merged["speaker_count"]
                    merged_payload["sim_threshold"] = clustered_merged["sim_threshold"]
                    merged_payload["forced_num_speakers"] = clustered_merged["forced_num_speakers"]
                    merged_payload["speakers"] = clustered_merged["speakers"]
                    merged_payload["cluster_similarity_matrix"] = clustered_merged["cluster_similarity_matrix"]
                    merged_payload["utterances"] = clustered_merged["utterances"]
                    if new_missing_any_emb:
                        merged_payload["embeddings_incomplete"] = True
                    result = merged_payload
                    embeddings = merged_embs
                elif not has_any_embedding:
                    # Existing cache had speaker labels without usable `.embeddings.npz` (or partial
                    # embeddings) and new clips had no embeddable speech: recompute speaker summaries
                    # from surviving shifted `merged_utts` so counts, durations, and representative
                    # quote timestamps stay strictly aligned.
                    for idx_m, u_m in enumerate(merged_utts):
                        if idx_m not in retained_utt_indices:
                            u_m["speaker"] = None
                            u_m["speaker_confidence"] = None
                            u_m["sim_to_prev"] = None
                    _revalidate_fallback_sim_to_prev(
                        merged_utts, merged_embs, merged_utt_origins, allow_result_origins=False
                    )
                    old_spk_hints = (
                        existing_cached.get("speakers")
                        if not dropped_any_retained_turn and isinstance(existing_cached.get("speakers"), dict)
                        else None
                    )
                    rebuilt_speakers = _rebuild_speakers_from_utts(merged_utts, vp_hints=old_spk_hints)
                    pruned_sim: dict[str, dict[str, float]] = {}
                    raw_old_sim = existing_cached.get("cluster_similarity_matrix")
                    if not dropped_any_retained_turn and isinstance(raw_old_sim, dict):
                        for la, row in raw_old_sim.items():
                            if la in rebuilt_speakers and isinstance(row, dict):
                                pruned_row = {
                                    lb: val
                                    for lb, val in row.items()
                                    if lb in rebuilt_speakers and isinstance(val, (int, float))
                                }
                                if pruned_row:
                                    pruned_sim[la] = pruned_row
                    merged_payload["diarized"] = bool(rebuilt_speakers) and bool(existing_cached.get("diarized"))
                    merged_payload["speaker_count"] = len(rebuilt_speakers)
                    merged_payload["sim_threshold"] = existing_cached.get("sim_threshold", effective_sim_threshold)
                    merged_payload["forced_num_speakers"] = existing_cached.get("forced_num_speakers")
                    merged_payload["speakers"] = rebuilt_speakers
                    merged_payload["cluster_similarity_matrix"] = pruned_sim
                    merged_payload["utterances"] = merged_utts
                    if has_any_merged_emb and (retained_missing_any_emb or new_missing_any_emb or has_incompatible_emb_dims):
                        merged_payload["embeddings_incomplete"] = True
                    result = merged_payload
                    embeddings = [] if has_incompatible_emb_dims else (merged_embs if has_any_merged_emb else [])
                else:
                    # Fallback when previously diarized retained turns are missing acoustic vectors
                    # while new clips produced fresh embeddings: keep retained & new speaker labels
                    # strictly disjoint, recompute speaker summaries from `merged_utts`, and mark
                    # `embeddings_incomplete: True` so `recluster` refuses partial re-clustering and
                    # `--rebuild-embeddings` rebuilds full vectors.
                    surviving_retained_labels = {
                        str(u_m.get("speaker")).strip()
                        for idx_m, u_m in enumerate(merged_utts)
                        if idx_m in retained_utt_indices
                        and str(u_m.get("event") or "Speech") not in NON_SPEECH_EVENTS
                        and isinstance(u_m.get("speaker"), str)
                        and u_m["speaker"].strip()
                    }
                    used_labels = set(surviving_retained_labels)
                    spk_offset = 0

                    def _next_disjoint_speaker_label() -> str:
                        nonlocal spk_offset
                        while True:
                            cand_lbl = speaker_index_to_label(spk_offset)
                            spk_offset += 1
                            if cand_lbl not in used_labels:
                                used_labels.add(cand_lbl)
                                return cand_lbl

                    res_label_remap: dict[str, str] = {}
                    for idx_m, u_m in enumerate(merged_utts):
                        if idx_m in retained_utt_indices:
                            continue
                        if str(u_m.get("event") or "Speech") in NON_SPEECH_EVENTS:
                            continue
                        old_lbl = u_m.get("speaker")
                        if isinstance(old_lbl, str) and old_lbl.strip():
                            clean_old = old_lbl.strip()
                            if clean_old not in res_label_remap:
                                res_label_remap[clean_old] = _next_disjoint_speaker_label()
                            u_m["speaker"] = res_label_remap[clean_old]

                    _revalidate_fallback_sim_to_prev(
                        merged_utts, merged_embs, merged_utt_origins, allow_result_origins=True
                    )
                    combined_vp_hints: dict[str, dict[str, Any]] = {}
                    if not dropped_any_retained_turn and isinstance(existing_cached.get("speakers"), dict):
                        for k_ex, v_ex in existing_cached["speakers"].items():
                            if k_ex in surviving_retained_labels and isinstance(v_ex, dict):
                                combined_vp_hints[k_ex] = v_ex
                    if isinstance(result.get("speakers"), dict):
                        for k_res, v_res in result["speakers"].items():
                            mapped_lbl = res_label_remap.get(str(k_res).strip())
                            if mapped_lbl and isinstance(v_res, dict):
                                combined_vp_hints[mapped_lbl] = v_res

                    rebuilt_speakers = _rebuild_speakers_from_utts(merged_utts, vp_hints=combined_vp_hints)
                    merged_payload["diarized"] = bool(rebuilt_speakers)
                    merged_payload["speaker_count"] = len(rebuilt_speakers)
                    merged_payload["sim_threshold"] = result.get("sim_threshold", effective_sim_threshold)
                    merged_payload["forced_num_speakers"] = result.get("forced_num_speakers")
                    merged_payload["speakers"] = rebuilt_speakers
                    merged_payload["cluster_similarity_matrix"] = {}
                    merged_payload["embeddings_incomplete"] = True
                    merged_payload["utterances"] = merged_utts
                    result = merged_payload
                    embeddings = [] if has_incompatible_emb_dims else merged_embs
        try:
            save_cached_transcript(
                cache_dir,
                g.group_id,
                result,
                embeddings=embeddings,
                source_dirs=dirs,
                expected_cache_digest=existing_cached_digest,
                allow_malformed_repair=bool(args.force),
            )
        except ValueError as exc:
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(cache_dir),
                            "reason": "unowned_cache_file",
                        }
                    ],
                },
                rebuild_failure=bool(rebuild_embeddings),
            )
            print(
                f"Deferred {g.group_id[:8]}: {exc} Preserved existing file on disk.",
                file=sys.stderr,
            )
            continue
        except CacheConflictError as exc:
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(cache_dir),
                            "reason": "concurrent_cache_modification",
                        }
                    ],
                },
                rebuild_failure=bool(rebuild_embeddings),
            )
            print(
                f"Deferred {g.group_id[:8]}: {exc} Preserved the newer cache on disk; rerun `transcribe` if needed.",
                file=sys.stderr,
            )
            continue
        except OSError as exc:
            _record_group_deferral(
                {
                    "group_id": g.group_id,
                    "pending_audio_segments": [],
                    "missing_audio_segments": [],
                    "corrupted_audio_segments": [
                        {
                            "segment_id": g.group_id,
                            "path": str(getattr(exc, "filename", None) or cache_dir),
                            "reason": _classify_os_error(exc),
                            "error": str(exc),
                        }
                    ],
                },
                rebuild_failure=bool(rebuild_embeddings),
            )
            print(
                f"Deferred {g.group_id[:8]}: failed to write transcript cache ({exc}); continuing remaining groups.",
                file=sys.stderr,
            )
            continue
        processed += 1
        print(
            f"Transcribed {g.group_id[:8]} ({len(g.segments)} segs, {result['speaker_count']} speakers, "
            f"{len(result['utterances'])} utterances, {result['elapsed_ms']} ms)",
            file=sys.stderr,
        )

    hard_failures = [
        item
        for item in deferred_pending_audio
        if bool(
            item.get("corrupted_audio_segments")
            or item.get("timed_out_audio_segments")
            or item.get("diarization_model_missing")
            or item.get("unverified_audio_duration_segments")
            or item.get("embeddings_not_rebuilt")
        )
    ]

    unavailable_roots = list(stats.get("unavailable_roots") or [])
    unreadable_only_roots = list(stats.get("unreadable_only_roots") or [])
    pending_sync_only_roots = list(stats.get("pending_sync_only_roots") or [])
    cloud_only_roots = list(stats.get("cloud_only_roots") or [])
    empty_roots = list(stats.get("empty_roots") or [])
    unusable_walked_set = (
        set(unreadable_only_roots) | set(pending_sync_only_roots) | set(cloud_only_roots) | set(empty_roots)
    )
    usable_walked_roots = [w for w in (stats.get("walked_roots") or []) if w not in unusable_walked_set]
    all_roots_unusable = (
        not usable_walked_roots
        and bool(
            unavailable_roots
            or unreadable_only_roots
            or pending_sync_only_roots
            or cloud_only_roots
            or empty_roots
        )
    )
    if unavailable_roots:
        bad_roots = ", ".join(str(item.get("path") or "") for item in unavailable_roots[:5])
        print(
            f"Warning: {len(unavailable_roots)} requested sync root(s) unavailable during `transcribe` ({bad_roots}).",
            file=sys.stderr,
        )
    if unreadable_only_roots:
        unr_str = ", ".join(str(p) for p in unreadable_only_roots[:5])
        print(
            f"Warning: {len(unreadable_only_roots)} requested sync root(s) contained only unreadable recording files/directories during `transcribe` ({unr_str}).",
            file=sys.stderr,
        )
    if pending_sync_only_roots:
        pend_str = ", ".join(str(p) for p in pending_sync_only_roots[:5])
        print(
            f"Warning: {len(pending_sync_only_roots)} requested sync root(s) contain only unpaired audio/transcript files awaiting matching `.json` manifests during `transcribe` ({pend_str}).",
            file=sys.stderr,
        )
    if cloud_only_roots:
        cloud_str = ", ".join(str(p) for p in cloud_only_roots[:5])
        print(
            f"Warning: {len(cloud_only_roots)} requested sync root(s) have only cloud-only placeholders awaiting download ({cloud_str}).",
            file=sys.stderr,
        )
    if empty_roots:
        empty_str = ", ".join(str(p) for p in empty_roots[:5])
        print(
            f"Warning: {len(empty_roots)} requested sync root(s) empty during `transcribe` ({empty_str}).",
            file=sys.stderr,
        )

    # Surface pre-group discovery failures in BOTH unfiltered and `--limit` batch runs (since an
    # unreadable manifest/zip/subdir could be one of the most recent recordings `--limit` was meant
    # to transcribe); only `--group` and `--date` narrow the batch to a targeted subset.
    # For selected groups, ALSO surface unreadable preferred phone transcript sidecars (such as a
    # malformed `.transcript-v1.json` or unreadable `.txt` sidecar when `not --include-existing`
    # and no valid phone text was loaded) so ASR does not silently succeed without naming the lost
    # transcript sidecar. Files belonging solely to unselected groups stay excluded.
    should_report_discovery_failures = args.group is None and args.date is None
    selected_unreadable_tx_paths: set[str] = set()
    if not args.include_existing:
        for grp in groups:
            for seg in grp.segments:
                if seg.transcript_unreadable and not (seg.existing_transcript or "").strip():
                    for attr_p in seg.attributed_transcript_error_paths:
                        if attr_p:
                            selected_unreadable_tx_paths.add(attr_p)

    reported_failure_paths: set[str] = set()
    for hf in hard_failures + failed_embedding_rebuilds:
        for key in ("corrupted_audio_segments", "timed_out_audio_segments"):
            for entry in hf.get(key) or ():
                if isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"]:
                    reported_failure_paths.add(entry["path"])
                    if "::" in entry["path"]:
                        reported_failure_paths.add(entry["path"].split("::", 1)[0])
    unavailable_root_paths = {str(item.get("path") or "") for item in unavailable_roots}
    all_unreadable_files = stats.get("unreadable_files") or []
    discovery_unreadable_files: list[dict[str, Any]] = []
    for item in all_unreadable_files:
        item_path = str(item.get("path") or "")
        if item_path in reported_failure_paths:
            continue
        if item_path in selected_unreadable_tx_paths:
            discovery_unreadable_files.append(item)
            continue
        if item_path in all_discovered_group_paths:
            continue
        if should_report_discovery_failures and not bool(item.get("unrelated_json")):
            discovery_unreadable_files.append(item)
    discovery_unreadable_dirs = (
        [
            item
            for item in (stats.get("unreadable_dirs") or [])
            if str(item.get("path") or "") not in unavailable_root_paths
        ]
        if should_report_discovery_failures
        else []
    )
    batch_discovery_failures = discovery_unreadable_files + discovery_unreadable_dirs
    if batch_discovery_failures:
        bad_disc = ", ".join(str(item.get("path") or "") for item in batch_discovery_failures[:5])
        print(
            f"Warning: {len(batch_discovery_failures)} unreadable recording file/directory failure(s) occurred during discovery ({bad_disc}).",
            file=sys.stderr,
        )

    summary: dict[str, Any] = {
        "processed": processed,
        "skipped": skipped,
        "deferred_pending_audio": len(deferred_pending_audio),
        "inventory_complete": inventory_complete,
        "cache_dir": str(cache_dir),
    }
    if unavailable_roots:
        summary["unavailable_roots"] = unavailable_roots
    if unreadable_only_roots:
        summary["unreadable_only_roots"] = unreadable_only_roots
    if pending_sync_only_roots:
        summary["pending_sync_only_roots"] = pending_sync_only_roots
    if cloud_only_roots:
        summary["cloud_only_roots"] = cloud_only_roots
    if empty_roots:
        summary["empty_roots"] = empty_roots
    if discovery_unreadable_files:
        summary["unreadable_files"] = discovery_unreadable_files
    if discovery_unreadable_dirs:
        summary["unreadable_dirs"] = discovery_unreadable_dirs
    if deferred_pending_audio:
        summary["deferred_groups"] = deferred_pending_audio
    total_failed = len(hard_failures) + len(batch_discovery_failures) + len(failed_embedding_rebuilds)
    if total_failed > 0:
        summary["failed"] = total_failed
    if hard_failures:
        summary["failed_groups"] = hard_failures
    if batch_discovery_failures:
        summary["discovery_failures"] = len(batch_discovery_failures)
    if failed_embedding_rebuilds:
        summary["failed_embedding_rebuilds"] = len(failed_embedding_rebuilds)
        summary["failed_rebuild_groups"] = failed_embedding_rebuilds
    print(json.dumps(summary, ensure_ascii=False))
    if all_roots_unusable:
        return 2
    return 1 if (failed_embedding_rebuilds or hard_failures or batch_discovery_failures) else 0


def cmd_recluster(args: argparse.Namespace) -> int:
    """Instant sub-second reclustering on cached embeddings using LLM-estimated `--num-speakers K`."""
    cache_dir = default_transcript_cache_dir()
    try:
        group_id = _resolve_cached_group_id(cache_dir, args.group)
    except OSError as exc:
        print(
            json.dumps(
                {
                    "error": (
                        f"Cannot list transcript cache directory '{cache_dir}' to resolve group prefix "
                        f"'{args.group}': {exc}. Pass the exact full `--group` ID or restore read/list "
                        "permissions on the cache directory."
                    )
                },
                ensure_ascii=False,
            )
        )
        return 1
    if not group_id:
        print(json.dumps({"error": f"No unique cached transcript found for group prefix '{args.group}'."}))
        return 1
    cached, embeddings, expected_cache_digest = _load_cached_transcript_and_embeddings_with_digest(
        cache_dir, group_id
    )
    embeddings_incomplete = isinstance(cached, dict) and (
        bool(cached.get("embeddings_incomplete"))
        or (
            embeddings is not None
            and isinstance(cached.get("utterances"), list)
            and _has_missing_eligible_speech_embedding(
                cached.get("utterances") or [],
                embeddings,
            )
        )
    )
    if not cached or embeddings is None or embeddings_incomplete:
        cached_dirs = (
            [d for d in cached.get("requested_dirs", []) if isinstance(d, str) and d != ""]
            if isinstance(cached, dict)
            else []
        )
        if not cached_dirs:
            cached_dirs = (
                [d for d in cached.get("scanned_dirs", []) if isinstance(d, str) and d != ""]
                if isinstance(cached, dict)
                else []
            )
        stored_sigs_rec = (
            _signature_tuples(cached.get("source_segments"))
            if isinstance(cached, dict) and "source_segments" in cached
            else None
        )
        has_verifiable_membership = stored_sigs_rec is not None
        seg_desc = (
            f"all {len(stored_sigs_rec)} cached segment(s)"
            if stored_sigs_rec
            else "all original segments"
        )
        quoted_group = shlex.quote(group_id)
        dir_flags = (
            " ".join(f"--dir {shlex.quote(d)}" for d in cached_dirs)
            if cached_dirs
            else "--dir <YOUR_ORIGINAL_SYNC_DIR>"
        )
        check_cmd = f"check {dir_flags}"
        cached_utts_rec = cached.get("utterances") if isinstance(cached, dict) else None
        cached_reused_any = isinstance(cached, dict) and bool(
            cached.get("reused_existing_segments") or cached.get("reused_existing_signatures")
        )
        def _utt_is_embedding_eligible(u: Any) -> bool:
            if not isinstance(u, dict):
                return False
            if u.get("source") == "existing":
                return False
            if str(u.get("event") or "Speech") in NON_SPEECH_EVENTS:
                return False
            explicit_elig = u.get("embedding_eligible")
            if isinstance(explicit_elig, bool):
                return explicit_elig
            dur_u = _safe_timestamp_or_zero(u.get("end")) - _safe_timestamp_or_zero(u.get("start"))
            return dur_u >= 0.4

        cached_asr_has_no_speech = (
            has_verifiable_membership
            and isinstance(cached, dict)
            and cached.get("engine") == "sensevoice-small"
            and not cached_reused_any
            and isinstance(cached_utts_rec, list)
            and not any(_utt_is_embedding_eligible(u) for u in cached_utts_rec)
        )
        if embeddings_incomplete and has_verifiable_membership:
            rerun_cmd = f"transcribe {dir_flags} --rebuild-embeddings --include-existing --group={quoted_group}"
            hint_msg = (
                f"Cached embeddings for '{group_id}' are incomplete (previously diarized turns are missing "
                "acoustic vectors, so reclustering would drop their speaker evidence). "
                f"First run `{check_cmd}` to verify audio is downloaded, then rebuild full embeddings with `{rerun_cmd}`."
            )
        elif embeddings_incomplete:
            list_cmd = f"list {dir_flags}"
            rerun_cmd = f"transcribe {dir_flags} --force --include-existing --group={quoted_group}"
            hint_msg = (
                f"Cached embeddings for legacy cache '{group_id}' are incomplete (previously diarized turns are "
                "missing acoustic vectors, so reclustering would drop their speaker evidence, and this pre-upgrade "
                "cache lacks recorded `source_segments` so segment membership cannot be verified automatically). "
                f"First run `{check_cmd}` and `{list_cmd}` to confirm {seg_desc} and audio are local/downloaded, "
                f"then explicitly rebuild with `{rerun_cmd}`."
            )
        elif cached_asr_has_no_speech:
            hint_msg = (
                f"No cached embeddings for '{group_id}': cached ASR transcript contains no embeddable speech "
                "(only silent, non-speech, or speech chunks too short for speaker embeddings), so speaker "
                "reclustering is unavailable."
            )
        elif has_verifiable_membership:
            rerun_cmd = f"transcribe {dir_flags} --rebuild-embeddings --include-existing --group={quoted_group}"
            hint_msg = (
                f"No cached embeddings for '{group_id}'. "
                f"First run `{check_cmd}` to verify audio is downloaded, "
                f"then run `{rerun_cmd}` (which verifies {seg_desc} are present before rebuilding embeddings "
                "so a missing segment cannot be discarded)."
            )
        else:
            list_cmd = f"list {dir_flags}"
            rerun_cmd = f"transcribe {dir_flags} --force --include-existing --group={quoted_group}"
            hint_msg = (
                f"No cached embeddings for legacy cache '{group_id}' (pre-upgrade cache without recorded "
                "`source_segments`, so segment membership cannot be verified automatically). "
                f"First run `{check_cmd}` and `{list_cmd}` to confirm {seg_desc} and audio are local/downloaded, "
                f"then explicitly rebuild with `{rerun_cmd}`."
            )
        err_payload: dict[str, Any] = {"error": hint_msg}
        if cached_dirs:
            err_payload["recorded_dirs"] = cached_dirs
        print(json.dumps(err_payload))
        return 1

    if args.sim_threshold is not None and not _is_valid_sim_threshold(args.sim_threshold):
        print(
            json.dumps(
                {"error": f"Invalid --sim-threshold {args.sim_threshold!r}: expected a finite float in [-1.0, 1.0]."}
            )
        )
        return 1

    effective_sim_threshold = float(args.sim_threshold) if args.sim_threshold is not None else None
    if effective_sim_threshold is None:
        cached_thresh = cached.get("sim_threshold")
        if _is_valid_sim_threshold(cached_thresh):
            effective_sim_threshold = float(cached_thresh)
        else:
            effective_sim_threshold = DEFAULT_SIM_THRESHOLD

    clustered = cluster_utterance_embeddings(
        cached.get("utterances") or [],
        embeddings,
        sim_threshold=effective_sim_threshold,
        num_speakers=args.num_speakers,
    )
    updated = dict(cached)
    updated["schema_version"] = 2
    updated["diarized"] = clustered["diarized"]
    updated["speaker_count"] = clustered["speaker_count"]
    updated["sim_threshold"] = clustered["sim_threshold"]
    updated["forced_num_speakers"] = clustered["forced_num_speakers"]
    updated["speakers"] = clustered["speakers"]
    updated["cluster_similarity_matrix"] = clustered["cluster_similarity_matrix"]
    updated["utterances"] = clustered["utterances"]
    recluster_source_dirs: list[str] = []
    for root_key in ("scanned_dirs", "requested_dirs"):
        for d in (cached.get(root_key) or []):
            if isinstance(d, str) and d != "" and d not in recluster_source_dirs:
                recluster_source_dirs.append(d)
    overlap_rec = _cache_dir_overlaps_source_dirs(cache_dir, recluster_source_dirs)
    if overlap_rec is not None:
        print(
            json.dumps(
                {
                    "error": (
                        f"Refusing to write transcript cache inside or overlapping read-only recording source "
                        f"directory (`RFA_TRANSCRIPTS_DIR={cache_dir}` overlaps `{overlap_rec}`)."
                    )
                },
                ensure_ascii=False,
            )
        )
        return 1
    try:
        save_cached_transcript(
            cache_dir,
            group_id,
            updated,
            source_dirs=recluster_source_dirs,
            expected_cache_digest=expected_cache_digest,
        )
    except CacheConflictError as exc:
        print(
            json.dumps(
                {
                    "error": (
                        f"Cache for '{group_id}' changed concurrently before recluster commit ({exc}); "
                        "rerun `recluster` on the latest transcript."
                    )
                },
                ensure_ascii=False,
            )
        )
        return 1
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": f"Failed to persist reclustered transcript/embeddings for '{group_id}': {exc}"}, ensure_ascii=False))
        return 1
    print(
        json.dumps(
            {
                "group_id": group_id,
                "speaker_count": updated["speaker_count"],
                "speakers": updated["speakers"],
                "cluster_similarity_matrix": updated["cluster_similarity_matrix"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    """Save a confirmed speaker's voiceprint centroid into `~/.cache/record-for-agent/voiceprints.json`."""
    import numpy as np

    cache_dir = default_transcript_cache_dir()
    try:
        group_id = _resolve_cached_group_id(cache_dir, args.group)
    except OSError as exc:
        print(
            json.dumps(
                {
                    "error": (
                        f"Cannot list transcript cache directory '{cache_dir}' to resolve group prefix "
                        f"'{args.group}': {exc}. Pass the exact full `--group` ID or restore read/list "
                        "permissions on the cache directory."
                    )
                },
                ensure_ascii=False,
            )
        )
        return 1
    if not group_id:
        print(json.dumps({"error": f"No unique cached transcript found for group prefix '{args.group}'."}))
        return 1
    cached, embeddings = load_cached_transcript_and_embeddings(cache_dir, group_id)
    if not cached or embeddings is None:
        print(json.dumps({"error": f"No cached embeddings for '{group_id}'."}))
        return 1

    target_label = args.speaker.strip()
    utterances = cached.get("utterances") or []
    vecs = []
    for i, utt in enumerate(utterances):
        if utt.get("speaker") == target_label and i < len(embeddings) and embeddings[i] is not None:
            u_s = _finite_timestamp(utt.get("start", 0.0))
            u_e = _finite_timestamp(utt.get("end", u_s if u_s is not None else 0.0))
            if u_s is None or u_e is None:
                continue
            dur = u_e - u_s
            if dur >= MIN_CLUSTER_DURATION_S:
                v = _l2_normalize(embeddings[i])
                if v is not None:
                    vecs.append(v)
    if not vecs:
        print(json.dumps({"error": f"No valid speech embeddings found for '{target_label}' in group '{group_id[:8]}'."}))
        return 1

    new_centroid = _l2_normalize(np.stack(vecs, axis=0).mean(axis=0))
    db = load_voiceprints()
    existing = db.get(args.name)
    if existing and isinstance(existing.get("embedding"), list) and not args.replace:
        old_vec = _l2_normalize(existing["embedding"])
        old_n = int(existing.get("sample_count", 1))
        combined = _l2_normalize(old_vec * old_n + new_centroid * len(vecs))
        total_n = old_n + len(vecs)
    else:
        combined = new_centroid
        total_n = len(vecs)

    db[args.name] = {
        "embedding": [round(float(x), 6) for x in combined.tolist()],
        "sample_count": total_n,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "last_group_id": group_id,
    }
    vp_path = save_voiceprints(db)
    print(
        json.dumps(
            {
                "enrolled": args.name,
                "from_group": group_id,
                "from_speaker": target_label,
                "samples_added": len(vecs),
                "total_samples": total_n,
                "voiceprints_path": str(vp_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def cmd_voiceprints(args: argparse.Namespace) -> int:
    db = load_voiceprints()
    summary = {
        name: {
            "sample_count": info.get("sample_count"),
            "updated_at": info.get("updated_at"),
            "last_group_id": info.get("last_group_id"),
        }
        for name, info in db.items()
    }
    print(json.dumps({"voiceprints_path": str(default_voiceprints_path()), "speakers": summary}, ensure_ascii=False, indent=2))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    dirs = _parse_dirs(args.dir)
    fp_cache: dict[tuple[str, str], str | None] = {}
    groups, stats = discover_groups(dirs, fingerprint_cache=fp_cache)
    if (
        stats.get("unavailable_roots")
        or stats.get("empty_roots")
        or stats.get("cloud_only_roots")
        or stats.get("unreadable_only_roots")
        or stats.get("pending_sync_only_roots")
    ):
        return _emit_unavailable_roots_error("export", stats)
    walked_roots = _NormalizedPathSet(
        stats["walked_roots"],
        pinned_roots=stats.get("walked_root_identities") or (),
    )
    incomplete_paths = _incomplete_path_set_from_stats(stats)
    hashless_conflicts_by_group: dict[str, list[dict[str, str]]] = stats.get("hashless_conflict_groups") or {}
    cache_dir = default_transcript_cache_dir()

    all_discovered_groups = list(groups)
    if args.date:
        groups = [g for g in groups if g.local_date_str() == args.date]
    if args.group is not None:
        target_group = args.group.strip().lower()
        if not target_group:
            print(
                json.dumps(
                    {"error": f"Invalid --group value {args.group!r}: expected a non-empty group ID or prefix."},
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 1
        all_exact_matches = [g for g in all_discovered_groups if g.group_id == target_group]
        if all_exact_matches:
            groups = [g for g in all_exact_matches if not args.date or g.local_date_str() == args.date]
        else:
            groups = [g for g in groups if g.group_id.startswith(target_group)]
    if args.limit and args.limit > 0:
        groups = groups[-args.limit :]

    speaker_map: dict[str, str] = {}
    if args.speakers:
        parsed = json.loads(args.speakers)
        if isinstance(parsed, dict):
            speaker_map = {str(k): str(v) for k, v in parsed.items()}

    _emit_partial_scan_warning_if_incomplete("export", all_discovered_groups, stats)

    if args.format == "json":
        out = []
        for g in groups:
            group_conflicts = _group_conflicting_segment_issues(g, hashless_conflicts_by_group.get(g.group_id))
            conflict_seg_sigs, conflict_seg_id_set = _conflicting_segment_sigs_and_ids(g, group_conflicts)
            conflict_seg_ids = sorted(conflict_seg_id_set)
            raw_cached = load_cached_transcript(cache_dir, g.group_id)
            valid_cached = (
                raw_cached
                if (
                    _is_readable_cached_transcript(
                        raw_cached,
                        g,
                        scanned_dirs=walked_roots,
                        incomplete_paths=incomplete_paths,
                        fingerprint_cache=fp_cache,
                    )
                    or (
                        g.has_existing_transcript
                        and _has_verified_audio_duration_for_export(
                            raw_cached, g, fingerprint_cache=fp_cache
                        )
                    )
                )
                else None
            )
            scoped_cached, _, _, _, _ = _scope_cached_transcript_for_group(
                valid_cached,
                g,
                scanned_dirs=walked_roots,
                incomplete_paths=incomplete_paths,
                fingerprint_cache=fp_cache,
                conflict_issues=group_conflicts,
            )
            transcript_payload = (
                scoped_cached
                if scoped_cached is not None
                else _build_existing_transcript_payload(g, conflict_issues=group_conflicts)
            )
            duration_source = (
                transcript_payload
                if transcript_payload is not None
                else _build_verified_duration_timeline(raw_cached, g, fingerprint_cache=fp_cache)
            )
            group_seq_gaps = _detect_missing_sequence_gaps([g])
            non_conflicting_export_segs = [
                s for s in g.segments if (s.segment_id, s.sha256, s.sequence) not in conflict_seg_sigs
            ]
            export_item: dict[str, Any] = {
                "group_id": g.group_id,
                "started_at": format_timestamp(g.started_at_ms, g.timezone_id),
                "duration_seconds": round(_effective_group_duration_seconds(g, duration_source), 1),
                "location": next((s.location for s in non_conflicting_export_segs if s.location), None),
                "biometrics": summarize_group_biometrics(g, exclude_segment_sigs=conflict_seg_sigs),
                "markers": [m for s in non_conflicting_export_segs for m in s.markers],
                "transcript": transcript_payload,
            }
            if group_seq_gaps:
                export_item["partial"] = True
                export_item["missing_sequence_gaps"] = group_seq_gaps
            if group_conflicts:
                export_item["has_conflicting_copies"] = True
                export_item["conflicting_segments"] = conflict_seg_ids
                export_item["conflict_details"] = group_conflicts
            out.append(export_item)
        print(json.dumps(_sanitize_json_numbers(out), ensure_ascii=False, indent=2, allow_nan=False))
        return 0

    rendered = []
    export_pinned_dirs = list(stats.get("scan_time_roots") or [])
    for g in groups:
        group_conflicts = _group_conflicting_segment_issues(g, hashless_conflicts_by_group.get(g.group_id))
        raw_cached = load_cached_transcript(cache_dir, g.group_id)
        cached = (
            raw_cached
            if (
                _is_readable_cached_transcript(
                    raw_cached,
                    g,
                    scanned_dirs=walked_roots,
                    incomplete_paths=incomplete_paths,
                    fingerprint_cache=fp_cache,
                )
                or (
                    g.has_existing_transcript
                    and _has_verified_audio_duration_for_export(
                        raw_cached, g, fingerprint_cache=fp_cache
                    )
                )
            )
            else None
        )
        rendered.append(
            render_group_markdown(
                g,
                cached,
                speaker_map,
                scanned_dirs=walked_roots,
                cli_dirs=export_pinned_dirs or dirs,
                incomplete_paths=incomplete_paths,
                fingerprint_cache=fp_cache,
                duration_fallback_cached=raw_cached,
                conflict_issues=group_conflicts,
            )
        )
    print("\n---\n\n".join(rendered))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rfa-context",
        description="Zero-API local ingestion, original-language ASR, and Dual-Factor speaker diarization for Record for Agent.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Verify sync folder connectivity and inventory all recordings.")
    p_check.add_argument("--dir", action="append", help="Sync folder path (repeatable; auto-discovers native iCloud Drive folder by default).")
    p_check.add_argument("--models-dir", help="Custom model cache directory.")
    p_check.set_defaults(func=cmd_check)

    p_setup = sub.add_parser("setup", help="Download zero-API SenseVoice-Small + Silero-VAD + 3D-Speaker ONNX models.")
    p_setup.add_argument("--models-dir", help="Custom model cache directory.")
    p_setup.add_argument("--no-diarize", action="store_true", help="Skip downloading 3D-Speaker voiceprint model.")
    p_setup.set_defaults(func=cmd_setup)

    p_list = sub.add_parser("list", help="List grouped recording sessions.")
    p_list.add_argument("--dir", action="append", help="Sync folder path (repeatable).")
    p_list.add_argument("--date", help="Filter by YYYY-MM-DD.")
    p_list.add_argument("--limit", type=int, default=20, help="Max sessions to return (default 20).")
    p_list.set_defaults(func=cmd_list)

    p_tx = sub.add_parser("transcribe", help="Run local original-language ASR + 3D-Speaker voiceprint clustering.")
    p_tx.add_argument("--dir", action="append", help="Sync folder path (repeatable).")
    p_tx.add_argument("--models-dir", help="Custom model cache directory.")
    p_tx.add_argument("--date", help="Filter by YYYY-MM-DD.")
    p_tx.add_argument("--group", help="Filter by recordingGroup.id prefix.")
    p_tx.add_argument("--limit", type=int, default=0, help="Transcribe only the most recent N sessions (0 = all).")
    p_tx.add_argument("--threads", type=int, default=4, help="CPU threads (default 4).")
    p_tx.add_argument("--no-diarize", action="store_true", help="Disable voiceprint embedding extraction.")
    p_tx.add_argument(
        "--sim-threshold",
        type=float,
        default=None,
        help=f"Cosine similarity merge threshold (default {DEFAULT_SIM_THRESHOLD}; preserves cached custom threshold during automatic refresh).",
    )
    p_tx.add_argument("--num-speakers", type=int, default=None, help="Optional LLM-guided speaker count constraint.")
    p_tx.add_argument("--force", action="store_true", help="Re-transcribe even if cached.")
    p_tx.add_argument(
        "--rebuild-embeddings",
        action="store_true",
        help="Re-run ASR + diarization to rebuild missing voiceprint embeddings while verifying all cached segments are still present.",
    )
    p_tx.add_argument("--include-existing", action="store_true", help="Also transcribe segments that already carry on-device text.")
    p_tx.set_defaults(func=cmd_transcribe)

    p_re = sub.add_parser("recluster", help="Instantly re-cluster cached voiceprint embeddings with LLM-guided speaker count.")
    p_re.add_argument("--group", required=True, help="recordingGroup.id prefix.")
    p_re.add_argument("--num-speakers", type=int, default=None, help="LLM-estimated number of speakers (e.g. 1, 2, 3).")
    p_re.add_argument(
        "--sim-threshold",
        type=float,
        default=None,
        help=f"Cosine similarity merge threshold (default {DEFAULT_SIM_THRESHOLD}; preserves cached threshold when omitted).",
    )
    p_re.set_defaults(func=cmd_recluster)

    p_en = sub.add_parser("enroll", help="Save a confirmed speaker's voiceprint locally for cross-day auto-recognition.")
    p_en.add_argument("--group", required=True, help="recordingGroup.id prefix.")
    p_en.add_argument("--speaker", required=True, help='Speaker label from transcript (e.g. "Speaker A").')
    p_en.add_argument("--name", required=True, help='Confirmed display name (e.g. "我" or "Alex").')
    p_en.add_argument("--replace", action="store_true", help="Replace existing voiceprint instead of averaging.")
    p_en.set_defaults(func=cmd_enroll)

    p_vp = sub.add_parser("voiceprints", help="List locally enrolled cross-day speaker voiceprints.")
    p_vp.set_defaults(func=cmd_voiceprints)

    p_exp = sub.add_parser("export", help="Export rich agent-ready Markdown or JSON.")
    p_exp.add_argument("--dir", action="append", help="Sync folder path (repeatable).")
    p_exp.add_argument("--date", help="Filter by YYYY-MM-DD.")
    p_exp.add_argument("--group", help="Filter by recordingGroup.id prefix.")
    p_exp.add_argument("--limit", type=int, default=5, help="Export the most recent N sessions (default 5).")
    p_exp.add_argument("--speakers", help='JSON speaker rename map, e.g. \'{"Speaker A": "Me"}\'.')
    p_exp.add_argument("--format", choices=("markdown", "json"), default="markdown")
    p_exp.set_defaults(func=cmd_export)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
