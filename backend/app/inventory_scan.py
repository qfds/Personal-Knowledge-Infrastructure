"""Read-only inventory scanner prototype (stage 3 M3-4).

Spec: stage 3.1 spec v1.0 section 4.2/4.3, A5/A6/B2. Model: assets.py.

Guarantees:
  * Read-only: never modifies, moves or deletes scanned files, never
    ingests into documents. It only writes inventory/asset tables.
  * Full SHA-256 confirms identity/duplicates; size+mtime prescreen is
    recorded but never used as identity.
  * Every directory and file ends with an explicit status; scan failures
    (permission, vanished, symlink loop, changed-during-scan) are
    recorded as inventory_errors and block a COMPLETE verdict -- an
    abnormal scope is never reported complete (B2).
  * Resume: re-running with the same run_id re-walks the tree but
    already-classified manifest items are not re-registered or
    re-hashed (UNIQUE(run_id, relative_path) + state check).
  * Move/rename inference is evidence-based only: same content identity,
    exactly one candidate asset, and its old path no longer exists.
    Equal content alone never merges assets/documents (A6).
  * SOURCE_MISSING is only marked after a finished walk, and only for
    assets whose parent directory scanned COMPLETE -- absence under an
    inaccessible directory proves nothing.
"""
from __future__ import annotations

import fnmatch
import hashlib
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from . import assets as A

SCANNER_VERSION = "inventory-scan/1.0"
RULES_VERSION = "inventory-rules-v1"
_CHUNK = 1024 * 1024
_REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT (symlink/junction)


@dataclass
class ScanOptions:
    follow_symlinks: bool = False
    include_extensions: Optional[set] = None  # e.g. {".docx", ".pdf"}
    exclude_patterns: list = field(default_factory=list)  # fnmatch on rel
    interrupt_after_files: Optional[int] = None  # test/resume drill
    # Test hooks (documented, default None): before_hash(abs_path, rel)
    # runs after the first stat, before hashing -- used to construct
    # vanished / changed-during-scan scenarios deterministically.
    before_hash: Optional[Callable[[str, str], None]] = None
    scandir_fn: Callable = os.scandir  # injection for error scenarios


def _norm_rel(p: str) -> str:
    return p.replace("\\", "/")


def _is_reparse(entry) -> bool:
    try:
        attrs = entry.stat(follow_symlinks=False).st_file_attributes
    except (AttributeError, OSError):
        return False
    return bool(attrs & _REPARSE_POINT)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class InventoryScanner:
    def __init__(self, asset_store: A.AssetStore,
                 options: Optional[ScanOptions] = None):
        self.assets = asset_store
        self.opt = options or ScanOptions()

    # -- helpers ---------------------------------------------------------
    def _mirror_asset_state(self, asset_id: str, to_state: str,
                            run_id: str, document_id=None,
                            content_identity_id=None,
                            counters: Optional[dict] = None) -> None:
        """Mirror item classification onto the asset, explicitly.

        If the asset's current state cannot legally transition (e.g. it
        was INDEXED as its own document and this run classifies the copy
        DUPLICATE), the asset goes to PENDING for a human decision and
        the adjustment is counted -- never silently dropped.
        """
        try:
            self.assets.set_asset_state(
                asset_id, to_state, reason="inventory classification",
                run_id=run_id, document_id=document_id,
                content_identity_id=content_identity_id)
        except A.AssetError:
            current = self.assets.get_asset(asset_id)["current_state"]
            if current == to_state:
                raise
            self.assets.set_asset_state(
                asset_id, "PENDING",
                reason=f"classification {to_state} conflicts with asset "
                       f"state {current}; needs decision",
                run_id=run_id, document_id=document_id,
                content_identity_id=content_identity_id)
            if counters is not None:
                counters["asset_state_adjusted"] += 1

    def _resolve_asset(self, root_path: str, rel: str, full: str,
                       content_identity_id: str, run_id: str,
                       seen_paths: set, counters: dict) -> tuple[str, str]:
        """Return (asset_id, location_id) for a hashed file."""
        existing = self.assets.find_asset_by_current_location(root_path, rel)
        if existing:
            asset_id = str(existing["id"])
            location_id = self.assets.upsert_location(
                asset_id, root_path, rel, full)
            return asset_id, location_id
        # Move/rename inference: exactly one asset with this content whose
        # current path is under this root, was not seen in this scan, and
        # no longer exists on disk.
        candidates = []
        for cand in self.assets.find_assets_by_content_identity(
                content_identity_id):
            old_rel = cand.get("current_relative_path")
            if cand.get("current_root_path") != root_path or not old_rel:
                continue
            if _norm_rel(old_rel) in seen_paths:
                continue
            if os.path.exists(os.path.join(root_path, old_rel)):
                continue
            candidates.append(cand)
        if len(candidates) == 1:
            asset_id = str(candidates[0]["id"])
            location_id = self.assets.upsert_location(
                asset_id, root_path, rel, full)
            counters["moved_assets"] += 1
            return asset_id, location_id
        asset_id = self.assets.create_asset(
            content_identity_id=content_identity_id, run_id=run_id)
        location_id = self.assets.upsert_location(
            asset_id, root_path, rel, full)
        return asset_id, location_id

    # -- main scan ---------------------------------------------------------
    def scan(self, root: str, run_id: Optional[str] = None,
             reconcile_documents: bool = True) -> dict:
        root_path = os.path.abspath(root)
        if not os.path.isdir(root_path):
            raise A.AssetError(
                f"scan root is not an existing directory: {root_path!r} "
                "(refusing to report an empty scan as complete)")
        started = time.time()
        counters = {"new_items": 0, "resumed_skipped": 0, "hashed": 0,
                    "bytes_hashed": 0, "changed_during_scan": 0,
                    "moved_assets": 0, "asset_state_adjusted": 0,
                    "source_missing_marked": 0, "classified_this_run": 0,
                    "duplicates_repointed": 0}
        if run_id is None:
            run_id = self.assets.create_run(
                root_path, RULES_VERSION, SCANNER_VERSION,
                follow_symlinks=self.opt.follow_symlinks,
                symlink_policy=("follow" if self.opt.follow_symlinks
                                else "record_only"),
                file_type_filter={
                    "include_extensions": sorted(
                        self.opt.include_extensions)
                    if self.opt.include_extensions else None},
                exclude_rules=list(self.opt.exclude_patterns))
            existing_items: dict[str, dict] = {}
        else:
            run = self.assets.get_run(run_id)
            if os.path.abspath(run["root_path"]) != root_path:
                raise A.AssetError(
                    f"resume root mismatch: run root {run['root_path']!r} "
                    f"vs {root_path!r}")
            self.assets.set_run_status(run_id, "RUNNING")
            existing_items = {
                _norm_rel(i["relative_path"]): i
                for i in self.assets.list_items(run_id)}

        docs = self.assets.documents_snapshot()
        doc_by_path = {_norm_rel(d["relative_path"]): d for d in docs}
        doc_by_sha: dict[str, dict] = {}
        for d in docs:
            if d["sha256"]:
                doc_by_sha.setdefault(d["sha256"], d)
        # Canonical (first, sorted-path) item per full SHA in this run;
        # seeded from a resumed run's already-classified items.
        canonical_by_sha: dict[str, str] = {}
        for rel in sorted(existing_items):
            item = existing_items[rel]
            if item["sha256"] and item["hash_status"] == "FULL_SHA256" \
                    and item["current_state"] in ("INDEXED", "PENDING"):
                canonical_by_sha.setdefault(item["sha256"],
                                            str(item["id"]))
        seen_paths: set[str] = set()
        completed_dirs: set[str] = set()
        interrupted = False

        # Iterative DFS, sorted entries for deterministic order.
        # Stack entries: (abs_dir, rel_dir, ancestor_realpaths)
        stack: list[tuple[str, str, frozenset]] = [
            (root_path, "", frozenset({os.path.realpath(root_path)}))]
        while stack and not interrupted:
            abs_dir, rel_dir, ancestors = stack.pop()
            try:
                with self.opt.scandir_fn(abs_dir) as it:
                    entries = sorted(it, key=lambda e: e.name.lower())
            except PermissionError as exc:
                self.assets.upsert_directory(
                    run_id, rel_dir, "INACCESSIBLE",
                    error_category="PERMISSION_DENIED", error_detail=str(exc))
                self.assets.record_error(
                    run_id, "PERMISSION_DENIED", rel_dir or ".", str(exc))
                continue
            except FileNotFoundError as exc:
                self.assets.upsert_directory(
                    run_id, rel_dir, "FAILED",
                    error_category="VANISHED", error_detail=str(exc))
                self.assets.record_error(
                    run_id, "VANISHED", rel_dir or ".", str(exc))
                continue
            except OSError as exc:
                self.assets.upsert_directory(
                    run_id, rel_dir, "FAILED",
                    error_category="IO_ERROR", error_detail=str(exc))
                self.assets.record_error(
                    run_id, "IO_ERROR", rel_dir or ".", str(exc))
                continue

            file_count = 0
            subdirs: list[tuple[str, str, frozenset]] = []
            for entry in entries:
                rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                rel = _norm_rel(rel)
                try:
                    is_dir = entry.is_dir(follow_symlinks=True)
                except OSError:
                    is_dir = False
                link_like = entry.is_symlink() or _is_reparse(entry)
                if is_dir:
                    if link_like and not self.opt.follow_symlinks:
                        self.assets.upsert_directory(
                            run_id, rel, "SKIPPED",
                            error_category="SYMLINK_SKIPPED",
                            error_detail="link-like directory not followed "
                                         "(record_only policy)")
                        self.assets.record_error(
                            run_id, "SYMLINK_SKIPPED", rel,
                            "link-like directory not followed")
                        continue
                    real = os.path.realpath(entry.path)
                    if real in ancestors:
                        self.assets.upsert_directory(
                            run_id, rel, "FAILED",
                            error_category="SYMLINK_LOOP",
                            error_detail=f"realpath {real} is an ancestor")
                        self.assets.record_error(
                            run_id, "SYMLINK_LOOP", rel,
                            f"realpath {real} is an ancestor")
                        continue
                    if any(fnmatch.fnmatch(rel, pat)
                           for pat in self.opt.exclude_patterns):
                        self.assets.upsert_directory(
                            run_id, rel, "SKIPPED",
                            error_detail="excluded by rule")
                        continue
                    subdirs.append((entry.path, rel,
                                    ancestors | {real}))
                    continue
                # ---- file (or link to file / special) ----
                file_count += 1
                seen_paths.add(rel)
                if rel in existing_items and \
                        existing_items[rel]["current_state"] != "DISCOVERED":
                    counters["resumed_skipped"] += 1
                    continue
                self._classify_file(
                    run_id, root_path, entry, rel, link_like,
                    doc_by_path, doc_by_sha, canonical_by_sha,
                    seen_paths, counters)
                counters["classified_this_run"] += 1
                if self.opt.interrupt_after_files is not None and \
                        counters["classified_this_run"] >= \
                        self.opt.interrupt_after_files:
                    interrupted = True
                    break
            if interrupted:
                self.assets.upsert_directory(
                    run_id, rel_dir, "SCANNING", file_count=file_count,
                    subdir_count=len(subdirs),
                    error_detail="interrupted; resume to finish")
                break
            self.assets.upsert_directory(
                run_id, rel_dir, "COMPLETE", file_count=file_count,
                subdir_count=len(subdirs))
            completed_dirs.add(rel_dir)
            # Push reversed so traversal order stays sorted.
            stack.extend(reversed(subdirs))

        if not interrupted:
            self._repoint_duplicates_to_indexed(run_id, counters)
            self._mark_source_missing(run_id, root_path, seen_paths,
                                      completed_dirs, counters)
        report = self.assets.finalize_run(
            run_id,
            status="INTERRUPTED" if interrupted else "COMPLETED",
            changed_during_scan_count=counters["changed_during_scan"])
        report.update({
            "interrupted": interrupted,
            "duration_s": round(time.time() - started, 3),
            "counters": counters,
        })
        if reconcile_documents:
            report["documents_reconciliation"] = \
                self.assets.reconcile_with_documents(run_id)
        return report

    def _classify_file(self, run_id, root_path, entry, rel, link_like,
                       doc_by_path, doc_by_sha, canonical_by_sha,
                       seen_paths, counters) -> None:
        ext = Path(entry.name).suffix.lower() or None
        try:
            st1 = entry.stat(follow_symlinks=True)
            size, mtime_ns = st1.st_size, st1.st_mtime_ns
            mtime = datetime.fromtimestamp(st1.st_mtime, tz=timezone.utc)
        except FileNotFoundError as exc:
            item_id, created = self.assets.register_item(
                run_id, rel, entry.name, extension=ext)
            counters["new_items"] += int(created)
            self.assets.record_error(run_id, "VANISHED", rel, str(exc))
            self.assets.set_item_state(
                item_id, "INACCESSIBLE", reason="vanished before stat",
                run_id=run_id, hash_status="HASH_FAILED")
            return
        except PermissionError as exc:
            item_id, created = self.assets.register_item(
                run_id, rel, entry.name, extension=ext)
            counters["new_items"] += int(created)
            self.assets.record_error(
                run_id, "PERMISSION_DENIED", rel, str(exc))
            self.assets.set_item_state(
                item_id, "INACCESSIBLE", reason="permission denied on stat",
                run_id=run_id, hash_status="HASH_FAILED")
            return

        item_id, created = self.assets.register_item(
            run_id, rel, entry.name, extension=ext, file_size=size,
            mtime=mtime,
            prescreen=A.prescreen_key(size, mtime.isoformat()))
        counters["new_items"] += int(created)

        if link_like and not self.opt.follow_symlinks:
            self.assets.record_error(
                run_id, "SYMLINK_SKIPPED", rel,
                "link-like file not followed (record_only policy)")
            self.assets.set_item_state(
                item_id, "SKIPPED", reason="symlink not followed",
                run_id=run_id, detail={"symlink": True})
            return
        if self.opt.include_extensions is not None \
                and ext not in self.opt.include_extensions:
            self.assets.set_item_state(
                item_id, "SKIPPED", reason="extension filter",
                run_id=run_id, detail={"extension": ext})
            return
        if any(fnmatch.fnmatch(rel, pat)
               for pat in self.opt.exclude_patterns):
            self.assets.set_item_state(
                item_id, "SKIPPED", reason="excluded by rule",
                run_id=run_id)
            return

        if self.opt.before_hash is not None:
            self.opt.before_hash(entry.path, rel)
        try:
            sha = _sha256_file(entry.path)
            st2 = os.stat(entry.path)
        except FileNotFoundError as exc:
            self.assets.record_error(run_id, "VANISHED", rel, str(exc))
            self.assets.set_item_state(
                item_id, "INACCESSIBLE", reason="vanished during scan",
                run_id=run_id, hash_status="HASH_FAILED")
            return
        except PermissionError as exc:
            self.assets.record_error(
                run_id, "PERMISSION_DENIED", rel, str(exc))
            self.assets.set_item_state(
                item_id, "INACCESSIBLE", reason="permission denied on read",
                run_id=run_id, hash_status="HASH_FAILED")
            return
        except OSError as exc:
            self.assets.record_error(run_id, "IO_ERROR", rel, str(exc))
            self.assets.set_item_state(
                item_id, "FAILED", reason="read error", run_id=run_id,
                hash_status="HASH_FAILED", detail={"error": str(exc)})
            return
        counters["hashed"] += 1
        counters["bytes_hashed"] += size
        if st2.st_size != size or st2.st_mtime_ns != mtime_ns:
            # A5: not the same snapshot; the computed hash is not trusted
            # as identity and completeness requires a rescan.
            counters["changed_during_scan"] += 1
            self.assets.record_error(
                run_id, "CHANGED_DURING_SCAN", rel,
                f"size {size}->{st2.st_size} or mtime changed during hash")
            self.assets.set_item_state(
                item_id, "PENDING", reason="changed during scan",
                run_id=run_id, hash_status="PRESCREEN_ONLY",
                detail={"changed_during_scan": True})
            return

        ci_id = self.assets.get_or_create_content_identity(sha, size)
        asset_id, location_id = self._resolve_asset(
            root_path, rel, entry.path, ci_id, run_id, seen_paths, counters)
        doc_path = doc_by_path.get(rel)
        if doc_path is not None and doc_path["sha256"] == sha:
            state, reason = "INDEXED", "path+sha256 match documents"
            document_id = str(doc_path["id"])
            if doc_path.get("current_version_id"):
                self.assets.link_document_version_content_identity(
                    str(doc_path["current_version_id"]), ci_id)
            canonical_by_sha.setdefault(sha, item_id)
            self.assets.set_item_state(
                item_id, state, reason=reason, run_id=run_id,
                asset_id=asset_id, location_id=location_id,
                document_id=document_id, sha256=sha,
                hash_status="FULL_SHA256")
            self._mirror_asset_state(asset_id, state, run_id,
                                     document_id=document_id,
                                     content_identity_id=ci_id,
                                     counters=counters)
        elif sha in canonical_by_sha:
            self.assets.set_item_state(
                item_id, "DUPLICATE",
                reason="full SHA-256 matches earlier item in run",
                run_id=run_id, asset_id=asset_id, location_id=location_id,
                duplicate_of_item_id=canonical_by_sha[sha], sha256=sha,
                hash_status="FULL_SHA256",
                detail={"content_identity_id": ci_id})
            self._mirror_asset_state(asset_id, "DUPLICATE", run_id,
                                     content_identity_id=ci_id,
                                     counters=counters)
        else:
            canonical_by_sha[sha] = item_id
            detail = {"content_identity_id": ci_id}
            document_id = None
            if doc_path is not None:
                detail["path_content_mismatch"] = True
                detail["document_sha256"] = doc_path["sha256"]
                document_id = str(doc_path["id"])
                reason = "same path, content differs from document"
            elif sha in doc_by_sha:
                detail["content_already_indexed_elsewhere"] = True
                document_id = str(doc_by_sha[sha]["id"])
                reason = "content indexed under another path; " \
                         "canonical copy not in this run"
            else:
                reason = "discovered, not ingested"
            self.assets.set_item_state(
                item_id, "PENDING", reason=reason, run_id=run_id,
                asset_id=asset_id, location_id=location_id,
                document_id=document_id, sha256=sha,
                hash_status="FULL_SHA256", detail=detail)
            self._mirror_asset_state(asset_id, "PENDING", run_id,
                                     content_identity_id=ci_id,
                                     counters=counters)

    def _repoint_duplicates_to_indexed(self, run_id, counters) -> None:
        """Canonical duplicate target should be the INDEXED copy.

        Traversal order may meet an un-ingested copy before the indexed
        one (e.g. root file before subdirectory file); without this
        post-pass the first copy stays PENDING and later copies point at
        it instead of at the indexed item, understating duplication.
        """
        items = self.assets.list_items(run_id)
        indexed_by_sha = {i["sha256"]: i for i in items
                          if i["current_state"] == "INDEXED" and i["sha256"]}
        if not indexed_by_sha:
            return
        for item in items:
            canon = indexed_by_sha.get(item["sha256"] or "")
            if canon is None or str(canon["id"]) == str(item["id"]):
                continue
            if item["current_state"] == "PENDING" \
                    and item["hash_status"] == "FULL_SHA256":
                self.assets.set_item_state(
                    str(item["id"]), "DUPLICATE",
                    reason="full SHA-256 matches indexed item in run "
                           "(post-pass canonicalisation)",
                    run_id=run_id,
                    duplicate_of_item_id=str(canon["id"]))
                if item["asset_id"]:
                    self._mirror_asset_state(
                        str(item["asset_id"]), "DUPLICATE", run_id,
                        counters=counters)
                counters["duplicates_repointed"] = \
                    counters.get("duplicates_repointed", 0) + 1
            elif item["current_state"] == "DUPLICATE" \
                    and str(item["duplicate_of_item_id"]) != str(canon["id"]):
                self.assets.set_item_state(
                    str(item["id"]), "DUPLICATE",
                    reason="canonical repointed to indexed item",
                    run_id=run_id,
                    duplicate_of_item_id=str(canon["id"]))
                counters["duplicates_repointed"] = \
                    counters.get("duplicates_repointed", 0) + 1

    def _mark_source_missing(self, run_id, root_path, seen_paths,
                             completed_dirs, counters) -> None:
        """Known assets under this root, not seen, parent dir COMPLETE."""
        with self.assets.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT a.id AS asset_id, l.relative_path
                   FROM assets a
                   JOIN asset_locations l
                     ON l.asset_id=a.id AND l.is_current
                   WHERE l.root_path=%s""", (root_path,))
            known = cur.fetchall()
        for row in known:
            rel = _norm_rel(row["relative_path"])
            if rel in seen_paths:
                continue
            parent = rel.rsplit("/", 1)[0] if "/" in rel else ""
            if parent not in completed_dirs:
                continue  # absence not proven for this scope
            if os.path.exists(os.path.join(root_path, rel)):
                continue
            asset_id = str(row["asset_id"])
            if self.assets.close_location(
                    asset_id, reason="not found in completed scan",
                    run_id=run_id):
                item_id, created = self.assets.register_item(
                    run_id, rel, Path(rel).name)
                counters["new_items"] += int(created)
                item = self.assets.get_item(item_id)
                if item["current_state"] == "DISCOVERED":
                    self.assets.set_item_state(
                        item_id, "SOURCE_MISSING",
                        reason="known asset absent in completed scan",
                        run_id=run_id, asset_id=asset_id)
                counters["source_missing_marked"] += 1
