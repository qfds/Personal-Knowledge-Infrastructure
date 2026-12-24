"""Knowledge asset management model access + reconciliation (stage 3 M3-3).

Spec: stage 3.1 spec v1.0 section 4 / 4.2, locked supplements A5/A6/B2.
Schema: backend/db/migrations/003_asset_management.sql.

Four identities stay separate (4.1): Asset / Asset Location /
Content Identity / Document Version. Equal content never merges business
identity: many Assets may share one Content Identity and keep their own
paths and (optionally) their own Document.

Reconciliation (4.2 + B2) is dual and independent:
  * File Accounting Completeness -- every discovered file has exactly one
    current state and a disposition; the identity equation holds:
        total = indexed + failed + skipped + duplicate + pending
                + source_missing
    (spec's five buckets, with SOURCE_MISSING explicit per 4.2 "deleted /
    inaccessible have independent states"; FAILED bucket includes
    INACCESSIBLE, PENDING bucket includes not-yet-classified DISCOVERED).
    File accounting is complete only when nothing is left DISCOVERED
    (unclassified) and the equation holds with no unknown states.
  * Scan Scope Completeness -- every planned directory was scanned
    (COMPLETE, or SKIPPED by an explicit rule); any FAILED / INACCESSIBLE
    / unfinished directory, or files changed during the scan (A5: a scan
    is not an atomic snapshot), blocks completeness.
  * is_complete requires BOTH. A balanced file ledger never proves the
    directory scope was fully scanned.

No silent failure: invalid states/transitions/duplicates raise; every
state change writes an asset_state_events ledger row.
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

STATES = (
    "DISCOVERED", "PENDING", "INDEXED", "FAILED", "SKIPPED",
    "DUPLICATE", "SOURCE_MISSING", "INACCESSIBLE",
)

# Mutually exclusive current states -> reconciliation buckets.
BUCKETS: dict[str, tuple[str, ...]] = {
    "indexed": ("INDEXED",),
    "failed": ("FAILED", "INACCESSIBLE"),
    "skipped": ("SKIPPED",),
    "duplicate": ("DUPLICATE",),
    "pending": ("DISCOVERED", "PENDING"),
    "source_missing": ("SOURCE_MISSING",),
}

DIRECTORY_STATES = (
    "PENDING", "SCANNING", "COMPLETE", "FAILED", "SKIPPED", "INACCESSIBLE",
)
ERROR_CATEGORIES = (
    "PERMISSION_DENIED", "VANISHED", "SYMLINK_LOOP", "SYMLINK_SKIPPED",
    "CHANGED_DURING_SCAN", "IO_ERROR", "UNSUPPORTED", "OTHER",
)
HASH_STATUSES = ("NOT_HASHED", "PRESCREEN_ONLY", "FULL_SHA256", "HASH_FAILED")

# Allowed current-state transitions. Same-state is an idempotent no-op
# (resume safety), handled by callers, not listed here.
TRANSITIONS: dict[str, frozenset[str]] = {
    "DISCOVERED": frozenset(
        {"PENDING", "INDEXED", "FAILED", "SKIPPED", "DUPLICATE",
         "SOURCE_MISSING", "INACCESSIBLE"}),
    "PENDING": frozenset(
        {"INDEXED", "FAILED", "SKIPPED", "DUPLICATE", "SOURCE_MISSING",
         "INACCESSIBLE"}),
    "FAILED": frozenset({"PENDING", "SKIPPED", "SOURCE_MISSING"}),
    "INACCESSIBLE": frozenset({"PENDING", "FAILED", "SOURCE_MISSING"}),
    "INDEXED": frozenset({"PENDING", "FAILED", "SOURCE_MISSING"}),
    "DUPLICATE": frozenset({"PENDING", "INDEXED", "SOURCE_MISSING"}),
    "SKIPPED": frozenset({"PENDING", "SOURCE_MISSING"}),
    "SOURCE_MISSING": frozenset({"DISCOVERED", "PENDING"}),
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class AssetError(RuntimeError):
    """Raised on any asset-model violation; never swallowed."""


def validate_sha256(value: str) -> str:
    v = (value or "").strip().lower()
    if not _SHA256_RE.match(v):
        raise AssetError(f"not a full SHA-256 hex digest: {value!r}")
    return v


def prescreen_key(file_size: Optional[int], mtime_iso: Optional[str]) -> str:
    """Size+mtime prefilter key. Prescreen only -- never identity."""
    return f"{file_size if file_size is not None else '?'}:{mtime_iso or '?'}"


def can_transition(from_state: str, to_state: str) -> bool:
    if from_state not in TRANSITIONS or to_state not in STATES:
        return False
    return to_state in TRANSITIONS[from_state]


def check_transition(from_state: str, to_state: str) -> None:
    if to_state not in STATES:
        raise AssetError(f"unknown state: {to_state!r}")
    if from_state not in TRANSITIONS:
        raise AssetError(f"unknown current state: {from_state!r}")
    if not can_transition(from_state, to_state):
        raise AssetError(f"illegal state transition {from_state} -> {to_state}")


def is_confirmed_duplicate(a: dict, b: dict) -> bool:
    """Duplicate confirmation requires FULL SHA-256 on both sides.

    Sampled hash / size+mtime prescreen matches are explicitly not enough.
    """
    return (
        a.get("hash_status") == "FULL_SHA256"
        and b.get("hash_status") == "FULL_SHA256"
        and bool(a.get("sha256"))
        and a.get("sha256") == b.get("sha256")
    )


def bucket_counts(state_counts: dict[str, int]) -> dict[str, int]:
    unknown = set(state_counts) - set(STATES)
    if unknown:
        raise AssetError(f"unknown states in counts: {sorted(unknown)}")
    return {
        bucket: sum(int(state_counts.get(s, 0)) for s in members)
        for bucket, members in BUCKETS.items()
    }


def reconcile_counts(state_counts: dict[str, int],
                     total: Optional[int] = None) -> dict[str, Any]:
    """File-accounting identity check over mutually exclusive states."""
    buckets = bucket_counts(state_counts)
    accounted = sum(buckets.values())
    discovered_total = accounted if total is None else int(total)
    identity_ok = accounted == discovered_total
    unclassified = int(state_counts.get("DISCOVERED", 0))
    return {
        "total": discovered_total,
        "state_counts": {s: int(state_counts.get(s, 0)) for s in STATES},
        "buckets": buckets,
        "accounted": accounted,
        "identity_ok": identity_ok,
        "unclassified_discovered": unclassified,
        # Every discovered file has a state AND a disposition.
        "file_accounting_complete": bool(identity_ok and unclassified == 0),
    }


def scan_scope_completeness(directory_counts: dict[str, int],
                            changed_during_scan_count: int = 0) -> dict[str, Any]:
    unknown = set(directory_counts) - set(DIRECTORY_STATES)
    if unknown:
        raise AssetError(f"unknown directory states: {sorted(unknown)}")
    total = sum(int(directory_counts.get(s, 0)) for s in DIRECTORY_STATES)
    complete = int(directory_counts.get("COMPLETE", 0))
    skipped = int(directory_counts.get("SKIPPED", 0))
    failed = int(directory_counts.get("FAILED", 0))
    inaccessible = int(directory_counts.get("INACCESSIBLE", 0))
    unfinished = (int(directory_counts.get("PENDING", 0))
                  + int(directory_counts.get("SCANNING", 0)))
    scope_ok = (
        total > 0 and failed == 0 and inaccessible == 0 and unfinished == 0
        and complete + skipped == total
        and int(changed_during_scan_count) == 0
    )
    return {
        "directory_total": total,
        "directory_complete": complete,
        "directory_skipped": skipped,
        "directory_failed": failed + inaccessible,
        "directory_unfinished": unfinished,
        "changed_during_scan_count": int(changed_during_scan_count),
        "scan_scope_complete": bool(scope_ok),
    }


def dual_completeness(state_counts: dict[str, int],
                      directory_counts: dict[str, int],
                      changed_during_scan_count: int = 0,
                      total: Optional[int] = None) -> dict[str, Any]:
    """B2: both completenesses independently; both required for COMPLETE."""
    files = reconcile_counts(state_counts, total=total)
    scope = scan_scope_completeness(directory_counts,
                                    changed_during_scan_count)
    is_complete = bool(files["file_accounting_complete"]
                       and scope["scan_scope_complete"])
    if is_complete:
        status = "COMPLETE"
    elif int(changed_during_scan_count) > 0:
        status = "REQUIRES_RESCAN"
    else:
        status = "INCOMPLETE"
    return {**files, **scope, "is_complete": is_complete,
            "completeness_status": status}


def _json(value: Any) -> str:
    return json.dumps(value if value is not None else {}, ensure_ascii=False)


class AssetStore:
    """DB access layer over the existing Store connection pool."""

    def __init__(self, store):
        self.store = store

    # -- inventory runs (A5 scan scope) --------------------------------
    def create_run(self, root_path: str, rules_version: str,
                   scanner_version: str, follow_symlinks: bool = False,
                   symlink_policy: str = "record_only",
                   file_type_filter: Optional[dict] = None,
                   exclude_rules: Optional[list] = None,
                   resumed_from_run_id: Optional[str] = None) -> str:
        if symlink_policy not in ("record_only", "skip", "follow"):
            raise AssetError(f"bad symlink_policy: {symlink_policy!r}")
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO inventory_runs
                   (root_path, rules_version, scanner_version,
                    follow_symlinks, symlink_policy, file_type_filter,
                    exclude_rules, resumed_from_run_id)
                   VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s)
                   RETURNING id""",
                (root_path, rules_version, scanner_version, follow_symlinks,
                 symlink_policy, _json(file_type_filter or {}),
                 _json(exclude_rules or []), resumed_from_run_id))
            return str(cur.fetchone()["id"])

    def get_run(self, run_id: str) -> dict:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT * FROM inventory_runs WHERE id=%s", (run_id,))
            row = cur.fetchone()
        if not row:
            raise AssetError(f"inventory run not found: {run_id}")
        return row

    def set_run_status(self, run_id: str, status: str,
                       finished: bool = False,
                       changed_during_scan_count: Optional[int] = None) -> None:
        if status not in ("RUNNING", "INTERRUPTED", "COMPLETED", "FAILED"):
            raise AssetError(f"bad run status: {status!r}")
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """UPDATE inventory_runs SET status=%s,
                     finished_at=CASE WHEN %s THEN now() ELSE finished_at END,
                     changed_during_scan_count=
                       COALESCE(%s, changed_during_scan_count)
                   WHERE id=%s""",
                (status, finished, changed_during_scan_count, run_id))
            if cur.rowcount != 1:
                raise AssetError(f"inventory run not found: {run_id}")

    # -- directories & errors -------------------------------------------
    def upsert_directory(self, run_id: str, relative_path: str, status: str,
                         file_count: int = 0, subdir_count: int = 0,
                         error_category: Optional[str] = None,
                         error_detail: Optional[str] = None) -> str:
        if status not in DIRECTORY_STATES:
            raise AssetError(f"bad directory status: {status!r}")
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO inventory_directory_status
                   (run_id, relative_path, status, file_count, subdir_count,
                    error_category, error_detail, started_at, finished_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,now(),
                     CASE WHEN %s IN ('COMPLETE','FAILED','SKIPPED',
                                       'INACCESSIBLE')
                          THEN now() ELSE NULL END)
                   ON CONFLICT (run_id, relative_path) DO UPDATE SET
                     status=EXCLUDED.status,
                     file_count=EXCLUDED.file_count,
                     subdir_count=EXCLUDED.subdir_count,
                     error_category=EXCLUDED.error_category,
                     error_detail=EXCLUDED.error_detail,
                     finished_at=EXCLUDED.finished_at
                   RETURNING id""",
                (run_id, relative_path, status, file_count, subdir_count,
                 error_category, error_detail, status))
            return str(cur.fetchone()["id"])

    def record_error(self, run_id: str, error_category: str,
                     relative_path: Optional[str] = None,
                     detail: Optional[str] = None,
                     directory_status_id: Optional[str] = None) -> str:
        if error_category not in ERROR_CATEGORIES:
            raise AssetError(f"bad error_category: {error_category!r}")
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO inventory_errors
                   (run_id, directory_status_id, relative_path,
                    error_category, detail)
                   VALUES (%s,%s,%s,%s,%s) RETURNING id""",
                (run_id, directory_status_id, relative_path,
                 error_category, detail))
            return str(cur.fetchone()["id"])

    # -- content identity / assets / locations ---------------------------
    def get_or_create_content_identity(self, sha256: str,
                                       file_size: Optional[int] = None) -> str:
        sha = validate_sha256(sha256)
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO content_identities (sha256, file_size)
                   VALUES (%s,%s)
                   ON CONFLICT (sha256) DO UPDATE
                     SET last_seen_at=now(),
                         file_size=COALESCE(content_identities.file_size,
                                            EXCLUDED.file_size)
                   RETURNING id""", (sha, file_size))
            return str(cur.fetchone()["id"])

    def create_asset(self, document_id: Optional[str] = None,
                     content_identity_id: Optional[str] = None,
                     state: str = "DISCOVERED",
                     run_id: Optional[str] = None,
                     metadata: Optional[dict] = None) -> str:
        if state not in STATES:
            raise AssetError(f"bad asset state: {state!r}")
        with self.store.transaction() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO assets (document_id, content_identity_id,
                     current_state, first_seen_run_id, last_seen_run_id,
                     metadata)
                   VALUES (%s,%s,%s,%s,%s,%s::jsonb) RETURNING id""",
                (document_id, content_identity_id, state, run_id, run_id,
                 _json(metadata)))
            asset_id = str(cur.fetchone()["id"])
            cur.execute(
                """INSERT INTO asset_state_events
                   (asset_id, run_id, from_state, to_state, reason)
                   VALUES (%s,%s,NULL,%s,'asset discovered')""",
                (asset_id, run_id, state))
            return asset_id

    def get_asset(self, asset_id: str) -> dict:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT * FROM assets WHERE id=%s", (asset_id,))
            row = cur.fetchone()
        if not row:
            raise AssetError(f"asset not found: {asset_id}")
        return row

    def find_asset_by_current_location(self, root_path: str,
                                       relative_path: str) -> Optional[dict]:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT a.*, l.id AS location_id FROM assets a
                   JOIN asset_locations l ON l.asset_id=a.id AND l.is_current
                   WHERE l.root_path=%s AND l.relative_path=%s""",
                (root_path, relative_path))
            return cur.fetchone()

    def find_assets_by_content_identity(
            self, content_identity_id: str) -> list[dict]:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT a.*, l.relative_path AS current_relative_path,
                          l.root_path AS current_root_path
                   FROM assets a
                   LEFT JOIN asset_locations l
                     ON l.asset_id=a.id AND l.is_current
                   WHERE a.content_identity_id=%s
                   ORDER BY a.created_at""", (content_identity_id,))
            return cur.fetchall()

    def upsert_location(self, asset_id: str, root_path: str,
                        relative_path: str, full_path: str) -> str:
        """Record where an asset is now; history rows are never deleted.

        A move/rename closes the previous current location
        (is_current=false, disappeared_at set) and opens a new one, so the
        full path history survives (A6).
        """
        with self.store.transaction() as c, c.cursor() as cur:
            cur.execute(
                """SELECT id, root_path, relative_path FROM asset_locations
                   WHERE asset_id=%s AND is_current FOR UPDATE""",
                (asset_id,))
            current = cur.fetchone()
            if current and current["root_path"] == root_path \
                    and current["relative_path"] == relative_path:
                cur.execute(
                    """UPDATE asset_locations SET last_seen_at=now(),
                         full_path=%s WHERE id=%s""",
                    (full_path, current["id"]))
                return str(current["id"])
            # Another asset currently occupying this path must be closed
            # explicitly by the caller first; fail loudly instead of
            # silently stealing the path.
            cur.execute(
                """SELECT asset_id FROM asset_locations
                   WHERE root_path=%s AND relative_path=%s AND is_current""",
                (root_path, relative_path))
            occupant = cur.fetchone()
            if occupant and str(occupant["asset_id"]) != str(asset_id):
                raise AssetError(
                    f"path {relative_path!r} currently occupied by asset "
                    f"{occupant['asset_id']}; close it before reassigning")
            if current:
                cur.execute(
                    """UPDATE asset_locations
                       SET is_current=FALSE, disappeared_at=now()
                       WHERE id=%s""", (current["id"],))
            cur.execute(
                """INSERT INTO asset_locations
                   (asset_id, root_path, relative_path, full_path)
                   VALUES (%s,%s,%s,%s) RETURNING id""",
                (asset_id, root_path, relative_path, full_path))
            return str(cur.fetchone()["id"])

    def close_location(self, asset_id: str, reason: str = "source missing",
                       run_id: Optional[str] = None) -> bool:
        with self.store.transaction() as c, c.cursor() as cur:
            cur.execute(
                """UPDATE asset_locations
                   SET is_current=FALSE, disappeared_at=now()
                   WHERE asset_id=%s AND is_current RETURNING id""",
                (asset_id,))
            closed = cur.fetchone() is not None
            if closed:
                cur.execute(
                    "SELECT current_state FROM assets WHERE id=%s",
                    (asset_id,))
                from_state = cur.fetchone()["current_state"]
                if from_state != "SOURCE_MISSING":
                    check_transition(from_state, "SOURCE_MISSING")
                    cur.execute(
                        """UPDATE assets SET current_state='SOURCE_MISSING',
                             updated_at=now() WHERE id=%s""", (asset_id,))
                    cur.execute(
                        """INSERT INTO asset_state_events
                           (asset_id, run_id, from_state, to_state, reason)
                           VALUES (%s,%s,%s,'SOURCE_MISSING',%s)""",
                        (asset_id, run_id, from_state, reason))
            return closed

    def set_asset_state(self, asset_id: str, to_state: str,
                        reason: Optional[str] = None,
                        run_id: Optional[str] = None,
                        document_id: Optional[str] = None,
                        content_identity_id: Optional[str] = None) -> bool:
        """Transition an asset, writing the ledger. Same-state = no-op."""
        with self.store.transaction() as c, c.cursor() as cur:
            cur.execute(
                "SELECT current_state FROM assets WHERE id=%s FOR UPDATE",
                (asset_id,))
            row = cur.fetchone()
            if not row:
                raise AssetError(f"asset not found: {asset_id}")
            from_state = row["current_state"]
            if from_state == to_state and document_id is None \
                    and content_identity_id is None:
                return False
            if from_state != to_state:
                check_transition(from_state, to_state)
            cur.execute(
                """UPDATE assets SET current_state=%s, last_seen_at=now(),
                     last_seen_run_id=COALESCE(%s, last_seen_run_id),
                     document_id=COALESCE(%s, document_id),
                     content_identity_id=COALESCE(%s, content_identity_id),
                     updated_at=now()
                   WHERE id=%s""",
                (to_state, run_id, document_id, content_identity_id,
                 asset_id))
            if from_state != to_state:
                cur.execute(
                    """INSERT INTO asset_state_events
                       (asset_id, run_id, from_state, to_state, reason)
                       VALUES (%s,%s,%s,%s,%s)""",
                    (asset_id, run_id, from_state, to_state, reason))
            return True

    # -- manifest items ---------------------------------------------------
    def register_item(self, run_id: str, relative_path: str, file_name: str,
                      extension: Optional[str] = None,
                      file_size: Optional[int] = None,
                      mtime=None, prescreen: Optional[str] = None
                      ) -> tuple[str, bool]:
        """Idempotent registration: (item_id, created).

        Re-registering the same path in the same run (resume) returns the
        existing row with created=False -- never a duplicate row.
        """
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """INSERT INTO manifest_items
                   (run_id, relative_path, file_name, extension, file_size,
                    mtime, prescreen_key)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT (run_id, relative_path) DO NOTHING
                   RETURNING id""",
                (run_id, relative_path, file_name, extension, file_size,
                 mtime, prescreen))
            row = cur.fetchone()
            if row:
                return str(row["id"]), True
            cur.execute(
                """SELECT id FROM manifest_items
                   WHERE run_id=%s AND relative_path=%s""",
                (run_id, relative_path))
            existing = cur.fetchone()
            if not existing:
                raise AssetError(
                    f"register_item conflict but row missing: {relative_path}")
            return str(existing["id"]), False

    def get_item(self, item_id: str) -> dict:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute("SELECT * FROM manifest_items WHERE id=%s",
                        (item_id,))
            row = cur.fetchone()
        if not row:
            raise AssetError(f"manifest item not found: {item_id}")
        return row

    def list_items(self, run_id: str) -> list[dict]:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT * FROM manifest_items WHERE run_id=%s
                   ORDER BY relative_path""", (run_id,))
            return cur.fetchall()

    def set_item_state(self, item_id: str, to_state: str,
                       reason: Optional[str] = None,
                       run_id: Optional[str] = None,
                       asset_id: Optional[str] = None,
                       location_id: Optional[str] = None,
                       document_id: Optional[str] = None,
                       duplicate_of_item_id: Optional[str] = None,
                       sha256: Optional[str] = None,
                       hash_status: Optional[str] = None,
                       detail: Optional[dict] = None) -> bool:
        """Transition a manifest item, writing the ledger.

        DUPLICATE requires a full SHA-256 equal to the canonical item's;
        prescreen-only matches are rejected here and by DB CHECK.
        """
        if hash_status is not None and hash_status not in HASH_STATUSES:
            raise AssetError(f"bad hash_status: {hash_status!r}")
        if sha256 is not None:
            sha256 = validate_sha256(sha256)
        with self.store.transaction() as c, c.cursor() as cur:
            cur.execute(
                "SELECT * FROM manifest_items WHERE id=%s FOR UPDATE",
                (item_id,))
            item = cur.fetchone()
            if not item:
                raise AssetError(f"manifest item not found: {item_id}")
            from_state = item["current_state"]
            eff_sha = sha256 or item["sha256"]
            eff_hash = hash_status or item["hash_status"]
            eff_dup = duplicate_of_item_id or (
                str(item["duplicate_of_item_id"])
                if item["duplicate_of_item_id"] else None)
            if to_state == "DUPLICATE":
                if eff_hash != "FULL_SHA256" or not eff_sha or not eff_dup:
                    raise AssetError(
                        "DUPLICATE requires full SHA-256 and a canonical "
                        "item; prescreen match is not confirmation")
                cur.execute(
                    "SELECT sha256, hash_status FROM manifest_items "
                    "WHERE id=%s", (eff_dup,))
                canon = cur.fetchone()
                if not canon or not is_confirmed_duplicate(
                        {"sha256": eff_sha, "hash_status": eff_hash},
                        {"sha256": canon["sha256"],
                         "hash_status": canon["hash_status"]}):
                    raise AssetError(
                        "DUPLICATE canonical item does not share the full "
                        "SHA-256")
            if to_state == "INDEXED" and not (document_id
                                              or item["document_id"]):
                raise AssetError("INDEXED requires a document_id")
            if from_state == to_state and sha256 is None \
                    and document_id is None and asset_id is None \
                    and duplicate_of_item_id is None:
                return False
            if from_state != to_state:
                check_transition(from_state, to_state)
            merged_detail = dict(item["detail"] or {})
            if detail:
                merged_detail.update(detail)
            cur.execute(
                """UPDATE manifest_items SET current_state=%s,
                     asset_id=COALESCE(%s, asset_id),
                     location_id=COALESCE(%s, location_id),
                     document_id=COALESCE(%s, document_id),
                     duplicate_of_item_id=COALESCE(%s, duplicate_of_item_id),
                     sha256=COALESCE(%s, sha256),
                     hash_status=%s, detail=%s::jsonb, updated_at=now()
                   WHERE id=%s""",
                (to_state, asset_id, location_id, document_id,
                 duplicate_of_item_id, sha256, eff_hash,
                 _json(merged_detail), item_id))
            if from_state != to_state or duplicate_of_item_id is not None:
                cur.execute(
                    """INSERT INTO asset_state_events
                       (asset_id, manifest_item_id, run_id, from_state,
                        to_state, reason, detail)
                       VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb)""",
                    (asset_id or (str(item["asset_id"])
                                  if item["asset_id"] else None),
                     item_id, run_id or str(item["run_id"]), from_state,
                     to_state, reason, _json(detail)))
            return True

    # -- reconciliation ---------------------------------------------------
    def reconcile_run(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT current_state, count(*) AS n FROM manifest_items
                   WHERE run_id=%s GROUP BY current_state""", (run_id,))
            state_counts = {r["current_state"]: int(r["n"])
                            for r in cur.fetchall()}
            cur.execute(
                """SELECT status, count(*) AS n
                   FROM inventory_directory_status
                   WHERE run_id=%s GROUP BY status""", (run_id,))
            dir_counts = {r["status"]: int(r["n"]) for r in cur.fetchall()}
            cur.execute(
                """SELECT error_category, count(*) AS n
                   FROM inventory_errors WHERE run_id=%s
                   GROUP BY error_category""", (run_id,))
            error_counts = {r["error_category"]: int(r["n"])
                            for r in cur.fetchall()}
        report = dual_completeness(
            state_counts, dir_counts,
            changed_during_scan_count=int(run["changed_during_scan_count"]))
        report.update({
            "run_id": str(run_id),
            "root_path": run["root_path"],
            "run_status": run["status"],
            "error_counts": error_counts,
            "error_total": sum(error_counts.values()),
        })
        return report

    def finalize_run(self, run_id: str, status: str = "COMPLETED",
                     changed_during_scan_count: Optional[int] = None
                     ) -> dict[str, Any]:
        """Compute dual completeness and persist the auditable snapshot."""
        if changed_during_scan_count is not None:
            with self.store.connect() as c, c.cursor() as cur:
                cur.execute(
                    """UPDATE inventory_runs
                       SET changed_during_scan_count=%s WHERE id=%s""",
                    (changed_during_scan_count, run_id))
        report = self.reconcile_run(run_id)
        b = report["buckets"]
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """UPDATE inventory_runs SET status=%s, finished_at=now(),
                     file_accounting_complete=%s, scan_scope_complete=%s,
                     is_complete=%s, completeness_status=%s,
                     discovered_count=%s, indexed_count=%s, failed_count=%s,
                     skipped_count=%s, duplicate_count=%s, pending_count=%s,
                     source_missing_count=%s, directory_total=%s,
                     directory_complete=%s, directory_failed=%s,
                     error_count=%s
                   WHERE id=%s""",
                (status, report["file_accounting_complete"],
                 report["scan_scope_complete"], report["is_complete"],
                 report["completeness_status"], report["total"],
                 b["indexed"], b["failed"], b["skipped"], b["duplicate"],
                 b["pending"], b["source_missing"],
                 report["directory_total"], report["directory_complete"],
                 report["directory_failed"], report["error_total"],
                 run_id))
            if cur.rowcount != 1:
                raise AssetError(f"inventory run not found: {run_id}")
        report["run_status"] = status
        return report

    # -- documents linkage (report only; never ingests) -------------------
    def documents_snapshot(self) -> list[dict]:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """SELECT id, relative_path, file_name, sha256, status,
                          current_version_id
                   FROM documents ORDER BY relative_path""")
            return cur.fetchall()

    def link_document_version_content_identity(
            self, document_version_id: str, content_identity_id: str) -> None:
        with self.store.connect() as c, c.cursor() as cur:
            cur.execute(
                """UPDATE document_versions SET content_identity_id=%s
                   WHERE id=%s""",
                (content_identity_id, document_version_id))
            if cur.rowcount != 1:
                raise AssetError(
                    f"document version not found: {document_version_id}")

    def reconcile_with_documents(self, run_id: str) -> dict[str, Any]:
        """Classify a run against the documents table. Report only.

        Categories: already_ingested (item INDEXED), not_ingested (item
        present on disk, no INDEXED link), source_missing_documents
        (document whose relative_path was not discovered in this run),
        path_content_mismatch (same path, different full SHA-256).
        Path comparison normalises separators; content comparison uses
        full SHA-256 only.
        """
        def norm(p: str) -> str:
            return (p or "").replace("\\", "/").strip("/")

        items = self.list_items(run_id)
        docs = self.documents_snapshot()
        item_by_path = {norm(i["relative_path"]): i for i in items}
        doc_by_path = {norm(d["relative_path"]): d for d in docs}
        already, not_ingested, mismatch = [], [], []
        for i in items:
            entry = {"relative_path": i["relative_path"],
                     "state": i["current_state"]}
            if i["current_state"] == "INDEXED":
                already.append(entry)
            else:
                not_ingested.append(entry)
            doc = doc_by_path.get(norm(i["relative_path"]))
            if doc and i["sha256"] and doc["sha256"] \
                    and i["sha256"] != doc["sha256"]:
                mismatch.append({
                    "relative_path": i["relative_path"],
                    "item_sha256": i["sha256"],
                    "document_sha256": doc["sha256"],
                    "document_status": doc["status"]})
        source_missing = [
            {"relative_path": d["relative_path"], "status": d["status"],
             "document_id": str(d["id"])}
            for d in docs if norm(d["relative_path"]) not in item_by_path]
        return {
            "run_id": str(run_id),
            "documents_total": len(docs),
            "manifest_total": len(items),
            "already_ingested_count": len(already),
            "not_ingested_count": len(not_ingested),
            "source_missing_count": len(source_missing),
            "path_content_mismatch_count": len(mismatch),
            "already_ingested": already,
            "not_ingested": not_ingested,
            "source_missing_documents": source_missing,
            "path_content_mismatch": mismatch,
        }


def iter_state_events(store, asset_id: Optional[str] = None,
                      manifest_item_id: Optional[str] = None) -> list[dict]:
    if not asset_id and not manifest_item_id:
        raise AssetError("asset_id or manifest_item_id required")
    with store.connect() as c, c.cursor() as cur:
        cur.execute(
            """SELECT * FROM asset_state_events
               WHERE (%s::uuid IS NULL OR asset_id=%s::uuid)
                 AND (%s::uuid IS NULL OR manifest_item_id=%s::uuid)
               ORDER BY created_at, id""",
            (asset_id, asset_id, manifest_item_id, manifest_item_id))
        return cur.fetchall()
