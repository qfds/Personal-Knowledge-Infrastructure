"""System backup and factory reset (2026-12-24, owner request).

Two INDEPENDENT operations, separate buttons, neither depends on the other:
- run_backup(): pg_dump + Qdrant snapshots + config copies into a fresh
  timestamped folder under the backup root, sha256 manifest, verified.
  Deletes nothing, ever.
- run_reset(): wipe ALL database data (PostgreSQL every public table,
  every pki_* Qdrant collection, parsed cache, recipe library files) and
  restore factory state, including model config (providers keep their
  names/base_urls/models, api_keys cleared, params back to defaults).
  Requires the exact typed confirmation. Does NOT auto-backup: backup is
  the separate green button, by owner decision.

Source archive files on the source disk are never touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path

from .config import CONFIG_PATH, KNOWBASE_DIR, PROJECT_CONFIG_PATH, get_source_roots

RESET_CONFIRM_TEXT = "确认系统重置"
BACKUP_ROOT = Path(os.getenv("KNOWBASE_BACKUP_DIR", str(Path.home() / "KnowBaseBackups")))
QDRANT_URL = os.getenv("KNOWBASE_QDRANT", "http://127.0.0.1:6333")
COLLECTION_PREFIX = "pki_chunks_bge_m3_"
_PG_BIN_CANDIDATES = (
    r"C:\Program Files\PostgreSQL\bin",
    r"C:\Program Files\PostgreSQL\bin",
)

# One admin operation at a time; a second click gets an explicit busy error.
_admin_lock = threading.Lock()


class AdminBusy(RuntimeError):
    pass


class AdminError(RuntimeError):
    pass


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _pg_bin() -> Path:
    env = os.getenv("KNOWBASE_PG_BIN")
    for cand in ([env] if env else []) + list(_PG_BIN_CANDIDATES):
        if cand and (Path(cand) / "pg_dump.exe").exists():
            return Path(cand)
    raise AdminError("找不到 pg_dump.exe，备份中止（未删除任何数据）")


def _dsn_parts(dsn: str) -> dict:
    u = urllib.parse.urlparse(dsn)
    return {
        "host": u.hostname or "127.0.0.1",
        "port": str(u.port or 5432),
        "user": urllib.parse.unquote(u.username or "knowbase"),
        "password": urllib.parse.unquote(u.password or ""),
        "db": (u.path or "/knowbase").lstrip("/") or "knowbase",
    }


def _qdrant_collections(client) -> list[str]:
    return sorted(c.name for c in client.get_collections().collections
                  if c.name.startswith(COLLECTION_PREFIX))


def validate_backup_root(raw) -> Path:
    """Owner-chosen backup folder: must be an absolute Windows path
    (drive or UNC), never inside the program directory itself."""
    s = str(raw or "").strip().strip('"').strip()
    if not s:
        return BACKUP_ROOT
    p = Path(s)
    if not p.is_absolute():
        raise AdminError(f"备份位置必须是绝对路径（如 D:\\KnowBaseBackups）：{s}")
    p = p.resolve()
    try:
        p.relative_to(KNOWBASE_DIR.resolve())
        raise AdminError("备份位置不能在程序目录内，请换一个目录")
    except ValueError:
        pass
    return p


def _registry_path() -> Path:
    return BACKUP_ROOT / ".backup-roots.json"


def _registered_roots() -> list[Path]:
    try:
        data = json.loads(_registry_path().read_text(encoding="utf-8"))
        return [Path(x) for x in data if isinstance(x, str) and x.strip()]
    except Exception:  # noqa: BLE001 - missing/corrupt registry: default only
        return []


def _register_root(root: Path) -> None:
    """Remember a custom backup root so restore/delete lists find it."""
    try:
        BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
        roots = [str(r) for r in _registered_roots()]
        if str(root) not in roots and root != BACKUP_ROOT:
            roots.append(str(root))
            _registry_path().write_text(
                json.dumps(roots, ensure_ascii=False, indent=2),
                encoding="utf-8")
    except OSError:
        pass  # backup itself succeeded; listing falls back to default root


def _allowed_roots() -> list[Path]:
    seen, out = set(), []
    for r in [BACKUP_ROOT, *_registered_roots()]:
        key = str(r).lower()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def run_backup(store, qdrant_client, *, backup_root=None,
               pg_bin: Path | None = None, qdrant_url: str | None = None,
               config_files: list[Path] | None = None,
               register_root: bool = False) -> dict:
    """Independent manual backup. Verified; deletes nothing.

    backup_root: owner-chosen folder (absolute path); a timestamped
    manual-* subfolder is created inside it. Default D:\\KnowBaseBackups.
    """
    root = validate_backup_root(backup_root) if backup_root else BACKUP_ROOT
    if not _admin_lock.acquire(blocking=False):
        raise AdminBusy("已有备份/重置正在执行，请等待完成")
    try:
        result = _run_backup(store, qdrant_client, root,
                             pg_bin, qdrant_url or QDRANT_URL, config_files)
        if register_root:
            _register_root(root)
        return result
    finally:
        _admin_lock.release()


def _run_backup(store, client, root: Path, pg_bin, qdrant_url, config_files) -> dict:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    final_dest = root / f"manual-{stamp}"
    # Build in a hidden in-progress folder and publish by rename only
    # after the manifest is written, so the restore list never sees a
    # half-written backup (no manifest yet) as a failed entry.
    dest = root / f".manual-{stamp}.inprogress"
    if final_dest.exists() or dest.exists():
        raise AdminError(f"备份目录已存在：{final_dest}")
    dest.mkdir(parents=True)
    files: list[dict] = []
    try:
        # 1) PostgreSQL dump + TOC verify
        bin_dir = pg_bin or _pg_bin()
        parts = _dsn_parts(store.dsn)
        env = dict(os.environ, PGPASSWORD=parts["password"])
        dump = dest / "pg.dump"
        r = subprocess.run(
            [str(bin_dir / "pg_dump.exe"), "-h", parts["host"], "-p", parts["port"],
             "-U", parts["user"], "-d", parts["db"], "-F", "c", "-f", str(dump)],
            capture_output=True, env=env, timeout=1800)
        if r.returncode != 0 or not dump.exists() or dump.stat().st_size == 0:
            raise AdminError(f"pg_dump 失败（exit={r.returncode}），备份中止")
        r = subprocess.run([str(bin_dir / "pg_restore.exe"), "-l", str(dump)],
                           capture_output=True, env=env, timeout=300)
        if r.returncode != 0:
            raise AdminError("pg_dump 校验失败（pg_restore -l），备份中止")
        files.append({"file": dump.name, "bytes": dump.stat().st_size,
                      "sha256": _sha256_file(dump)})

        # 2) Qdrant snapshot per pki collection, size+sha verified
        for coll in _qdrant_collections(client):
            created = client.create_snapshot(collection_name=coll)
            snap_name = created.name
            listed = {s.name: s for s in client.list_snapshots(collection_name=coll)}
            entry = listed.get(snap_name)
            if entry is None or not entry.size or not entry.checksum:
                raise AdminError(f"Qdrant 快照 {coll}/{snap_name} 无大小/校验和，备份中止")
            snap_file = dest / f"qdrant-{coll}.snapshot"
            url = f"{qdrant_url}/collections/{coll}/snapshots/{snap_name}"
            with urllib.request.urlopen(url, timeout=1800) as resp, \
                    open(snap_file, "wb") as out:
                shutil.copyfileobj(resp, out, 1024 * 1024)
            if snap_file.stat().st_size != int(entry.size):
                raise AdminError(f"Qdrant 快照 {coll} 大小不一致，备份中止")
            sha = _sha256_file(snap_file)
            if sha != str(entry.checksum).lower():
                raise AdminError(f"Qdrant 快照 {coll} SHA256 不一致，备份中止")
            files.append({"file": snap_file.name, "bytes": snap_file.stat().st_size,
                          "sha256": sha})

        # 3) Config copies (models.yaml carries api_keys: this folder is a
        #    full backup by design; manifest says so plainly).
        for src in (config_files if config_files is not None
                    else [CONFIG_PATH, PROJECT_CONFIG_PATH]):
            src = Path(src)
            if src.exists():
                dst = dest / src.name
                shutil.copyfile(src, dst)
                files.append({"file": dst.name, "bytes": dst.stat().st_size,
                              "sha256": _sha256_file(dst)})

        # 4) Whole program code (config/DB/vectors above). Excludes data,
        #    logs, reports, recipe library, caches and deploy/.env
        #    (API token stays out; models.yaml is copied separately above).
        code_zip = dest / "code.zip"
        skip_dirs = {".git", "data", "logs", "reports", "recipe_library",
                     "__pycache__", "node_modules"}
        skip_files = {".env"}
        with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for path in sorted(KNOWBASE_DIR.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(KNOWBASE_DIR)
                if any(part in skip_dirs for part in rel.parts):
                    continue
                if path.name in skip_files or path.suffix in (".pyc", ".log"):
                    continue
                if rel.as_posix() == "backend/config/models.yaml":
                    continue
                z.write(path, rel.as_posix())
        files.append({"file": code_zip.name, "bytes": code_zip.stat().st_size,
                      "sha256": _sha256_file(code_zip)})

        manifest = {
            "kind": "manual-backup",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "note": "含 models.yaml（带模型 api_key），请按敏感备份保管",
            "files": files,
        }
        (dest / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if final_dest.exists():
            raise AdminError(f"备份目录已存在：{final_dest}")
        dest.rename(final_dest)
        return {"ok": True, "backup_dir": str(final_dest), "files": files,
                "total_bytes": sum(f["bytes"] for f in files)}
    except Exception:
        # Keep the partial folder for diagnosis, clearly marked; never
        # present it as a good backup.
        try:
            (dest / "FAILED.txt").write_text(
                "backup failed; this folder is NOT a valid backup\n",
                encoding="utf-8")
            # Hide the failed residue from the restore list (dot-prefixed
            # name never matches the backup pattern); kept for diagnosis.
            failed_dest = root / f".manual-{stamp}.failed"
            if dest.exists() and not failed_dest.exists():
                dest.rename(failed_dest)
        except OSError:
            pass
        raise


DEFAULT_MODELS_YAML = """# KnowBase 模型配置 —— 系统重置后恢复的原始状态（api_key 已清空）
llm:
  active: mock
  timeout_seconds: 180
  temperature: 0.2
  max_tokens: 2048
  providers:
    custom:
      name: Custom OpenAI-compatible endpoint
      base_url: ''
      api_key: ''
      model: ''
    mock:
      name: Mock（离线联调）
      base_url: ''
      api_key: ''
      model: mock
embedding:
  model_name: BAAI/bge-m3
  device: cpu
  dimension: 1024
  query_instruction: ''
  batch_size: 8
reranker:
  model_name: BAAI/bge-reranker-v2-m3
  device: cpu
  enabled: true
retrieval:
  dense_top_k: 50
  bm25_top_k: 100
  rerank_top_n: 60
  final_context: 10
  rrf_k: 60
  max_per_doc_final: 4
  pool_per_doc: 20
security:
  cloud_allowed_levels:
  - L1
  - L2
  redact_pii: true
"""


def run_reset(store, qdrant_client, confirm_text: str, *,
              worker=None, query_active_fn=None, ensure_evolution_fn=None,
              config_path: Path | None = None,
              parsed_dir: Path | None = None,
              recipe_library: Path | None = None,
              source_roots: list[dict] | None = None) -> dict:
    """Independent factory reset. Exact typed confirmation required.

    Does not back up first (backup is the separate green button).
    Source archive files are never touched.
    """
    if (confirm_text or "").strip() != RESET_CONFIRM_TEXT:
        raise AdminError(f"确认文字不正确，必须完整输入「{RESET_CONFIRM_TEXT}」")
    if query_active_fn is not None and query_active_fn():
        raise AdminBusy("有问答正在进行，重置已拒绝，请等回答完成")
    if not _admin_lock.acquire(blocking=False):
        raise AdminBusy("已有备份/重置正在执行，请等待完成")
    try:
        return _run_reset(store, qdrant_client, worker, ensure_evolution_fn,
                          config_path or CONFIG_PATH,
                          parsed_dir or (KNOWBASE_DIR / "data" / "parsed"),
                          recipe_library or (KNOWBASE_DIR / "recipe_library"),
                          source_roots)
    finally:
        _admin_lock.release()


def _recreate_v1_index():
    from .retrieval.qdrant import VectorIndex
    VectorIndex("v1", url=os.getenv("KNOWBASE_QDRANT", QDRANT_URL))


def _run_reset(store, client, worker, ensure_evolution_fn, config_path,
               parsed_dir, recipe_library, source_roots) -> dict:
    # Refuse while ingestion is actually running (queued jobs are wiped
    # with everything else; running ones could write mid-reset).
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM ingestion_jobs WHERE status='running'")
        running = int(cur.fetchone()["n"])
    if running:
        raise AdminBusy(f"有 {running} 个入库任务正在运行，重置已拒绝，请等其完成")

    if worker is not None:
        worker.stop(timeout=10.0)
    try:
        # 1) PostgreSQL: truncate every public table, then factory seed.
        with store.transaction() as c, c.cursor() as cur:
            cur.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'")
            tables = [r["tablename"] for r in cur.fetchall()]
            if tables:
                quoted = ", ".join('"' + t.replace('"', '""') + '"' for t in tables)
                cur.execute(f"TRUNCATE TABLE {quoted} RESTART IDENTITY CASCADE")
            cur.execute(
                "INSERT INTO index_state (id, active_index_version, previous_index_version)"
                " VALUES (1, 'v1', NULL)")
            cfg_hash = hashlib.sha256(json.dumps(
                {"dense_top_k": 50, "bm25_top_k": 100, "rerank_top_n": 60,
                 "final_context": 10, "rrf_k": 60, "max_per_doc_final": 4,
                 "pool_per_doc": 20}, sort_keys=True).encode()).hexdigest()
            cur.execute(
                """INSERT INTO index_generations
                   (version, parser_name, parser_version, normalizer_name,
                    normalizer_version, chunker_name, chunker_version,
                    chunk_size, overlap, parent_rule, embedding_model,
                    embedding_model_version, embedding_dim, config_hash, status)
                   VALUES ('v1','mixed','1.0','jieba+cjk-bigram','1.0',
                           'sliding-window','1',800,100,'parser-natural-unit',
                           'BAAI/bge-m3','factory-reset',1024,%s,'ready')""",
                (cfg_hash,))
            for root in (source_roots if source_roots is not None
                         else get_source_roots()):
                cur.execute(
                    "INSERT INTO source_roots (name, root_path, volume_serial, source_type)"
                    " VALUES (%s,%s,%s,%s) ON CONFLICT (name) DO NOTHING",
                    (root.get("name", "LOCAL_D"), root.get("path", ""),
                     root.get("volume_serial"), root.get("type", "local_ssd")))
        truncated = tables

        # 2) Evolution factory seed: baseline recipe + knowledge entries.
        if ensure_evolution_fn is not None:
            ensure_evolution_fn(store, force=True)

        # 3) Qdrant: delete every pki collection, recreate empty v1.
        deleted = []
        for coll in _qdrant_collections(client):
            client.delete_collection(coll)
            deleted.append(coll)
        _recreate_v1_index()

        # 4) Parsed cache + recipe library files (DB rows already gone).
        cleared = []
        for base in (parsed_dir, recipe_library):
            base = Path(base)
            if base.exists():
                for child in list(base.iterdir()):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                cleared.append(str(base))

        # 5) Model config last: factory defaults, api_keys cleared.
        Path(config_path).write_text(DEFAULT_MODELS_YAML, encoding="utf-8")

        return {"ok": True, "truncated_tables": len(truncated),
                "deleted_collections": deleted, "active_index_version": "v1",
                "cleared_dirs": cleared, "model_config_reset": True}
    finally:
        if worker is not None:
            worker.start()


# ---------------------------------------------------------------------------
# Restore from a manual backup (user interface: list + select + typed confirm)
# Restores database + vectors + config. Code (code.zip) is NOT auto-applied:
# replacing running code under itself is unsafe; it stays for manual use.
# ---------------------------------------------------------------------------
RESTORE_CONFIRM_TEXT = "确认恢复系统"
_BACKUP_NAME_RE = __import__("re").compile(r"^manual-\d{8}-\d{6}$")


def list_backups(backup_root: Path | None = None) -> list[dict]:
    """Only complete, restorable backups are listed.

    In-progress folders (manifest not written yet), failed residue and
    corrupt/incomplete entries are hidden instead of shown as raw errors.
    Empty stale manual folders are cleaned up (rmdir only, never files).
    """
    if backup_root is not None:
        return _list_backups_in(Path(backup_root))
    out, seen = [], set()
    for root in _allowed_roots():
        for item in _list_backups_in(root):
            if item["path"].lower() not in seen:
                seen.add(item["path"].lower())
                out.append(item)
    out.sort(key=lambda b: (b.get("created_at") or "", b["name"]),
             reverse=True)
    return out


def _list_backups_in(root: Path) -> list[dict]:
    out = []
    if not root.exists():
        return out
    now = time.time()
    for d in sorted(root.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        # Clean empty stale leftovers (e.g. an interrupted mkdir); a
        # non-empty folder is never deleted here.
        try:
            if not any(d.iterdir()) and now - d.stat().st_mtime > 300:
                d.rmdir()
                continue
        except OSError:
            pass
        if not _BACKUP_NAME_RE.match(d.name):
            continue
        if (d / "FAILED.txt").exists():
            continue
        manifest_p = d / "manifest.json"
        if not manifest_p.is_file():
            continue  # still being written, or incomplete: hide
        try:
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            files = manifest.get("files", [])
            if not files or any(not (d / f["file"]).exists() for f in files):
                continue
        except Exception:  # noqa: BLE001 - corrupt entry: hide, don't leak paths
            continue
        out.append({
            "name": d.name, "path": str(d), "valid": True,
            "created_at": manifest.get("created_at"),
            "files": [f["file"] for f in files],
            "total_bytes": sum(int(f.get("bytes", 0)) for f in files),
        })
    return out


def _validate_backup_folder(dest: Path) -> dict:
    """Validate one backup folder wherever it lives (registered or not).

    The manifest must be a manual-backup manifest, every listed file must
    be a plain file inside this folder (no path traversal), and size +
    SHA256 must match before anything is restored. A renamed/copied
    backup folder is fine: identity comes from the manifest, not the
    folder name or the registry.
    """
    dest = Path(dest).resolve()
    if not dest.is_dir():
        raise AdminError(f"备份包不存在或不是文件夹：{dest}")
    if (dest / "FAILED.txt").exists():
        raise AdminError("该备份是失败残留，不可恢复")
    manifest_p = dest / "manifest.json"
    if not manifest_p.is_file():
        raise AdminError("该文件夹没有 manifest.json，不是完整的 KnowBase 备份包")
    try:
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise AdminError(f"manifest.json 无法解析，恢复中止：{exc}") from exc
    if manifest.get("kind") != "manual-backup":
        raise AdminError("manifest.json 不是 KnowBase 手动备份清单，恢复中止")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise AdminError("备份清单为空，恢复中止（未改动现数据）")
    seen: set[str] = set()
    total = 0
    for entry in files:
        if not isinstance(entry, dict):
            raise AdminError("备份清单格式不正确，恢复中止（未改动现数据）")
        name = str(entry.get("file") or "")
        # Plain basename only: a crafted manifest must not point restore
        # at files outside the backup folder.
        if not name or Path(name).name != name or name in (".", ".."):
            raise AdminError(f"备份清单含非法文件名：{name}，恢复中止")
        if name in seen:
            raise AdminError(f"备份清单文件重复：{name}，恢复中止")
        seen.add(name)
        p = dest / name
        if not p.is_file():
            raise AdminError(f"备份文件缺失：{name}，恢复中止（未改动现数据）")
        expected_bytes = entry.get("bytes")
        if isinstance(expected_bytes, int) and p.stat().st_size != expected_bytes:
            raise AdminError(f"备份文件大小不一致：{name}，恢复中止（未改动现数据）")
        sha = str(entry.get("sha256") or "").lower()
        if len(sha) != 64 or _sha256_file(p) != sha:
            raise AdminError(f"备份文件校验失败：{name}，恢复中止（未改动现数据）")
        total += p.stat().st_size
    if "pg.dump" not in seen:
        raise AdminError("备份包缺少 pg.dump，恢复中止（未改动现数据）")
    for name in seen:
        if name.startswith("qdrant-") and name.endswith(".snapshot"):
            coll = name[len("qdrant-"):-len(".snapshot")]
            if not coll.startswith(COLLECTION_PREFIX) or \
                    not all(ch.isalnum() or ch in "_-" for ch in coll):
                raise AdminError(f"备份包含非法向量集合名：{coll}，恢复中止")
    return {
        "name": dest.name, "path": str(dest), "valid": True,
        "created_at": manifest.get("created_at"),
        "files": sorted(seen), "total_bytes": total,
    }


def inspect_backup_path(raw) -> dict:
    """Validate a manually specified backup package path.

    Accepts the backup folder itself (any name, registered or not), or a
    parent folder containing exactly one backup folder. Read-only: this
    never registers, moves or deletes anything.
    """
    s = str(raw or "").strip().strip('"').strip()
    if not s:
        raise AdminError("请填写备份包路径")
    p = Path(s)
    if not p.is_absolute():
        raise AdminError(f"备份包路径必须是绝对路径（如 D:\\Backups\\manual-YYYYMMDD-HHMMSS）：{s}")
    p = p.resolve()
    if not p.is_dir():
        raise AdminError(f"备份包不存在或不是文件夹：{p}")
    if (p / "manifest.json").is_file():
        return _validate_backup_folder(p)
    candidates = [d for d in sorted(p.iterdir())
                  if d.is_dir() and not d.name.startswith(".")
                  and (d / "manifest.json").is_file()
                  and not (d / "FAILED.txt").exists()]
    if len(candidates) == 1:
        return _validate_backup_folder(candidates[0])
    if len(candidates) > 1:
        raise AdminError(
            f"该目录下有 {len(candidates)} 个备份包，请填写具体备份包文件夹路径")
    raise AdminError("该文件夹没有 manifest.json，不是完整的 KnowBase 备份包")


def _resolve_backup_dest(backup_name: str, backup_path=None,
                         backup_root: Path | None = None) -> Path:
    """Resolve a backup folder, confined to default/registered roots."""
    if backup_path:
        dest = Path(str(backup_path)).resolve()
        if dest.name != backup_name:
            raise AdminError("备份名称不合法")
        allowed = [r.resolve() for r in
                   ([backup_root] if backup_root else _allowed_roots())]
        if dest.parent not in allowed:
            raise AdminError("该备份不在已登记的备份目录内")
        return dest
    root = (backup_root or BACKUP_ROOT).resolve()
    return (root / backup_name).resolve()


def delete_backup(backup_name: str, *, backup_root: Path | None = None,
                  backup_path=None) -> dict:
    """Delete one manual backup folder. Name-pattern + parent checked;
    refuses while another admin operation (backup/restore/reset) runs."""
    if not _BACKUP_NAME_RE.match(backup_name or ""):
        raise AdminError("备份名称不合法")
    if not _admin_lock.acquire(blocking=False):
        raise AdminBusy("已有备份/重置/恢复正在执行，请等待完成")
    try:
        dest = _resolve_backup_dest(backup_name, backup_path, backup_root)
        if not dest.is_dir():
            raise AdminError(f"备份不存在：{backup_name}")
        shutil.rmtree(dest)
        return {"ok": True, "deleted": backup_name}
    finally:
        _admin_lock.release()


def _upload_snapshot(qdrant_url: str, collection: str, snap_file: Path) -> None:
    """Multipart snapshot upload (stdlib only)."""
    import uuid as _uuid
    boundary = "kb" + _uuid.uuid4().hex
    data = snap_file.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="snapshot"; filename="{snap_file.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{qdrant_url}/collections/{collection}/snapshots/upload?priority=snapshot",
        data=body, method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=1800) as resp:
        payload = json.loads(resp.read() or b"{}")
    if payload.get("result") is not True:
        raise AdminError(f"Qdrant 快照恢复 {collection} 失败：{payload}")


def run_restore(store, qdrant_client, backup_name: str | None,
                confirm_text: str, *,
                worker=None, query_active_fn=None,
                backup_root: Path | None = None, pg_bin: Path | None = None,
                qdrant_url: str | None = None,
                config_path: Path | None = None,
                project_config_path: Path | None = None,
                backup_path=None) -> dict:
    if (confirm_text or "").strip() != RESTORE_CONFIRM_TEXT:
        raise AdminError(f"确认文字不正确，必须完整输入「{RESTORE_CONFIRM_TEXT}」")
    if query_active_fn is not None and query_active_fn():
        raise AdminBusy("有问答正在进行，恢复已拒绝，请等回答完成")
    if not _admin_lock.acquire(blocking=False):
        raise AdminBusy("已有备份/重置/恢复正在执行，请等待完成")
    try:
        if backup_path:
            # Registered-list path first; anything else is a manually
            # specified package (copied/renamed/unregistered) and is
            # accepted on manifest + SHA256 validation alone.
            dest = None
            if backup_name and _BACKUP_NAME_RE.match(backup_name):
                try:
                    dest = _resolve_backup_dest(backup_name, backup_path,
                                                backup_root)
                except AdminError:
                    dest = None
            if dest is None:
                dest = Path(inspect_backup_path(backup_path)["path"])
                backup_name = dest.name
        else:
            if not _BACKUP_NAME_RE.match(backup_name or ""):
                raise AdminError("备份名称不合法")
            dest = _resolve_backup_dest(backup_name, None, backup_root)
        return _run_restore(store, qdrant_client, backup_name or dest.name,
                            dest, pg_bin,
                            qdrant_url or QDRANT_URL, worker,
                            config_path or CONFIG_PATH,
                            project_config_path or PROJECT_CONFIG_PATH)
    finally:
        _admin_lock.release()


def _run_restore(store, client, backup_name, dest, pg_bin, qdrant_url,
                 worker, config_path, project_config_path) -> dict:
    dest = Path(dest).resolve()
    # Verify manifest structure + every file's size/SHA256 BEFORE
    # touching live data (also re-checked here for registered backups).
    info = _validate_backup_folder(dest)
    manifest_files = set(info["files"])
    with store.connect() as c, c.cursor() as cur:
        cur.execute("SELECT count(*) AS n FROM ingestion_jobs WHERE status='running'")
        running = int(cur.fetchone()["n"])
    if running:
        raise AdminBusy(f"有 {running} 个入库任务正在运行，恢复已拒绝")

    if worker is not None:
        worker.stop(timeout=10.0)
    try:
        # 1) PostgreSQL restore (clean: drop existing objects first)
        bin_dir = pg_bin or _pg_bin()
        parts = _dsn_parts(store.dsn)
        env = dict(os.environ, PGPASSWORD=parts["password"])
        r = subprocess.run(
            [str(bin_dir / "pg_restore.exe"), "-h", parts["host"], "-p", parts["port"],
             "-U", parts["user"], "-d", parts["db"], "--clean", "--if-exists",
             "--no-owner", str(dest / "pg.dump")],
            capture_output=True, env=env, timeout=1800)
        if r.returncode != 0:
            raise AdminError(f"pg_restore 失败（exit={r.returncode}）："
                             + r.stderr.decode("utf-8", "replace")[-500:])
        # 2) Qdrant: collections in backup restored; extras removed.
        snap_files = sorted(dest / name for name in manifest_files
                            if name.startswith("qdrant-")
                            and name.endswith(".snapshot"))
        restored = []
        for snap in snap_files:
            coll = snap.name[len("qdrant-"):-len(".snapshot")]
            if client.collection_exists(coll):
                client.delete_collection(coll)
            _upload_snapshot(qdrant_url, coll, snap)
            restored.append(coll)
        for coll in _qdrant_collections(client):
            if coll not in restored:
                client.delete_collection(coll)
        # 3) Config back (models.yaml incl. keys, project.yaml)
        for name, target in (("models.yaml", config_path),
                             ("project.yaml", project_config_path)):
            src = dest / name
            if name in manifest_files and src.exists():
                shutil.copyfile(src, target)
        return {"ok": True, "backup_name": backup_name,
                "backup_path": str(dest),
                "restored_collections": restored,
                "note": "数据库/向量/配置已恢复；code.zip 未自动覆盖运行代码"}
    finally:
        if worker is not None:
            worker.start()
