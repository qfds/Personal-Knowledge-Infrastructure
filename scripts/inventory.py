#!/usr/bin/env python3
"""KnowBase M0 数据盘点工具。

扫描一个或多个数据源目录，统计文件数量、容量、格式分布、扩展名与文件签名
是否一致、完全重复（SHA256）、疑似版本（同名不同内容）和损坏/不可读文件，
输出 CSV 明细和 HTML 汇总报告。

设计原则（来自技术设计说明书 M0）：
- 只读扫描，绝不修改或删除源文件。
- 流式计算 SHA256，不把大文件整体读入内存。
- 使用 MIME/文件签名识别实际格式，不只依赖扩展名。
- 数据源不可用（路径不存在/非目录）时中止并报告，不做“空目录全量扫描”。

用法：
    python inventory.py --root "D:\\KnowBaseArchive" --root "E:\\Archive02" \
        --out reports/inventory --config config/project.yaml
    python inventory.py --self-test     # 用内置临时样本验证工具本身
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

try:
    import yaml
except ImportError:
    yaml = None

CHUNK_SIZE = 1024 * 1024  # 1 MiB 流式读取

# 文件签名（magic bytes）-> 规范格式名。偏移量与字节序列。
SIGNATURES: list[tuple[str, int, bytes]] = [
    ("pdf", 0, b"%PDF-"),
    ("zip_container", 0, b"PK\x03\x04"),   # docx/xlsx/pptx/zip 都是 ZIP 容器，需看内部条目
    ("ole2", 0, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"),  # 老版 doc/xls/ppt/msg
    ("png", 0, b"\x89PNG\r\n\x1a\n"),
    ("jpeg", 0, b"\xff\xd8\xff"),
    ("tiff_le", 0, b"II*\x00"),
    ("tiff_be", 0, b"MM\x00*"),
    ("gif87", 0, b"GIF87a"),
    ("gif89", 0, b"GIF89a"),
    ("pst", 0, b"!BDN"),                  # Outlook PST
    ("gzip", 0, b"\x1f\x8b\x08"),
    ("rar", 0, b"Rar!\x1a\x07"),
    ("sevenzip", 0, b"7z\xbc\xaf'\x1c"),
]

ZIP_TYPE_HINTS = [
    ("word/", "docx"),
    ("xl/", "xlsx"),
    ("ppt/", "pptx"),
]

EXT_TO_KIND: dict[str, str] = {}
DEFAULT_CATEGORY_MAP = {
    "pdf": ["pdf"],
    "word": [".doc", ".docx", ".dot", ".dotx"],
    "excel": [".xls", ".xlsx", ".xlsm", ".xlsb"],
    "ppt": [".ppt", ".pptx", ".pptm"],
    "email": [".eml", ".msg", ".pst", ".ost"],
    "image": [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"],
    "text": [".txt", ".md", ".html", ".htm", ".csv", ".json", ".xml", ".log"],
    "archive": [".zip", ".rar", ".7z", ".gz", ".tar"],
}


def build_ext_map(config: dict | None) -> dict[str, str]:
    mapping = DEFAULT_CATEGORY_MAP
    if config and isinstance(config.get("supported_extensions"), dict):
        mapping = config["supported_extensions"]
    m: dict[str, str] = {}
    for kind, exts in mapping.items():
        for e in exts:
            e = e.lower()
            if not e.startswith("."):
                e = "." + e
            m[e] = kind
    return m


@dataclass
class FileRecord:
    root: str
    relative_path: str
    file_name: str
    extension: str
    category: str
    size_bytes: int
    modified_at: str
    sha256: str
    detected_format: str
    signature_ok: str
    status: str  # ok / unreadable / hash_error / unsupported / empty
    note: str = ""


@dataclass
class InventoryResult:
    roots: list[str] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    total_files: int = 0
    total_bytes: int = 0
    category_counts: Counter = field(default_factory=Counter)
    category_bytes: Counter = field(default_factory=Counter)
    ext_counts: Counter = field(default_factory=Counter)
    status_counts: Counter = field(default_factory=Counter)
    signature_mismatch: int = 0
    duplicate_groups: int = 0
    duplicate_files: int = 0
    duplicate_bytes: int = 0
    version_candidate_groups: int = 0
    version_candidate_files: int = 0
    error_roots: list[str] = field(default_factory=list)
    records: list[FileRecord] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "roots": self.roots,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "category_counts": dict(self.category_counts),
            "category_bytes": dict(self.category_bytes),
            "ext_counts": dict(self.ext_counts.most_common()),
            "status_counts": dict(self.status_counts),
            "signature_mismatch": self.signature_mismatch,
            "duplicate_groups": self.duplicate_groups,
            "duplicate_files": self.duplicate_files,
            "duplicate_bytes": self.duplicate_bytes,
            "version_candidate_groups": self.version_candidate_groups,
            "version_candidate_files": self.version_candidate_files,
            "error_roots": self.error_roots,
        }


def detect_format(path: Path, extension: str) -> str:
    """尽力检测文件真实格式；返回规范格式字符串（不盲信扩展名）。"""
    import zipfile
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except OSError:
        return "unreadable"

    head_low = head.lstrip().lower()
    if head_low.startswith((b"<!doctype html", b"<html")):
        return "html"

    for kind, offset, magic in SIGNATURES:
        if len(head) >= offset + len(magic) and head[offset:offset + len(magic)] == magic:
            if kind == "zip_container":
                try:
                    with zipfile.ZipFile(path, "r") as zf:
                        names = zf.namelist()[:64]
                        for prefix, fmt in ZIP_TYPE_HINTS:
                            if any(n.startswith(prefix) for n in names):
                                return fmt
                except Exception:
                    pass
                return "zip"
            if kind == "ole2":
                lower = path.name.lower()
                if lower.endswith((".doc", ".dot")):
                    return "doc"
                if lower.endswith((".xls",)):
                    return "xls"
                if lower.endswith((".ppt",)):
                    return "ppt"
                if lower.endswith((".msg",)):
                    return "msg"
                return "ole2"
            if kind in ("gif87", "gif89"):
                return "gif"
            return kind

    # 纯文本 / EML 兜底
    if extension == ".eml" and (b"subject:" in head_low or b"from:" in head_low or b"received:" in head_low):
        return "eml"
    if extension in (".txt", ".md", ".csv", ".json", ".xml", ".log", ".htm", ".html"):
        return "text"
    return "unknown"


def signature_matches(category: str, detected: str) -> bool:
    if category == "pdf":
        return detected == "pdf"
    if category == "word":
        return detected in ("docx", "doc", "zip", "ole2")
    if category == "excel":
        return detected in ("xlsx", "xls", "zip", "ole2")
    if category == "ppt":
        return detected in ("pptx", "ppt", "zip", "ole2")
    if category == "email":
        return detected in ("msg", "pst", "eml", "ole2")
    if category == "image":
        return detected in ("png", "jpeg", "tiff_le", "tiff_be", "gif", "image")
    if category == "text":
        return detected in ("text", "html", "unknown")
    if category == "archive":
        return detected in ("zip", "gzip", "rar", "sevenzip", "archive")
    return True


def sha256_stream(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def classify(ext: str, ext_map: dict[str, str]) -> str:
    return ext_map.get(ext.lower(), "other")


def scan_roots(roots: Iterable[str], ext_map: dict[str, str]) -> InventoryResult:
    result = InventoryResult(roots=list(roots))
    result.started_at = datetime.now(timezone.utc).isoformat()

    for root_str in roots:
        root = Path(root_str)
        if not root.exists() or not root.is_dir():
            result.error_roots.append(root_str)
            continue

        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            # 忽略系统目录
            dirnames[:] = [d for d in dirnames if d not in ("$RECYCLE.BIN", "System Volume Information", "__pycache__")]
            for name in filenames:
                p = Path(dirpath) / name
                try:
                    st = p.stat()
                except OSError as e:
                    result.records.append(FileRecord(
                        root=root_str, relative_path=str(p.relative_to(root)), file_name=name,
                        extension=p.suffix.lower(), category="other", size_bytes=0,
                        modified_at="", sha256="", detected_format="", signature_ok="no",
                        status="unreadable", note=str(e),
                    ))
                    continue

                ext = p.suffix.lower()
                cat = classify(ext, ext_map)
                detected = detect_format(p, ext)
                status = "ok"
                note = ""

                if st.st_size == 0:
                    status = "empty"
                # 只有 text / other 类别允许 unknown；pdf/office/email/image/archive
                # 若签名缺失或不符都应标记，避免“扩展名骗人”。
                if cat in ("text", "other"):
                    sig_ok = True
                else:
                    sig_ok = signature_matches(cat, detected)
                if not sig_ok:
                    note = f"extension {ext} vs signature {detected}"
                    result.signature_mismatch += 1

                digest = ""
                try:
                    digest = sha256_stream(p)
                except OSError as e:
                    status = "hash_error"
                    note = str(e)

                rec = FileRecord(
                    root=root_str,
                    relative_path=str(p.relative_to(root)),
                    file_name=name,
                    extension=ext,
                    category=cat,
                    size_bytes=st.st_size,
                    modified_at=datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
                    sha256=digest,
                    detected_format=detected,
                    signature_ok="yes" if sig_ok else "no",
                    status=status,
                    note=note,
                )
                result.records.append(rec)
                result.total_files += 1
                result.total_bytes += st.st_size
                result.category_counts[cat] += 1
                result.category_bytes[cat] += st.st_size
                result.ext_counts[ext or "(none)"] += 1
                result.status_counts[status] += 1

    # 完全重复分析
    by_hash: dict[str, list[FileRecord]] = defaultdict(list)
    for rec in result.records:
        if rec.sha256 and rec.status == "ok":
            by_hash[rec.sha256].append(rec)
    dup_groups = [v for v in by_hash.values() if len(v) > 1]
    result.duplicate_groups = len(dup_groups)
    for group in dup_groups:
        extra = group[1:]
        result.duplicate_files += len(extra)
        result.duplicate_bytes += sum(r.size_bytes for r in extra)
        for r in group:
            r.note = (r.note + " | " if r.note else "") + "DUPLICATE"

    # 疑似版本：跨目录/跨来源同名但内容（SHA256）不同的文件
    by_name: dict[str, set[str]] = defaultdict(set)
    for rec in result.records:
        if rec.sha256:
            by_name[rec.file_name.lower()].add(rec.sha256)
    version_groups = {k: v for k, v in by_name.items() if len(v) > 1}
    result.version_candidate_groups = len(version_groups)
    result.version_candidate_files = sum(len(v) for v in version_groups.values())

    result.finished_at = datetime.now(timezone.utc).isoformat()
    return result


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0:
            return f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def write_csv(result: InventoryResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "inventory.csv"
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["root", "relative_path", "file_name", "extension", "category",
                    "size_bytes", "modified_at", "sha256", "detected_format",
                    "signature_ok", "status", "note"])
        for r in result.records:
            w.writerow([r.root, r.relative_path, r.file_name, r.extension, r.category,
                        r.size_bytes, r.modified_at, r.sha256, r.detected_format,
                        r.signature_ok, r.status, r.note])
    return path


def write_json(result: InventoryResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "inventory_summary.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result.as_dict(), f, ensure_ascii=False, indent=2)
    return path


def write_html(result: InventoryResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "inventory.html"
    d = result.as_dict()
    cat_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td><td>{human_bytes(d['category_bytes'].get(k, 0))}</td></tr>"
        for k, v in sorted(d["category_counts"].items(), key=lambda x: -x[1])
    )
    ext_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
        for k, v in list(d["ext_counts"].items())[:30]
    )
    status_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
        for k, v in d["status_counts"].items()
    )
    err_rows = "".join(f"<li>{html.escape(e)}</li>" for e in d["error_roots"]) or "<li>无</li>"
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>KnowBase M0 数据盘点报告</title>
<style>
body{{font-family:"Segoe UI","Microsoft YaHei",sans-serif;margin:2rem;color:#222}}
h1{{color:#1a4d8f}} h2{{border-bottom:2px solid #1a4d8f;padding-bottom:.3rem}}
table{{border-collapse:collapse;margin:1rem 0}} td,th{{border:1px solid #ccc;padding:.4rem .8rem;text-align:left}}
th{{background:#eef3fa}} .kpi{{font-size:1.1rem;background:#f5f8fc;padding:1rem;border-radius:8px}}
.warn{{color:#a00}}
</style></head><body>
<h1>KnowBase M0 数据盘点报告</h1>
<p>生成时间：{html.escape(d['finished_at'])}</p>
<div class="kpi">
<p>扫描根目录：{', '.join(html.escape(r) for r in d['roots']) or '（无）'}</p>
<p>文件总数：<b>{d['total_files']}</b> ｜ 总容量：<b>{human_bytes(d['total_bytes'])}</b></p>
<p>完全重复文件：<b>{d['duplicate_files']}</b>（{d['duplicate_groups']} 组，可节省 {human_bytes(d['duplicate_bytes'])}）</p>
<p>扩展名/签名不一致：<b class="warn">{d['signature_mismatch']}</b> ｜ 疑似版本组：<b>{d['version_candidate_groups']}</b></p>
</div>
<h2>格式分类</h2><table><tr><th>类别</th><th>文件数</th><th>容量</th></tr>{cat_rows}</table>
<h2>状态分布</h2><table><tr><th>状态</th><th>数量</th></tr>{status_rows}</table>
<h2>扩展名 Top 30</h2><table><tr><th>扩展名</th><th>数量</th></tr>{ext_rows}</table>
<h2>不可访问的数据源</h2><ul>{err_rows}</ul>
<p style="color:#666;font-size:.85rem">说明：本报告由只读扫描生成，未修改或删除任何源文件。疑似版本仅提示同名不同内容，不做自动删除。</p>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)
    return path


def self_test(tmp_base: str | None = None) -> None:
    """构造临时样本，验证 SHA256、重复检测、签名检测与报告输出。"""
    with tempfile.TemporaryDirectory(dir=tmp_base) as td:
        root = Path(td) / "archive"
        root.mkdir()
        (root / "a.pdf").write_bytes(b"%PDF-1.7\n" + b"hello" * 500)
        (root / "a_copy.pdf").write_bytes(b"%PDF-1.7\n" + b"hello" * 500)
        (root / "b.docx").write_bytes(b"PK\x03\x04" + b"fake docx content" * 100)
        (root / "c.txt").write_text("hello world", encoding="utf-8")
        (root / "empty.pdf").write_bytes(b"")
        (root / "fake.pdf").write_bytes(b"not a real pdf" * 50)
        r = scan_roots([str(root)], build_ext_map(None))
        assert r.total_files == 6, r.total_files
        assert r.duplicate_groups == 1, r.duplicate_groups
        assert r.duplicate_files == 1, r.duplicate_files
        assert r.status_counts["empty"] == 1, r.status_counts
        assert r.signature_mismatch >= 1, r.signature_mismatch
        assert r.category_counts["pdf"] == 3, r.category_counts
        with tempfile.TemporaryDirectory() as od:
            write_csv(r, Path(od)); write_json(r, Path(od)); write_html(r, Path(od))
            assert (Path(od) / "inventory.csv").exists()
        print("SELF-TEST OK: 6 files, 1 duplicate group, signature mismatch detected, reports generated")


def _parse_simple_yaml(text: str) -> dict:
    """解析项目配置所需的极简 YAML 子集（缩进映射 + 行内列表），无外部依赖。
    支持形如：
      project:
        name: KnowBase
      source_roots:
        - name: LOCAL_D
          path: "D:\\\\KnowBaseArchive"
          type: local_ssd
      supported_extensions:
        pdf: [".pdf"]
    """
    import re
    def scalar(s: str):
        s = s.strip()
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            return [scalar(x) for x in re.findall(r'"[^"]*"|\'[^\']*\'|[^,]+', inner)]
        if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
            return s[1:-1].replace("\\\\", "\\")
        return s

    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    root: dict = {}
    stack: list[tuple[int, object]] = [(-1, root)]
    for ln in lines:
        indent = len(ln) - len(ln.lstrip(" "))
        content = ln.strip()
        while len(stack) > 1 and stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        if content.startswith("- "):
            item_text = content[2:]
            if isinstance(parent, list):
                if ":" in item_text:
                    item: dict = {}
                    k, v = item_text.split(":", 1)
                    item[k.strip()] = scalar(v)
                    parent.append(item)
                    stack.append((indent + 2, item))
                else:
                    parent.append(scalar(item_text))
            continue
        if ":" in content:
            k, v = content.split(":", 1)
            k = k.strip(); v = v.strip()
            if not v:
                child: dict = {}
                parent[k] = child
                stack.append((indent, child))
            elif v.startswith("["):
                parent[k] = scalar(v)
            else:
                parent[k] = scalar(v)
                # 若后续有更深缩进的子项，把刚写入的标量替换成 dict
                stack.append((indent, parent))
    # 修正：source_roots 中 "- name:" 后续行应进入同一 dict
    # 上面的栈逻辑对列表项已处理；这里做一次二次修正
    def fix(node):
        if isinstance(node, dict):
            for key, val in list(node.items()):
                if isinstance(val, str) and val == "":
                    node[key] = {}
                else:
                    fix(val)
        elif isinstance(node, list):
            for item in node:
                fix(item)
    # 已知列表字段需要合并同一列表项的后续键
    if "source_roots" in root and isinstance(root["source_roots"], list):
        items = root["source_roots"]
        merged: list = []
        for item in items:
            if isinstance(item, dict):
                if merged and "name" in item and "path" in item and "name" in merged[-1]:
                    merged[-1].update(item)
                else:
                    merged.append(item)
            else:
                merged.append(item)
        root["source_roots"] = merged
    return root


def load_config(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    text = p.read_text(encoding="utf-8")
    if yaml is not None:
        return yaml.safe_load(text)
    from mini_yaml import loads
    return loads(text)


def main() -> int:
    ap = argparse.ArgumentParser(description="KnowBase M0 文档盘点工具")
    ap.add_argument("--root", action="append", default=[], help="扫描根目录，可重复指定")
    ap.add_argument("--out", default="reports/inventory", help="报告输出目录")
    ap.add_argument("--config", default=None, help="项目配置文件 config/project.yaml")
    ap.add_argument("--self-test", action="store_true", help="运行内置自检")
    ap.add_argument("--tmp-base", default=None, help="自检临时目录的父目录（默认系统临时目录）")
    args = ap.parse_args()

    if args.self_test:
        self_test(args.tmp_base)
        return 0

    config = load_config(args.config)
    roots = args.root
    if not roots and config:
        roots = [s["path"] for s in config.get("source_roots", []) if s.get("path")]
    if not roots:
        print("错误：请用 --root 指定至少一个扫描根目录，或在 --config 中配置 source_roots。", file=sys.stderr)
        return 2

    ext_map = build_ext_map(config)
    result = scan_roots(roots, ext_map)
    out_dir = Path(args.out)
    csv_path = write_csv(result, out_dir)
    json_path = write_json(result, out_dir)
    html_path = write_html(result, out_dir)

    d = result.as_dict()
    print(f"扫描完成：{d['total_files']} 个文件，{human_bytes(d['total_bytes'])}")
    print(f"完全重复：{d['duplicate_files']} 个（{d['duplicate_groups']} 组）")
    print(f"扩展名/签名不一致：{d['signature_mismatch']}")
    if d["error_roots"]:
        print("不可访问的数据源（未执行空目录扫描）：")
        for e in d["error_roots"]:
            print("  - " + e)
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    print(f"HTML: {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
