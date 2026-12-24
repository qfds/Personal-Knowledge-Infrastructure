"""Persist source-root path changes into config/project.yaml.

Targeted line rewrite (UTF-8 bytes in/out) so comments and unrelated
sections survive untouched -- a full YAML dump would strip them.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path


def _yaml_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def update_source_root_path(project_yaml: Path, root_name: str | None,
                            new_path: str) -> dict:
    """Set the path of one source_roots entry; create the section if absent.

    Returns {name, path, backup}. Raises ValueError on invalid input.
    """
    new_path = (new_path or "").strip()
    if not new_path:
        raise ValueError("根目录路径不能为空")
    # Absolute Windows (D:\..., \\server\share) or POSIX path only.
    if not (re.match(r"^[A-Za-z]:[\\/]", new_path) or new_path.startswith("\\\\")
            or new_path.startswith("/")):
        raise ValueError("根目录必须是绝对路径（如 D:\\Archive）")
    if "\n" in new_path or "\r" in new_path:
        raise ValueError("根目录路径包含非法字符")

    text = ""
    if project_yaml.exists():
        text = project_yaml.read_bytes().decode("utf-8")
    lines = text.splitlines()

    # Locate source_roots section and its entries.
    sec_start = None
    for i, ln in enumerate(lines):
        if re.match(r"^source_roots\s*:", ln):
            sec_start = i
            break

    backup = None
    if project_yaml.exists():
        backup = project_yaml.with_name(
            project_yaml.name + ".bak-" + time.strftime("%Y%m%d%H%M%S"))
        shutil.copyfile(project_yaml, backup)

    if sec_start is None:
        name = root_name or "LOCAL_D"
        block = ["", "source_roots:",
                 f"  - name: {name}",
                 f"    path: {_yaml_quote(new_path)}",
                 "    type: local_ssd",
                 '    description: ""']
        lines = lines + block
        _atomic_write(project_yaml, lines)
        return {"name": name, "path": new_path,
                "backup": str(backup) if backup else None}

    # Walk entries inside the section (until a top-level key or EOF).
    entries = []  # (start_idx, name, path_idx)
    cur = None
    for i in range(sec_start + 1, len(lines)):
        ln = lines[i]
        if re.match(r"^\S", ln) and ln.strip():
            break
        m = re.match(r"^(\s*)-\s+name\s*:\s*(.+?)\s*$", ln)
        if m:
            cur = {"start": i, "name": m.group(2).strip().strip('"').strip("'"),
                   "path_idx": None, "indent": m.group(1)}
            entries.append(cur)
            continue
        m2 = re.match(r"^(\s*)path\s*:", ln)
        if m2 and cur is not None and cur["path_idx"] is None:
            cur["path_idx"] = i
            cur["path_indent"] = m2.group(1)

    if not entries:
        name = root_name or "LOCAL_D"
        ins = sec_start + 1
        lines[ins:ins] = [f"  - name: {name}",
                          f"    path: {_yaml_quote(new_path)}",
                          "    type: local_ssd",
                          '    description: ""']
        _atomic_write(project_yaml, lines)
        return {"name": name, "path": new_path,
                "backup": str(backup) if backup else None}

    target = None
    for e in entries:
        if root_name and e["name"] == root_name:
            target = e
            break
    if target is None:
        if root_name:
            raise ValueError(f"未找到名为 {root_name} 的数据源根目录")
        target = entries[0]

    if target["path_idx"] is not None:
        indent = target.get("path_indent", "    ")
        lines[target["path_idx"]] = f"{indent}path: {_yaml_quote(new_path)}"
    else:
        lines.insert(target["start"] + 1,
                     f"{target['indent']}  path: {_yaml_quote(new_path)}")
    _atomic_write(project_yaml, lines)
    return {"name": target["name"], "path": new_path,
            "backup": str(backup) if backup else None}


def _atomic_write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    os.replace(tmp, path)
