"""极简 YAML 子集解析器：仅支持本项目 config/project.yaml 所需结构。
缩进映射 + 行内列表 + 列表项多行字典，无外部依赖。
"""
import re


def _scalar(s: str):
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_scalar(x) for x in re.findall(r'"[^"]*"|\'[^\']*\'|[^,]+', inner) if x.strip()]
    # Strip a trailing inline comment when it follows a quoted or plain value.
    s = re.sub(r"\s+#.*$", "", s).strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1].replace("\\\\", "\\")
    return s


def loads(text: str) -> dict:
    lines = []
    for ln in text.splitlines():
        if not ln.strip() or ln.strip().startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        lines.append((indent, ln.strip()))

    root: dict = {}
    # 栈元素: dict(indent, container, parent_key, parent_container)
    stack = [{"indent": -1, "container": root, "key": None, "parent": None}]

    def set_value(container, key, value):
        container[key] = value

    for indent, content in lines:
        while len(stack) > 1 and stack[-1]["indent"] >= indent:
            stack.pop()
        frame = stack[-1]
        container = frame["container"]

        if content.startswith("- "):
            item_text = content[2:].strip()
            # 父容器若是刚创建的空 dict，则升级为 list 并修正祖父引用
            if isinstance(container, dict) and len(container) == 0 and frame["key"] is not None:
                new_list: list = []
                set_value(frame["parent"], frame["key"], new_list)
                frame["container"] = new_list
                container = new_list
            if isinstance(container, list):
                if ":" in item_text:
                    k, v = item_text.split(":", 1)
                    item = {k.strip(): _scalar(v)}
                    container.append(item)
                    stack.append({"indent": indent + 1, "container": item,
                                  "key": None, "parent": container})
                else:
                    container.append(_scalar(item_text))
            continue

        if ":" not in content:
            continue
        k, v = content.split(":", 1)
        k = k.strip(); v = v.strip()

        if isinstance(container, list):
            # 列表项字典的后续键
            item_frame = stack[-1]
            item = item_frame["container"]
            if isinstance(item, dict):
                if v == "":
                    child: dict = {}
                    item[k] = child
                    stack.append({"indent": indent, "container": child,
                                  "key": k, "parent": item})
                else:
                    item[k] = _scalar(v)
            continue

        # 普通 dict 节点
        if v == "":
            child: dict = {}
            container[k] = child
            stack.append({"indent": indent, "container": child,
                          "key": k, "parent": container})
        else:
            container[k] = _scalar(v)
    return root
