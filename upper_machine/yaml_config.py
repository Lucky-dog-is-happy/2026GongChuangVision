"""轻量级 YAML 配置文件读取器（优先使用 PyYAML，未安装时自动降级为零依赖子集解析器）。

功能说明:
    用于读取 `config.yaml` 以及 `track_zones.yaml`（多边形区域文件）。
    内置子集解析器支持嵌套字典、列表项（含 `- id: 1` 内联字典）、行内列表 `[1, 2]`、注释与基础标量类型。

使用示例:
    >>> from upper_machine.yaml_config import parse_yaml_text, load_yaml_file
    >>> parse_yaml_text("camera:\\n  width: 640\\n  no_qr: false")
    {'camera': {'width': 640, 'no_qr': False}}
    >>> # cfg = load_yaml_file("config.yaml")
"""

from pathlib import Path
from typing import Any


def _strip_comment(line: str) -> str:
    """剥离单行 YAML 中引号之外的 `# ...` 注释部分。

    参数:
        line (str): 原始单行 YAML 文本。

    返回值:
        str: 去除行尾注释及末尾空白后的文本。
    """
    in_single = False  # 是否处于单引号字符串内部
    in_double = False  # 是否处于双引号字符串内部
    escaped = False    # 双引号内前一个字符是否为反斜杠转义符
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            # 按 YAML 规范，# 位于行首或前面为空白字符时才作为注释起始
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(text: str) -> Any:
    """将 YAML 标量或行内列表字符串转换为对应的 Python 基础数据类型。

    支持类型: None (`~`/`null`), bool (`true`/`false`), 引号字符串, 行内列表 `[...]`, int, float, 普通 str。

    参数:
        text (str): 去除键名后的值文本。

    返回值:
        Any: 解析后的 Python 对象。
    """
    s = text.strip()
    if not s or s in ("~", "null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    # ── 处理单/双引号包裹的字符串 ──
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        return s[1:-1].replace("''", "'")
    # ── 递归解析行内列表 `[a, b, [c, d]]` ──
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline_items(inner)]
    # ── 依次尝试整数、浮点数解析，失败则作为原始字符串返回 ──
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _split_inline_items(text: str) -> list[str]:
    """按顶层逗号分割行内列表元素（正确忽略嵌套括号与引号内的逗号）。

    参数:
        text (str): 方括号内部文本（如 `'1, [2, 3], "a,b"'`）。

    返回值:
        list[str]: 分割后的元素文本列表。
    """
    parts: list[str] = []
    cur: list[str] = []
    depth = 0          # 当前方括号/花括号嵌套深度
    in_single = False
    in_double = False
    for ch in text:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _split_key_value(line: str) -> tuple[str, str] | None:
    """将形如 `key: value` 的 YAML 行拆分为 `(key, value_str)` 元组，忽略引号中的冒号。

    参数:
        line (str): 已去除前导缩进的单行文本。

    返回值:
        tuple[str, str] | None: 拆分成功返回 `(键名, 值字符串)`，非键值对返回 None。
    """
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double:
            if idx == len(line) - 1 or line[idx + 1].isspace():
                return line[:idx].strip(), line[idx + 1:].strip()
    return None


def _parse_block(lines: list[tuple[int, str]], idx: int, base_indent: int) -> tuple[Any, int]:
    """按缩进层级递归解析 YAML 块（列表块或字典映射块）。

    参数:
        lines (list[tuple[int, str]]): `(缩进空格数, 去注释文本)` 列表。
        idx (int): 当前开始解析的行索引。
        base_indent (int): 当前代码块期待的基准缩进列数。

    返回值:
        tuple[Any, int]: `(解析结果 list 或 dict, 下一个未消费的行索引)`。
    """
    if idx >= len(lines):
        return {}, idx

    _, first = lines[idx]
    # ── 分支 1：以 `- ` 开头的 YAML 列表块 ──
    if first.startswith("- ") or first == "-":
        items: list[Any] = []
        while idx < len(lines):
            indent, text = lines[idx]
            if indent < base_indent or not (text.startswith("- ") or text == "-"):
                break
            rest = text[1:].strip() if len(text) > 1 else ""
            if not rest:
                idx += 1
                if idx < len(lines) and lines[idx][0] > indent:
                    val, idx = _parse_block(lines, idx, lines[idx][0])
                    items.append(val)
                else:
                    items.append(None)
            else:
                kv = _split_key_value(rest)
                if kv is not None:
                    # 列表项内嵌字典写法：如 `- id: 1` 后接同缩进层级的 `name: "zone_1"`
                    item_dict: dict[str, Any] = {}
                    k, v = kv
                    item_indent = indent + 2
                    if v:
                        item_dict[k] = _parse_scalar(v)
                        idx += 1
                    else:
                        idx += 1
                        if idx < len(lines) and lines[idx][0] > item_indent:
                            val, idx = _parse_block(lines, idx, lines[idx][0])
                            item_dict[k] = val
                        else:
                            item_dict[k] = None
                    if idx < len(lines) and lines[idx][0] >= item_indent and not lines[idx][1].startswith("-"):
                        more, idx = _parse_block(lines, idx, lines[idx][0])
                        if isinstance(more, dict):
                            item_dict.update(more)
                    items.append(item_dict)
                else:
                    items.append(_parse_scalar(rest))
                    idx += 1
        return items, idx

    # ── 分支 2：键值对字典映射块 ──
    mapping: dict[str, Any] = {}
    while idx < len(lines):
        indent, text = lines[idx]
        if indent < base_indent or text.startswith("- ") or text == "-":
            break
        kv = _split_key_value(text)
        if kv is None:
            raise ValueError(f"Invalid YAML line: {text!r}")
        key, val_str = kv
        if val_str:
            mapping[key] = _parse_scalar(val_str)
            idx += 1
        else:
            idx += 1
            if idx < len(lines) and lines[idx][0] > indent:
                sub_val, idx = _parse_block(lines, idx, lines[idx][0])
                mapping[key] = sub_val
            else:
                mapping[key] = {}
    return mapping, idx


def parse_yaml_text(text: str) -> dict[str, Any]:
    """将 YAML 格式字符串解析为 Python 顶层字典。

    参数:
        text (str): 完整的 YAML 文本内容。

    返回值:
        dict[str, Any]: 解析得到的配置字典（空文件返回空 dict）。

    异常:
        ValueError: 当顶层结构不是字典映射或遇到非法 YAML 语法行时抛出。
    """
    # 优先尝试调用标准库 PyYAML，若当前环境未安装则回退至内置零依赖解析器
    try:
        import yaml  # type: ignore
        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        pass

    # 预处理：去除注释与空行，记录每行的前导空格数
    cleaned: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        stripped = _strip_comment(raw_line)
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        cleaned.append((indent, stripped.strip()))

    if not cleaned:
        return {}
    parsed, _ = _parse_block(cleaned, 0, cleaned[0][0])
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML structure must be a mapping")
    return parsed


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """从磁盘路径读取并解析 YAML 配置文件。

    参数:
        path (str | Path): YAML 文件路径。

    返回值:
        dict[str, Any]: 解析得到的顶层配置字典。
    """
    p = Path(path)
    return parse_yaml_text(p.read_text(encoding="utf-8"))
