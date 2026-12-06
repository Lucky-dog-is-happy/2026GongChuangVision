"""Lightweight YAML reader (uses PyYAML if installed, else zero-dependency subset parser)."""

from pathlib import Path
from typing import Any


def _strip_comment(line: str) -> str:
    """Strip unquoted `# ...` comments from a single YAML line."""
    in_single = False
    in_double = False
    escaped = False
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
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    if not s or s in ("~", "null", "Null", "NULL"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if s.startswith('"'):
            return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_inline_items(inner)]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _split_inline_items(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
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
    if idx >= len(lines):
        return {}, idx

    _, first = lines[idx]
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
                    # Inline mapping inside list item: `- id: 1` followed by same-item keys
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
    """Parse a YAML string into a Python dict."""
    try:
        import yaml  # type: ignore
        loaded = yaml.safe_load(text)
        return loaded if isinstance(loaded, dict) else {}
    except ImportError:
        pass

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
    """Load YAML mapping from disk."""
    p = Path(path)
    return parse_yaml_text(p.read_text(encoding="utf-8"))
