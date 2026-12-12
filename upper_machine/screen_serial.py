"""Direct TJC (USART HMI) serial screen driver aligned with screen.HMI."""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
import threading
from typing import Any

TJC_FRAME_END = b"\xff\xff\xff"


def format_task_code_rows(task_code: str | None, placeholder: str = "--") -> tuple[str, str]:
    """Split a 12-digit / 4-group task code into Batch 1 and Batch 2 display strings."""
    if task_code is None:
        return placeholder, placeholder
    clean = str(task_code).strip()
    if not clean:
        return placeholder, placeholder

    if "+" in clean:
        parts = [p.strip() for p in clean.split("+") if p.strip()]
        if len(parts) >= 4:
            return f"{parts[0]}+{parts[1]}", f"{parts[2]}+{parts[3]}"
        if len(parts) == 3:
            return f"{parts[0]}+{parts[1]}", parts[2]
        if len(parts) == 2:
            return f"{parts[0]}+{parts[1]}", placeholder
        if parts:
            return parts[0], placeholder

    digits = "".join(ch for ch in clean if ch.isdigit())
    if len(digits) >= 12:
        return f"{digits[0:3]}+{digits[3:6]}", f"{digits[6:9]}+{digits[9:12]}"
    return clean, placeholder


def format_single_task_code(
    task_code: str | None,
    placeholder: str = "--",
    max_len: int = 20,
) -> str:
    """Format a 12-digit / 4-group task code for a two-line text widget (t0 in screen.HMI)."""
    if task_code is None:
        return placeholder[:max_len] if max_len > 0 else placeholder
    clean = str(task_code).strip()
    if not clean:
        return placeholder[:max_len] if max_len > 0 else placeholder

    if "+" in clean:
        parts = [p.strip() for p in clean.split("+") if p.strip()]
        if len(parts) >= 4:
            formatted = f"{parts[0]}+{parts[1]}+\r\n{parts[2]}+{parts[3]}"
        elif len(parts) == 3:
            formatted = f"{parts[0]}+{parts[1]}+\r\n{parts[2]}"
        else:
            formatted = "+".join(parts)
    else:
        digits = "".join(ch for ch in clean if ch.isdigit())
        if len(digits) >= 12:
            formatted = f"{digits[0:3]}+{digits[3:6]}+\r\n{digits[6:9]}+{digits[9:12]}"
        else:
            formatted = clean
    return formatted[:max_len] if max_len > 0 else formatted


def _escape_tjc_text(text: str) -> str:
    """Escape backslashes, double quotes, and newlines (as TJC \\r) for string assignment."""
    escaped = str(text).replace("\\", "\\\\").replace('"', '\\"')
    return escaped.replace("\r\n", "\\r").replace("\r", "\\r").replace("\n", "\\r")


def encode_tjc_command(cmd: str, encoding: str = "utf-8") -> bytes:
    """Encode a single TJC USART HMI command with 0xFF 0xFF 0xFF terminator."""
    return cmd.encode(encoding, errors="replace") + TJC_FRAME_END


def encode_tjc_text(obj_name: str, text: str, encoding: str = "utf-8") -> bytes:
    """Encode `<obj>.txt="<text>"` command for TJC USART HMI."""
    escaped = _escape_tjc_text(text)
    return encode_tjc_command(f'{obj_name}.txt="{escaped}"', encoding=encoding)


def encode_tjc_val(obj_name: str, value: int, encoding: str = "utf-8") -> bytes:
    """Encode `<obj>.val=<int>` command for TJC USART HMI."""
    return encode_tjc_command(f"{obj_name}.val={int(value)}", encoding=encoding)


@dataclass
class ScreenSerialConfig:
    """Configuration for direct Sunrise -> TJC serial screen communication (matches screen.HMI)."""

    enabled: bool = True
    port: str = "/dev/ttyS3"
    baudrate: int = 115200
    encoding: str = "utf-8"
    timeout: float = 0.1
    init_commands: list[str] = field(default_factory=list)
    # Default widget mapping matching screen.HMI (page0: t0, t1="放置"->t2, t3="抓取"->t4)
    task_obj: str = "t0"
    task_max_len: int = 20
    placeholder: str = "--"
    pick_obj: str = "t4"
    pick_attr: str = "txt"
    place_obj: str = "t2"
    place_attr: str = "txt"
    # Optional split-row widgets if another .HMI layout uses separate batch/count text boxes
    row1_obj: str = ""
    row2_obj: str = ""
    row3_obj: str = ""
    row3_format: str = "抓取:{pick}  放置:{place}"

    @classmethod
    def from_yaml_dict(cls, cfg: dict[str, Any] | None) -> "ScreenSerialConfig":
        """Build ScreenSerialConfig from the `screen_serial` section of config.yaml."""
        sec = cfg or {}
        init_cmds = sec.get("init_commands")
        return cls(
            enabled=bool(sec.get("enabled", True)),
            port=str(sec.get("port", "/dev/ttyS3")),
            baudrate=int(sec.get("baudrate", 115200)),
            encoding=str(sec.get("encoding", "utf-8")),
            timeout=float(sec.get("timeout", 0.1)),
            init_commands=[str(c) for c in init_cmds] if isinstance(init_cmds, list) else [],
            task_obj=str(sec.get("task_obj", "t0") or ""),
            task_max_len=int(sec.get("task_max_len", 20)),
            placeholder=str(sec.get("placeholder", "--")),
            pick_obj=str(sec.get("pick_obj", "t4") or ""),
            pick_attr=str(sec.get("pick_attr", "txt") or "txt"),
            place_obj=str(sec.get("place_obj", "t2") or ""),
            place_attr=str(sec.get("place_attr", "txt") or "txt"),
            row1_obj=str(sec.get("row1_obj", "") or ""),
            row2_obj=str(sec.get("row2_obj", "") or ""),
            row3_obj=str(sec.get("row3_obj", "") or ""),
            row3_format=str(sec.get("row3_format", "抓取:{pick}  放置:{place}")),
        )


class ScreenSerialDisplay:
    """Thread-safe TJC serial screen client with dirty-checked UI updates."""

    def __init__(self, config: ScreenSerialConfig | None = None, serial_factory: Any = None):
        self.config = config or ScreenSerialConfig()
        self._serial_factory = serial_factory
        self._serial: Any = None
        self._lock = threading.Lock()
        self._last_state: dict[str, Any] = {}

    @property
    def is_open(self) -> bool:
        return bool(self._serial and getattr(self._serial, "is_open", True))

    def open(self) -> bool:
        """Open the dedicated serial screen port and initialize display state."""
        if self.is_open:
            return True
        try:
            if self._serial_factory is not None:
                self._serial = self._serial_factory(
                    port=self.config.port,
                    baudrate=self.config.baudrate,
                    timeout=self.config.timeout,
                )
            else:
                import serial

                self._serial = serial.Serial(
                    port=self.config.port,
                    baudrate=self.config.baudrate,
                    bytesize=serial.EIGHTBITS,
                    parity=serial.PARITY_NONE,
                    stopbits=serial.STOPBITS_ONE,
                    timeout=self.config.timeout,
                    xonxoff=False,
                    rtscts=False,
                    dsrdtr=False,
                )
        except Exception as exc:
            print(f"[ScreenSerial] Open failed on {self.config.port}: {exc}", file=sys.stderr)
            self._serial = None
            return False

        self._last_state.clear()
        # Flush any boot noise in the HMI receive buffer, then run optional init commands.
        self._write_raw(TJC_FRAME_END)
        for cmd in self.config.init_commands:
            clean_cmd = str(cmd).strip()
            if clean_cmd:
                self.send_command(clean_cmd)
        print(f"[ScreenSerial] Opened: {self.config.port} @ {self.config.baudrate} (TJC HMI)")
        return True

    def close(self) -> None:
        """Close the serial screen port."""
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
                self._serial = None

    def _write_raw(self, data: bytes) -> bool:
        if not self.is_open:
            return False
        with self._lock:
            if not self.is_open:
                return False
            try:
                self._serial.write(data)
                if hasattr(self._serial, "flush"):
                    self._serial.flush()
                return True
            except Exception as exc:
                print(f"[ScreenSerial] Write failed: {exc}", file=sys.stderr)
                return False

    def send_command(self, cmd: str) -> bool:
        """Send a raw TJC command string terminated by 0xFF 0xFF 0xFF."""
        return self._write_raw(encode_tjc_command(cmd, encoding=self.config.encoding))

    def set_text(self, obj_name: str, text: str) -> bool:
        """Update a TJC text widget (`<obj>.txt="..."`)."""
        if not obj_name:
            return False
        return self._write_raw(encode_tjc_text(obj_name, text, encoding=self.config.encoding))

    def set_val(self, obj_name: str, value: int) -> bool:
        """Update a TJC numeric widget (`<obj>.val=<int>`)."""
        if not obj_name:
            return False
        return self._write_raw(encode_tjc_val(obj_name, value, encoding=self.config.encoding))

    def _write_attr(self, obj_name: str, attr: str, value: int) -> bool:
        if attr.strip().lower() == "txt":
            return self.set_text(obj_name, str(int(value)))
        return self.set_val(obj_name, int(value))

    def update(
        self,
        task_code: str | None,
        pick_count: int,
        place_count: int,
        *,
        force: bool = False,
    ) -> bool:
        """Push changed UI fields (task code + pick & place counts)."""
        if not self.is_open:
            return False

        pick = max(0, int(pick_count))
        place = max(0, int(place_count))

        ok = True
        text_updates: list[tuple[str, str, str]] = []
        if self.config.task_obj:
            task_text = format_single_task_code(
                task_code,
                placeholder=self.config.placeholder,
                max_len=self.config.task_max_len,
            )
            text_updates.append(("task", self.config.task_obj, task_text))

        if self.config.row1_obj or self.config.row2_obj:
            row1_text, row2_text = format_task_code_rows(task_code, placeholder=self.config.placeholder)
            if self.config.row1_obj:
                text_updates.append(("row1", self.config.row1_obj, row1_text))
            if self.config.row2_obj:
                text_updates.append(("row2", self.config.row2_obj, row2_text))

        if self.config.row3_obj:
            row3_text = self.config.row3_format.format(pick=pick, place=place)
            text_updates.append(("row3", self.config.row3_obj, row3_text))

        for key, obj_name, text_val in text_updates:
            if force or self._last_state.get(key) != text_val:
                if self.set_text(obj_name, text_val):
                    self._last_state[key] = text_val
                else:
                    ok = False

        if self.config.pick_obj and (force or self._last_state.get("pick") != pick):
            if self._write_attr(self.config.pick_obj, self.config.pick_attr, pick):
                self._last_state["pick"] = pick
            else:
                ok = False

        if self.config.place_obj and (force or self._last_state.get("place") != place):
            if self._write_attr(self.config.place_obj, self.config.place_attr, place):
                self._last_state["place"] = place
            else:
                ok = False

        return ok
