"""Write a model pack into the `model` partition (the app and settings are left alone).

    python tools/models/flash_models.py build/models.bin   # erases the partition, then writes
    python tools/models/flash_models.py --erase            # wipe the partition

Experiment rows are deployed with tools/models/deploy.py, which calls this and then checks the board.

Close the live view / monitor first: esptool needs the serial port.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.link.config import default_port, partition  # noqa: E402


def esptool_command() -> list[str]:
    """esptool from this Python if installed, otherwise the copy PlatformIO ships."""
    if importlib.util.find_spec("esptool"):
        return [sys.executable, "-m", "esptool"]
    pio = Path.home() / ".platformio"
    script = pio / "packages" / "tool-esptoolpy" / "esptool.py"
    python = pio / "penv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if script.exists() and python.exists():
        return [str(python), str(script)]
    raise SystemExit("esptool not found: pip install esptool, or build once with PlatformIO")


def _run(command: list[str]) -> int:
    print(" ".join(command))
    return subprocess.call(command)


def flash_pack(pack: Path | None, port: str | None = None, erase_first: bool = True) -> int:
    """Erase the whole model partition (so nothing of an earlier row survives), then write `pack`.
    With pack=None only erase. Returns esptool's exit code; the board is reset afterwards."""
    offset, size = partition("model")
    base = esptool_command() + ["--chip", "esp32s3", "--port", port or default_port(), "--baud", "921600"]
    if pack is not None and pack.stat().st_size > size:
        raise SystemExit(f"{pack} is {pack.stat().st_size} bytes; the partition holds {size}")
    if erase_first or pack is None:
        # --after no_reset when a write follows, so the board doesn't boot an empty partition in between
        after = ["--after", "no_reset"] if pack is not None else []
        code = _run(base + after + ["erase_region", hex(offset), hex(size)])
        if code or pack is None:
            return code
    return _run(base + ["write_flash", hex(offset), str(pack)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack", nargs="?", help="file from pack_models.py")
    parser.add_argument("--port")
    parser.add_argument("--erase", action="store_true", help="erase the model partition instead")
    parser.add_argument("--no-erase", action="store_true", help="write without erasing the partition first")
    args = parser.parse_args()
    if not args.erase and not args.pack:
        parser.error("give a pack file or --erase")
    sys.exit(flash_pack(None if args.erase else Path(args.pack), args.port, erase_first=not args.no_erase))


if __name__ == "__main__":
    main()
