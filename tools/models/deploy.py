"""Deploy one experiment row to the board, the same way for every row (docs/EXPERIMENT_PLAN.md §0.4).

    python tools/models/deploy.py models/B0
    python tools/models/deploy.py models/S-QC --port COM9

Steps, each of which must pass:
  1. check models/<row>/manifest.json and its files
  2. pack only this row: model files (by stem) + the device manifest
  3. erase the whole `model` partition, then write the pack (the app is untouched)
  4. reset, wait for the board to boot straight into the row
  5. verify: protocol, firmware hash, the pack's files and CRCs on the device, the loaded row and
     input size, where its weights went, and the free heap before loading against this
     firmware's reference (build/deploy/reference.json, created by the first deploy)
  6. write results/deploy/<time>_<row>.json, which every measurement of the row refers to

Close the live view / monitor first: esptool and this tool need the serial port.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.link import protocol as p  # noqa: E402
from tools.link.device import DeviceLink  # noqa: E402
from tools.models.flash_models import flash_pack  # noqa: E402
from tools.models.manifest import load_row  # noqa: E402
from tools.models.pack_models import build_pack  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "build" / "deploy" / "reference.json"
# Pre-load free heap may differ by a few hundred bytes between rows (file table, strings)
HEAP_TOLERANCE = 1024
BOOT_TIMEOUT_S = 40.0


def wait_for_board(port: str | None) -> DeviceLink:
    """The board resets after flashing and spends ~6 s in plain-text boot (calibration window)."""
    deadline = time.monotonic() + BOOT_TIMEOUT_S
    last_error: Exception | None = None
    time.sleep(3.0)
    while time.monotonic() < deadline:
        try:
            device = DeviceLink(port, on_log=None, timeout=2.0)
        except Exception as e:        # port not back yet after the reset
            last_error = e
            time.sleep(1.0)
            continue
        try:
            device.hello()
            return device
        except Exception as e:        # link not started yet
            last_error = e
            device.close()
            time.sleep(1.0)
    raise SystemExit(f"Board didn't answer within {BOOT_TIMEOUT_S:.0f} s after the reset ({last_error})")


def check_address(placement: int, address: int) -> bool:
    if placement == p.Placement.INTERNAL:
        return 0x3FC80000 <= address < 0x3FD00000
    if placement == p.Placement.PSRAM:
        return 0x3C000000 <= address < 0x3E000000
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("row", help="row package folder, e.g. models/B0")
    parser.add_argument("--port")
    parser.add_argument("--new-reference", action="store_true",
                        help="replace this firmware's reference heap with this deploy's")
    args = parser.parse_args()

    # 1-2. Check and pack
    row = load_row(Path(args.row))
    files = row.pack_files()
    image = build_pack(files)
    pack = ROOT / "build" / "deploy" / f"{row.row}.bin"
    pack.parent.mkdir(parents=True, exist_ok=True)
    pack.write_bytes(image)
    expected = {f.name: zlib.crc32(f.data) & 0xFFFFFFFF for f in files}
    print(f"Row {row.row}: {row.backend}/{row.head}, {len(row.files)} model file(s), pack {len(image)} bytes")

    # 3. Erase + write
    if flash_pack(pack, args.port, erase_first=True) != 0:
        raise SystemExit("Flashing failed")

    # 4. Boot
    failures: list[str] = []
    with wait_for_board(args.port) as device:
        hello = device.hello()
        store = device.list_store()
        info = device.model_status()

    # 5. Verify
    if hello.protocol != p.PROTOCOL_VERSION:
        failures.append(f"protocol {hello.protocol}, expected {p.PROTOCOL_VERSION}: flash the current firmware")
    on_device = {e["name"]: e["crc32"] for e in store}
    if on_device != expected:
        failures.append(f"pack on the device {on_device} differs from what was written {expected}")
    if hello.active_model != row.row or not info.ok or info.id != row.row:
        failures.append(f"booted row '{info.id or hello.active_model}' (ok={info.ok}), expected '{row.row}'")
    if (info.input_width, info.input_height) != row.input:
        failures.append(f"input {info.input_width}x{info.input_height}, manifest says {row.input[0]}x{row.input[1]}")
    if not check_address(info.weights_placement, info.weights_address):
        failures.append(f"weights at 0x{info.weights_address:08x} don't match placement {info.weights_placement}")

    refs = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}
    ref = refs.get(hello.firmware_sha)
    if ref is None or args.new_reference:
        ref = {"free_internal_before": info.free_internal_before, "free_psram_before": info.free_psram_before,
               "set_by_row": row.row, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        refs[hello.firmware_sha] = ref
        REFERENCE.write_text(json.dumps(refs, indent=2))
        print(f"New heap reference for firmware {hello.firmware_sha}: internal {info.free_internal_before} B, "
              f"PSRAM {info.free_psram_before} B")
    d_int = info.free_internal_before - ref["free_internal_before"]
    d_ps = info.free_psram_before - ref["free_psram_before"]
    if abs(d_int) > HEAP_TOLERANCE or abs(d_ps) > HEAP_TOLERANCE:
        failures.append(f"free heap before loading differs from the reference by internal {d_int:+} B, "
                        f"PSRAM {d_ps:+} B (limit ±{HEAP_TOLERANCE})")

    # 6. Record
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "row": row.row,
        "ok": not failures,
        "failures": failures,
        "firmware": {"build": hello.firmware, "sha": hello.firmware_sha, "protocol": hello.protocol},
        "pack": {"file": str(pack.relative_to(ROOT)), "bytes": len(image), "sha256": hashlib.sha256(image).hexdigest(),
                 "crc32": expected},
        "files_sha256": row.file_hashes(),
        "manifest": json.loads((row.folder / "manifest.json").read_text(encoding="utf-8")),
        "load": {
            "load_ms": round(info.load_us / 1000, 2),
            "weights_bytes": info.model_bytes,
            "weights_placement": p.Placement(info.weights_placement).name.lower()
            if info.weights_placement in (0, 1, 2) else info.weights_placement,
            "weights_address": f"0x{info.weights_address:08x}",
            "internal_working_budget": info.internal_working_budget,
            "heap_taken": {"internal": info.internal_bytes, "psram": info.psram_bytes},
            "free_before": {"internal": info.free_internal_before, "psram": info.free_psram_before},
            "min_free_during_load": {"internal": info.min_free_internal, "psram": info.min_free_psram},
            "free_before_vs_reference": {"internal": d_int, "psram": d_ps},
        },
    }
    out = ROOT / "results" / "deploy" / f"{time.strftime('%Y%m%d-%H%M%S')}_{row.row}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2))

    load = record["load"]
    print(f"Loaded {row.row} in {load['load_ms']} ms: weights {load['weights_bytes']} B in "
          f"{load['weights_placement']} at {load['weights_address']}, internal working budget "
          f"{load['internal_working_budget']} B, heap taken internal {info.internal_bytes:+} B / "
          f"PSRAM {info.psram_bytes:+} B")
    print(f"Wrote {out.relative_to(ROOT)}")
    if failures:
        raise SystemExit("DEPLOY FAILED:\n  " + "\n  ".join(failures))
    print("DEPLOY OK")


if __name__ == "__main__":
    main()
