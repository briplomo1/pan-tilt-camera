"""Comparison figures for the project page (docs/index.html) from the result files.

    python tools/report/figures.py            # collect results, redraw every figure in the page

Reads, newest run first:
  results/aws/<run>/float_<row>.json        float references (training jobs)
  results/aws/<run>/quantize_<row>.json     quantized rows (PC simulation of the device, bit-exact)
  results/*_lat_<row>.summary.json          detection time and memory on the ESP32-S3 (run_bench.py --tag lat)
  results/*_a_test_<row>*.score.json        on-board A-test accuracy (stock rows, which have no PC simulation)

Writes docs/assets/results.json (every number drawn, with its source file), docs/assets/<figure>.svg, and the same
SVG inline in docs/index.html between <!-- fig:<name> --> and <!-- /fig:<name> --> (inline so the hover titles
work). Rows without a number yet are drawn as "pending". Colours: the three trained models take the first three
slots of the dataviz reference palette (validated all-pairs, light surface); the stock Espressif models are a
neutral reference grey with their own marker shape and direct labels.
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "index.html"
ASSETS = ROOT / "docs" / "assets"

INK, MUTED, GRID, SURFACE = "#1b1f24", "#5b6470", "#e3e6ea", "#ffffff"
FONT = '-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif'

# Parameter counts of the trained float models (counted from our checkpoints; ESPDet-Pico from its ONNX export with
# batch-norm folded). Float32 size = 4 bytes per parameter.
FLOAT_PARAMS = {"S-F": 596_790, "Y-F": 441_606, "P-F": 353_859}

MODELS = [
    {"name": "SCRFD-0.5GF", "colour": "#257de0", "rows": [
        ("S-F", "32-bit float (PC reference)", "float"),
        ("S-PC", "Post-training quantization, per-channel", "ptq-pc"),
        ("S-PT", "Post-training quantization, per-tensor", "ptq-pt"),
        ("S-QC", "Quantization-aware training, per-channel", "qat-pc"),
        ("S-QT", "Quantization-aware training, per-tensor", "qat-pt")]},
    {"name": "YOLOv5n-0.5-face", "colour": "#f47230", "rows": [
        ("Y-F", "32-bit float (PC reference)", "float"),
        ("Y-PC", "Post-training quantization, per-channel", "ptq-pc"),
        ("Y-QC", "Quantization-aware training, per-channel", "qat-pc")]},
    {"name": "ESPDet-Pico (trained by us)", "colour": "#00b894", "rows": [
        ("P-F", "32-bit float (PC reference)", "float"),
        ("P-PTQ", "Post-training quantization, power-of-two (Espressif)", "ptq-pt"),
        ("P-TQT", "Trained quantization thresholds, power-of-two (Espressif)", "qat-pt")]},
    {"name": "Espressif stock models (no training)", "colour": "#5f6670", "stock": True, "rows": [
        ("B0", "Stock two-stage detector (baseline)", "stock"),
        ("P-stock", "Stock ESPDet-Pico, 224×224", "stock")]},
]
TARGET_MS = 1000 / 15
# Rig labels (recordings/rig/<label>) for the rows shown in the tracking figure
RIG_ROWS = {"B0": "B0", "P-stock": "P-stock", "P-TQT": "P-TQT", "S-QC": "S-QC", "Y-PC": "Y-PC-settle"}          # the 15 frames-per-second goal


# ----------------------------------------------------------------------------------------------- data

def newest(pattern: str) -> str | None:
    files = sorted(glob.glob(str(ROOT / pattern)), key=os.path.getmtime)
    return files[-1] if files else None


def rel(path: str | None) -> str | None:
    return Path(path).relative_to(ROOT).as_posix() if path else None


def accuracy(summary: dict) -> dict:
    op = summary.get("operating_point", {})
    return {"ap50": summary["ap50"], "ap50_ci": summary.get("ap50_ci"), "ap50_95": summary.get("ap50_95"),
            "recall": op.get("recall"), "fp_per_no_face_frame": op.get("fp_per_negative_frame"),
            "recall_by_size": op.get("recall_by_size")}


def collect() -> dict:
    rows: dict[str, dict] = {}
    for model in MODELS:
        for key, method, kind in model["rows"]:
            r = {"model": model["name"], "method": method, "kind": kind, "sources": []}
            if kind == "float":
                src = newest(f"results/aws/*/float_{key}.json")
                if src:
                    rep = json.loads(Path(src).read_text())
                    r.update(accuracy(rep["a_test"]))
                    r["a_val_op_ap50"] = rep["a_val_op"]["ap50"]
                    r["bytes"] = 4 * FLOAT_PARAMS[key]
                    r["sources"].append(rel(src))
            elif kind != "stock":
                src = newest(f"results/aws/*/quantize_{key}.json")
                if src:
                    rep = json.loads(Path(src).read_text())
                    r.update(accuracy(rep["sim_int8"]["a_test"]))
                    r["a_val_op_ap50"] = rep["sim_int8"]["a_val_op"]["ap50"]
                    r["bytes"] = rep.get("tflite", {}).get("bytes") or rep.get("espdl_bytes")
                    r["sources"].append(rel(src))
            else:
                src = newest(f"results/*_a_test_{key}*.score.json")
                if src:
                    r.update(accuracy(json.loads(Path(src).read_text())))
                    r["sources"].append(rel(src))
            lat = newest(f"results/*_lat_{key}.summary.json")
            if lat:
                s = json.loads(Path(lat).read_text())
                r["detect_ms"] = s["detect_total"]["median_ms"]
                r["detect_p95_ms"] = s["detect_total"]["p95_ms"]
                r["min_free_internal"] = s.get("min_free_internal")
                r.setdefault("bytes", s["model"].get("model_bytes"))
                if kind == "stock":
                    r["bytes"] = s["model"].get("model_bytes")
                r["sources"].append(rel(lat))
            trk = newest(f"results/*_track_{key}.json")
            if trk:
                r["loop_fps"] = json.loads(Path(trk).read_text()).get("loop_fps")
                r["sources"].append(rel(trk))
            rows[key] = r
    rig = ROOT / "results/rig/summary.json"
    if rig.exists():
        models = json.loads(rig.read_text())["models"]
        for key, label in RIG_ROWS.items():
            m = models.get(label)
            if m and key in rows:
                fast = (m["segments"].get("sine-x-fast") or {}).get("rms_error_deg")
                rows[key]["rig_fast_rms"] = fast["mean"] if fast else None
                rows[key]["rig_on_target"] = (m["overall"].get("time_on_target") or {}).get("mean")
                rows[key]["rig_held"] = (m.get("held_fraction") or {}).get("mean")
                rows[key]["sources"].append(rel(str(rig)))
    return rows


# ----------------------------------------------------------------------------------------------- svg helpers

def esc(s) -> str:
    return html.escape(str(s), quote=True)


def text(x, y, s, size=13, fill=INK, anchor="start", weight="normal", extra="") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{esc(s)}</text>')


def hbar(x0, x1, y, h, colour, fill=True) -> str:
    """Horizontal bar from the baseline x0 to x1, rounded (4 px) at the data end only."""
    r = min(4, abs(x1 - x0))
    top, bot = y - h / 2, y + h / 2
    if x1 >= x0:
        d = f"M{x0:.1f},{top:.1f} H{x1 - r:.1f} Q{x1:.1f},{top:.1f} {x1:.1f},{top + r:.1f} V{bot - r:.1f} " \
            f"Q{x1:.1f},{bot:.1f} {x1 - r:.1f},{bot:.1f} H{x0:.1f} Z"
    else:
        d = f"M{x0:.1f},{top:.1f} H{x1 + r:.1f} Q{x1:.1f},{top:.1f} {x1:.1f},{top + r:.1f} V{bot - r:.1f} " \
            f"Q{x1:.1f},{bot:.1f} {x1 + r:.1f},{bot:.1f} H{x0:.1f} Z"
    style = f'fill="{colour}"' if fill else f'fill="{SURFACE}" stroke="{colour}" stroke-width="2"'
    return f'<path d="{d}" {style}/>'


def marker(x, y, shape, colour, hollow=False, size=5.5) -> str:
    fill = SURFACE if hollow else colour
    ring = f'stroke="{SURFACE}" stroke-width="2"' if not hollow else f'stroke="{colour}" stroke-width="2"'
    if shape == "square":
        s = size * 0.9
        return f'<rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s:.1f}" height="{2 * s:.1f}" rx="1.5" fill="{fill}" {ring}/>'
    if shape == "diamond":
        s = size * 1.25
        return f'<path d="M{x:.1f},{y - s:.1f} L{x + s:.1f},{y:.1f} L{x:.1f},{y + s:.1f} L{x - s:.1f},{y:.1f} Z" fill="{fill}" {ring}/>'
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size:.1f}" fill="{fill}" {ring}/>'


def svg(width, height, body, title, desc) -> str:
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-labelledby="t d" '
            f'style="max-width:{width}px;min-width:640px;height:auto;font-family:{esc(FONT)};display:block">'
            f'<title>{esc(title)}</title><desc>{esc(desc)}</desc>'
            f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>{body}</svg>')


def ticks(lo, hi, n=5):
    step = (hi - lo) / n
    mag = 10 ** int(f"{step:e}".split("e")[1])
    step = min((m * mag for m in (1, 2, 5, 10) if m * mag >= step), default=step)
    t, out = (lo // step) * step, []
    while t <= hi + 1e-9:
        if t >= lo - 1e-9:
            out.append(round(t, 10))
        t += step
    return out


def fmt(v, digits):
    return f"{v:.{digits}f}"


# ----------------------------------------------------------------------------------------------- figures

LABEL_W, ROW_H, GROUP_H, TOP, PAD_R = 330, 24, 26, 46, 70


def row_layout(rows: dict, keys_filter=None):
    """[(kind, y, model, key)] for group headers and rows, plus the total height."""
    items, y = [], TOP
    for model in MODELS:
        keys = [k for k, _, kind in model["rows"] if keys_filter is None or keys_filter(k, kind)]
        if not keys:
            continue
        y += GROUP_H
        items.append(("group", y - 8, model, None))
        for k in keys:
            y += ROW_H
            items.append(("row", y - ROW_H / 2, model, k))
        y += 6
    return items, y + 34


def row_chart(name, rows, title, desc, axis_label, value, lo, hi, digits, *, interval=None, bars=False,
              zero=None, refs=(), keys_filter=None, label_value=None, panels=None, missing="pending") -> str:
    """One or more panels side by side, one line per model x method. value(row) -> number or None."""
    panels = panels or [(axis_label, value, lo, hi, interval)]
    width = LABEL_W + 290 * len(panels) + PAD_R
    items, height = row_layout(rows, keys_filter)
    body = [text(0, 20, title, 15, INK, weight="600")]
    pw = (width - LABEL_W - PAD_R) / len(panels)
    for p, (plabel, pval, plo, phi, pint, *plab) in enumerate(panels):
        plab = plab[0] if plab else label_value
        x0 = LABEL_W + p * pw + (34 if p else 0)
        x1 = x0 + pw - (58 if p < len(panels) - 1 else 24)
        sx = lambda v: x0 + (v - plo) / (phi - plo) * (x1 - x0)  # noqa: E731
        for t in ticks(plo, phi):
            body.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{TOP}" y2="{height - 30}" stroke="{GRID}"/>')
            body.append(text(sx(t), height - 14, fmt(t, digits if abs(phi - plo) < 5 else 0), 11, MUTED, "middle"))
        body.append(text((x0 + x1) / 2, TOP - 8, plabel, 12, MUTED, "middle", "600"))
        if zero is not None and plo < zero < phi:
            body.append(f'<line x1="{sx(zero):.1f}" x2="{sx(zero):.1f}" y1="{TOP}" y2="{height - 30}" stroke="{MUTED}"/>')
        for rv, rlabel in refs if p == 0 else ():
            if plo < rv < phi:
                body.append(f'<line x1="{sx(rv):.1f}" x2="{sx(rv):.1f}" y1="{TOP}" y2="{height - 30}" '
                            f'stroke="{INK}" stroke-dasharray="4 3"/>')
                body.append(text(sx(rv) + 4, TOP + 10, rlabel, 11, INK))
        for kind, y, model, key in items:
            if kind == "group":
                if p == 0:
                    body.append(text(0, y, model["name"], 13, INK, weight="700"))
                continue
            r, colour = rows[key], model["colour"]
            v = pval(r)
            method = r["method"]
            if p == 0:
                body.append(text(12, y + 4, method, 12.5, INK if v is not None else MUTED))
            if v is None:
                body.append(text(x0 + 4, y + 4, missing, 11.5, MUTED, extra='font-style="italic"'))
                continue
            vc = min(max(v, plo), phi)
            tip = f"{model['name']}, {method}: {fmt(v, digits)}"
            g = []
            if bars:
                base = zero if zero is not None else plo
                g.append(hbar(sx(base), sx(vc), y, 12, colour, fill=r["kind"] != "float"))
                lx, anchor = (sx(vc) + 6, "start") if v >= base else (sx(vc) - 6, "end")
                g.append(text(lx, y + 4, plab(r) if plab else fmt(v, digits), 11.5, INK, anchor))
            else:
                ci = pint(r) if pint else None
                if ci:
                    tip += f" (95% interval {fmt(ci[0], digits)} to {fmt(ci[1], digits)})"
                    g.append(f'<line x1="{sx(max(ci[0], plo)):.1f}" x2="{sx(min(ci[1], phi)):.1f}" y1="{y:.1f}" '
                             f'y2="{y:.1f}" stroke="{colour}" stroke-width="2" stroke-linecap="round" opacity=".55"/>')
                shape = "diamond" if model.get("stock") else "circle"
                g.append(marker(sx(vc), y, shape, colour, hollow=r["kind"] == "float"))
            body.append(f'<g><title>{esc(tip)}</title>'
                        f'<rect x="{x0 - 6:.1f}" y="{y - ROW_H / 2:.1f}" width="{x1 - x0 + 12:.1f}" height="{ROW_H}" '
                        f'fill="transparent"/>{"".join(g)}</g>')
    return svg(width, height, "".join(body), title, desc)


def scatter(rows, title, desc) -> str:
    pts = [(k, r) for k, r in rows.items() if r.get("detect_ms") and r.get("ap50") is not None]
    width, height, L, R, T, B = 900, 430, 70, 230, 48, 56
    body = [text(0, 20, title, 15, INK, weight="600")]
    if not pts:
        return svg(width, 120, body[0] + text(0, 60, "pending: no row has both accuracy and board time yet", 13, MUTED),
                   title, desc)
    xs = [r["detect_ms"] for _, r in pts] + [TARGET_MS]
    ys = [r["ap50"] for _, r in pts]
    xlo, xhi = 0, max(xs) * 1.4
    ylo, yhi = min(ys) - 0.03, min(1.0, max(ys) + 0.03)
    sx = lambda v: L + (v - xlo) / (xhi - xlo) * (width - L - R)  # noqa: E731
    sy = lambda v: height - B - (v - ylo) / (yhi - ylo) * (height - T - B)  # noqa: E731
    for t in ticks(xlo, xhi):
        body.append(f'<line x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{T}" y2="{height - B}" stroke="{GRID}"/>')
        body.append(text(sx(t), height - B + 18, fmt(t, 0), 11, MUTED, "middle"))
    for t in ticks(ylo, yhi, 4):
        body.append(f'<line x1="{L}" x2="{width - R}" y1="{sy(t):.1f}" y2="{sy(t):.1f}" stroke="{GRID}"/>')
        body.append(text(L - 8, sy(t) + 4, fmt(t, 2), 11, MUTED, "end"))
    body.append(text((L + width - R) / 2, height - 12, "Detection time per frame on the ESP32-S3, median (ms) — lower is better",
                     12, MUTED, "middle", "600"))
    body.append(text(16, (T + height - B) / 2, "Test-set AP50 — higher is better", 12, MUTED, "middle", "600",
                     f'transform="rotate(-90 16 {(T + height - B) / 2:.1f})"'))
    body.append(f'<line x1="{sx(TARGET_MS):.1f}" x2="{sx(TARGET_MS):.1f}" y1="{T}" y2="{height - B}" stroke="{INK}" '
                f'stroke-dasharray="4 3"/>')
    body.append(text(sx(TARGET_MS) + 4, (T + height - B) / 2, "15 frames per second", 11, INK))
    clusters: dict[str, list] = {}
    for key, r in pts:
        model = next(m for m in MODELS if m["name"] == r["model"])
        shape = "diamond" if model.get("stock") else ("square" if r["kind"].startswith("qat") else "circle")
        hollow = r["kind"].endswith("-pt")
        tip = f"{r['model']}, {r['method']}: AP50 {r['ap50']:.3f}, {r['detect_ms']:.1f} ms"
        body.append(f'<g><title>{esc(tip)}</title><circle cx="{sx(r["detect_ms"]):.1f}" cy="{sy(r["ap50"]):.1f}" r="12" '
                    f'fill="transparent"/>{marker(sx(r["detect_ms"]), sy(r["ap50"]), shape, model["colour"], hollow)}</g>')
        clusters.setdefault(r["model"], []).append((sx(r["detect_ms"]), sy(r["ap50"]), key))
    for name, ps in clusters.items():   # one direct label per model, beside its cluster
        x = max(p[0] for p in ps) + 12
        y = sum(p[1] for p in ps) / len(ps) + 4
        label = name if len(ps) == 1 or name.startswith("Espressif") else f"{name} ({len(ps)} methods)"
        if name.startswith("Espressif"):
            for px, py, key in ps:
                body.append(text(px + 12, py + 4, rows[key]["method"], 11.5, INK))
        else:
            body.append(text(x, y, label, 12, INK, weight="600"))
    lx, ly = width - R + 24, T + 6
    legend = [("circle", False, "Post-training, per-channel"), ("circle", True, "Post-training, per-tensor"),
              ("square", False, "Training-based, per-channel"), ("square", True, "Training-based, per-tensor"),
              ("diamond", False, "Espressif stock model")]
    body.append(text(lx, ly, "Marker = method", 12, INK, weight="600"))
    for i, (shape, hollow, label) in enumerate(legend):
        yy = ly + 22 + i * 22
        body.append(marker(lx + 7, yy - 4, shape, MUTED, hollow) + text(lx + 22, yy, label, 11.5, INK))
    yy = ly + 22 + len(legend) * 22 + 14
    body.append(text(lx, yy, "Colour = model", 12, INK, weight="600"))
    for i, m in enumerate(MODELS[:3]):
        y2 = yy + 22 + i * 22
        body.append(marker(lx + 7, y2 - 4, "circle", m["colour"]) + text(lx + 22, y2, m["name"], 11.5, INK))
    return svg(width, height, "".join(body), title, desc)


def figures(rows: dict) -> dict[str, str]:
    figs = {}
    ap_vals = [r["ap50"] for r in rows.values() if r.get("ap50") is not None]
    ci_lo = min([r["ap50_ci"][0] for r in rows.values() if r.get("ap50_ci")] + ap_vals)
    figs["accuracy"] = row_chart(
        "accuracy", rows, "Accuracy on the test set: every model and quantization method",
        "Dot = test-set AP50; line = 95% confidence interval; hollow dot = 32-bit float reference on the PC.",
        "", None, 0, 1, 3,
        panels=[("AP50 (box overlap ≥ 50%) with 95% interval", lambda r: r.get("ap50"), round(ci_lo - 0.02, 2), 0.90,
                 lambda r: r.get("ap50_ci")),
                ("AP50:95 (box overlap 50–95%)", lambda r: r.get("ap50_95"), 0.35, 0.50, None)])

    def delta(metric):
        def f(r):
            if r["kind"] in ("float", "stock") or r.get(metric) is None:
                return None
            ref = rows[{"SCRFD-0.5GF": "S-F", "YOLOv5n-0.5-face": "Y-F"}.get(r["model"], "P-F")].get(metric)
            return None if ref is None else (r[metric] - ref) * 100
        return f
    changes = [abs(f(r)) for f in (delta("ap50"), delta("ap50_95")) for r in rows.values() if f(r) is not None]
    lim = max([3.0] + [int(c) + 2 for c in changes])
    figs["quant_change"] = row_chart(
        "quant_change", rows, "What 8-bit quantization changes, against each model's own 32-bit float version",
        "Bars: change in AP points (×100) from the float model. Right of zero = the 8-bit model scored higher.",
        "", None, 0, 1, 1, bars=True, zero=0.0,
        keys_filter=lambda k, kind: kind not in ("float", "stock"),
        label_value=None,
        panels=[("Change in test-set AP50 (points)", delta("ap50"), -lim, lim, None),
                ("Change in test-set AP50:95 (points)", delta("ap50_95"), -lim, lim, None)])

    def kb(r):
        return r["bytes"] / 1000 if r.get("bytes") else None

    def size_label(r):
        ref = rows.get({"SCRFD-0.5GF": "S-F", "YOLOv5n-0.5-face": "Y-F"}.get(r["model"], "P-F"), {})
        s = f"{r['bytes'] / 1000:,.0f} KB"
        if r["kind"] not in ("float", "stock") and ref.get("bytes"):
            s += f" ({(r['bytes'] / ref['bytes'] - 1) * 100:+.0f}% vs float)"
        return s
    figs["size"] = row_chart(
        "size", rows, "Model file size: 32-bit float against 8-bit",
        "Outlined bar = 32-bit float size (parameters × 4 bytes); filled bar = the 8-bit file deployed to the board.",
        "", None, 0, 1, 0, bars=True, label_value=size_label,
        panels=[("File size (KB)", kb, 0, 2600, None)])

    def ms(r):
        return r.get("detect_ms")
    refs = [(TARGET_MS, "15 frames per second")]
    figs["latency"] = row_chart(
        "latency", rows, "Detection time per frame on the ESP32-S3",
        "Left: median detection time, camera and servos idle; dashed line = the 15 frames-per-second goal. Right: the "
        "tracker's loop rate on the gimbal with the camera running; the camera caps it at 17.7 fps.",
        "", None, 0, 1, 1, bars=True, refs=refs, keys_filter=lambda k, kind: kind != "float",
        panels=[("Median detection time (ms)", ms, 0, max([66.7] + [r.get("detect_ms") or 0 for r in rows.values()]) * 1.3,
                 None, lambda r: f"{r['detect_ms']:.1f} ms"),
                ("Tracking loop on the gimbal (fps)", lambda r: r.get("loop_fps"), 0, 22, None,
                 lambda r: f"{r['loop_fps']:.1f} fps")], missing="not measured")

    figs["rig"] = row_chart(
        "rig", rows, "Tracking on the gimbal (demonstrations, 1–3 trials per model)",
        "Left: pointing error on the fastest sweep (40 deg/s); lower is better. Right: share of the time within 3 deg of "
        "the face while held; higher is better. YOLOv5n-0.5-face ran with its settle-gate controller.",
        "", None, 0, 1, 1, bars=True, keys_filter=lambda k, kind: k in RIG_ROWS,
        panels=[("Fast sweep, RMS pointing error (°)", lambda r: r.get("rig_fast_rms"), 0, 16, None,
                 lambda r: f"{r['rig_fast_rms']:.1f}°"),
                ("Time within 3° (%)", lambda r: None if r.get("rig_on_target") is None else 100 * r["rig_on_target"],
                 0, 100, None, lambda r: f"{100 * r['rig_on_target']:.0f} %")], missing="lost before this sweep")

    figs["tradeoff"] = scatter(rows, "Accuracy against speed on the board",
                               "Each marker is one model and quantization method; up and to the left is better.")

    def size_recall(bucket):
        return lambda r: (r.get("recall_by_size") or {}).get(bucket)
    figs["recall_size"] = row_chart(
        "recall_size", rows, "Share of faces found, by face size (test set, at the operating threshold)",
        "Small faces are under 24 px tall in the 320×240 camera frame, medium 24–64 px, large over 64 px.", "", None,
        0, 1, 2, panels=[("Small faces (131)", size_recall("S"), 0.2, 1.0, None),
                         ("Medium faces (313)", size_recall("M"), 0.2, 1.0, None),
                         ("Large faces (131)", size_recall("L"), 0.2, 1.0, None)])
    return figs


# ----------------------------------------------------------------------------------------------- page

def inject(page: str, name: str, content: str) -> str:
    pat = re.compile(rf"(<!-- fig:{name} -->)(.*?)(<!-- /fig:{name} -->)", re.S)
    if not pat.search(page):  # not every figure is shown on the page; its SVG is still written to docs/assets
        print(f"  {name}: not on the page (no <!-- fig:{name} --> markers), written to docs/assets only")
        return page
    return pat.sub(lambda m: m.group(1) + "\n" + content + "\n" + m.group(3), page)


def main() -> None:
    rows = collect()
    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    page = PAGE.read_text(encoding="utf-8")
    for name, content in figures(rows).items():
        (ASSETS / f"{name}.svg").write_text('<?xml version="1.0" encoding="utf-8"?>\n'
                                            + content.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1),
                                            encoding="utf-8", newline="\n")
        page = inject(page, name, content)
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    done = sum(1 for r in rows.values() if r.get("ap50") is not None)
    timed = sum(1 for r in rows.values() if r.get("detect_ms"))
    print(f"{len(rows)} rows: {done} with accuracy, {timed} with board time; figures written")


if __name__ == "__main__":
    main()
