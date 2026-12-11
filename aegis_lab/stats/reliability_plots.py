"""
Calibration Reliability Diagram Generator (pure SVG, zero Matplotlib/GUI requirement).
Renders real empirical bin accuracy vs mean predicted confidence with official VISHVION/Aegis colors.
"""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Dict, Optional


def render_reliability_svg(
    calibration_summary: Dict[str, Any],
    *,
    title: str = "Aegis Calibration Reliability Diagram",
    out_path: Optional[str | Path] = None,
) -> str:
    """Generate an accessible SVG reliability diagram from compute_calibration_metrics output."""
    bins = calibration_summary.get("reliability_bins") or []
    ece = float(calibration_summary.get("ece", 0.0))
    mce = float(calibration_summary.get("mce", 0.0))
    brier = float(calibration_summary.get("brier_score", 0.0))
    auroc = calibration_summary.get("auroc")
    n = int(calibration_summary.get("n", 0))

    width, height = 640, 420
    pad_l, pad_r, pad_t, pad_b = 70, 30, 56, 72
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def _x(val: float) -> float:
        return pad_l + max(0.0, min(1.0, val)) * plot_w

    def _y(val: float) -> float:
        return pad_t + (1.0 - max(0.0, min(1.0, val))) * plot_h

    grid_lines: list[str] = []
    for step in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = _x(step)
        gy = _y(step)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" stroke="#262626" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<line x1="{gx:.1f}" y1="{pad_t}" x2="{gx:.1f}" y2="{pad_t + plot_h}" stroke="#262626" stroke-width="1"/>'
        )
        grid_lines.append(
            f'<text x="{pad_l - 10}" y="{gy + 4:.1f}" fill="#929292" font-size="11" text-anchor="end">{step:.2f}</text>'
        )
        grid_lines.append(
            f'<text x="{gx:.1f}" y="{pad_t + plot_h + 18}" fill="#929292" font-size="11" text-anchor="middle">{step:.2f}</text>'
        )

    bar_elems: list[str] = []
    num_bins = max(1, len(bins))
    bar_w = (plot_w / num_bins) * 0.72
    for idx, b in enumerate(bins):
        count = int(b.get("count", 0))
        lo = float(b.get("bin_lower", idx / num_bins))
        hi = float(b.get("bin_upper", (idx + 1) / num_bins))
        center_x = _x((lo + hi) / 2.0)
        if count <= 0 or b.get("empirical_accuracy") is None:
            continue
        acc = float(b["empirical_accuracy"])
        conf = float(b["avg_confidence"])
        bx = center_x - bar_w / 2.0
        by = _y(acc)
        bh = (pad_t + plot_h) - by
        bar_elems.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(1.0, bh):.1f}" '
            f'fill="#FF6A00" fill-opacity="0.72" stroke="#FF7A1A" stroke-width="1"/>'
        )
        cx = _x(conf)
        cy = _y(acc)
        bar_elems.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="#F5F5F5" stroke="#FF6A00" stroke-width="1.5"/>')
        bar_elems.append(
            f'<text x="{center_x:.1f}" y="{max(pad_t + 12, by - 5):.1f}" fill="#C9CDD2" font-size="10" text-anchor="middle">n={count}</text>'
        )

    auroc_str = f"{auroc:.4f}" if auroc is not None else "N/A (single class)"
    footer = f"n={n}  |  ECE={ece:.4f}  |  MCE={mce:.4f}  |  Brier={brier:.4f}  |  AUROC={auroc_str}"

    svg = "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="background:#050505;font-family:Inter,system-ui,sans-serif;">',
            f'  <rect x="0" y="0" width="{width}" height="{height}" fill="#050505"/>',
            f'  <rect x="8" y="8" width="{width - 16}" height="{height - 16}" rx="10" fill="#0B0B0C" stroke="#262626"/>',
            f'  <text x="{pad_l}" y="34" fill="#F5F5F5" font-size="15" font-weight="600">{escape(title)}</text>',
            *("  " + g for g in grid_lines),
            f'  <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t}" stroke="#C9CDD2" stroke-dasharray="5,4" stroke-width="1.5"/>',
            *("  " + b for b in bar_elems),
            f'  <rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#3A3A3D" stroke-width="1"/>',
            f'  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 26}" fill="#C9CDD2" font-size="11" text-anchor="middle">Mean Predicted Confidence  (dashed = ideal calibration)</text>',
            f'  <text x="{pad_l}" y="{height - 10}" fill="#929292" font-size="11">{escape(footer)}</text>',
            "</svg>",
        ]
    )

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg, encoding="utf-8")
    return svg
