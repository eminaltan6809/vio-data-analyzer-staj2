"""
Self-contained Interactive HTML Engineering Report Generator for VIO Data Analyzer.

Produces a single portable ``.html`` file embedding:
- Dataset KPI summary (sampling rate, jitter, gaps, duration, gravity norm)
- Multi-Packet Latest-Value Field Grid & Packet Grid Logger snapshots
- Allan Variance / Kalibr noise density parameters
- Spectral PSD dominant peaks & recommended Butterworth cutoff
- Attitude ESKF & Strapdown Dead-Reckoning drift summary
- Base64-embedded PNG diagnostic figures
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Iterable


def _encode_image_base64(image_path: Path) -> str:
    data = image_path.read_bytes()
    return base64.b64encode(data).decode("ascii")


def generate_html_report(
    output_path: str | Path,
    dataset_name: str,
    summary_kpis: dict[str, str],
    kalibr_params: dict[str, float],
    recommended_cutoff_hz: float,
    watch_grid_html: str,
    grid_logger_html: str,
    plot_paths: Iterable[Path],
    extra_notes: list[str] | None = None,
) -> Path:
    """Generate a self-contained HTML engineering report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    kpi_cards = "\n".join(
        f'<div class="kpi"><div class="kpi-label">{html.escape(k)}</div>'
        f'<div class="kpi-val">{html.escape(v)}</div></div>'
        for k, v in summary_kpis.items()
    )

    kalibr_rows = "\n".join(
        f"<tr><td><code>{html.escape(k)}</code></td><td>{v:.6e}</td></tr>"
        for k, v in kalibr_params.items()
    )

    notes_html = ""
    if extra_notes:
        items = "".join(f"<li>{html.escape(n)}</li>" for n in extra_notes)
        notes_html = f'<section class="card"><h2>Engineering Diagnostics</h2><ul>{items}</ul></section>'

    plots_html_parts: list[str] = []
    for p in plot_paths:
        if p.exists() and p.suffix.lower() == ".png":
            b64 = _encode_image_base64(p)
            plots_html_parts.append(
                f'<div class="plot-box"><h3>{html.escape(p.name)}</h3>'
                f'<img src="data:image/png;base64,{b64}" alt="{html.escape(p.name)}"/></div>'
            )
    plots_html = "\n".join(plots_html_parts)

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>VIO Data Analyzer Report — {html.escape(dataset_name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  header {{ background: #1e293b; padding: 20px 32px; border-bottom: 1px solid #334155; }}
  header h1 {{ margin: 0; font-size: 22px; color: #38bdf8; }}
  header p {{ margin: 6px 0 0; color: #94a3b8; font-size: 14px; }}
  main {{ max-width: 1200px; margin: 24px auto; padding: 0 20px 40px; display: grid; gap: 20px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }}
  .kpi-label {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; color: #f8fafc; margin-top: 6px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 18px; overflow-x: auto; }}
  .card h2 {{ margin-top: 0; font-size: 17px; color: #7dd3fc; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; color: #38bdf8; }}
  .plots-grid {{ display: grid; grid-template-columns: 1fr; gap: 18px; }}
  .plot-box {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }}
  .plot-box h3 {{ margin: 0 0 10px; font-size: 14px; color: #cbd5e1; }}
  .plot-box img {{ width: 100%; height: auto; border-radius: 4px; background: #ffffff; }}
</style>
</head>
<body>
<header>
  <h1>VIO Data Analyzer — Engineering Report</h1>
  <p>Dataset: <code>{html.escape(dataset_name)}</code> | Recommended Butterworth Cutoff: <code>{recommended_cutoff_hz:.2f} Hz</code></p>
</header>
<main>
  <div class="kpi-grid">{kpi_cards}</div>
  {notes_html}
  <section class="card">
    <h2>Multi-Packet Latest-Value Field Grid (N-Row Watch Table)</h2>
    {watch_grid_html}
  </section>
  <section class="card">
    <h2>Packet Grid Logger (Append-Mode Multi-Field Snapshot)</h2>
    {grid_logger_html}
  </section>
  <section class="card">
    <h2>Allan Deviation &amp; Kalibr / OpenVINS Noise Parameters</h2>
    <table><thead><tr><th>Parameter</th><th>Estimated Value</th></tr></thead><tbody>{kalibr_rows}</tbody></table>
  </section>
  <section class="plots-grid">{plots_html}</section>
</main>
</body>
</html>
"""
    out.write_text(document, encoding="utf-8")
    return out
