"""WP6, option 1: the polished Gradio demo. Same model and data as app/demo.py, with a designed page.

    python -m app.demo_polished                     # http://127.0.0.1:7860
    python -m app.demo_polished --share             # also a temporary public link, for the presentation

What is new against app/demo.py: one-click buttons for a miss, a catch or a false alarm, search by sha256 or
family, a verdict card with the threshold bar and a one-line explanation, neighbour cards, an interactive map
(zoom, pan, hover), dark mode and keyboard shortcuts (R random, M miss, C catch, F false alarm).

Safety: like app/demo.py, it reads feature vectors and feature records only, never a program file.
"""
import argparse
import html
import inspect

import numpy as np
import polars as pl

from app.demo import Detector, Result, sigmoid
from utils.config import REPO_ROOT, apply_overrides, load_config

QUICK = {"miss": "missed malware", "catch": "caught malware", "alarm": "false alarms", "any": "any file"}
SEARCH_LIMIT = 50
CLEAN, MALWARE, MISS, ALARM = "#0e8a63", "#2f6fd0", "#c2412d", "#b26a00"

CSS = """
.gradio-container {max-width: 1240px !important}
.zd-header {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; padding:4px 0 8px}
.zd-brand {display:flex; align-items:center; gap:12px}
.zd-logo {width:40px; height:40px; border-radius:11px; background:#2f6fd0; display:flex; align-items:center; justify-content:center}
.zd-title {font-size:22px; font-weight:700; letter-spacing:-.01em}
.zd-sub {font-size:13px; opacity:.75}
.zd-pills {display:flex; gap:8px; flex-wrap:wrap}
.zd-pill {font-size:13px; border:1px solid var(--border-color-primary); border-radius:999px; padding:6px 12px}
.zd-card {border:1px solid var(--border-color-primary); border-radius:14px; padding:22px; background:var(--block-background-fill)}
.zd-top {display:flex; justify-content:space-between; align-items:flex-start; gap:16px; flex-wrap:wrap}
.zd-chip {display:inline-block; font-size:12px; font-weight:700; letter-spacing:.06em; border-radius:999px; padding:5px 11px}
.zd-verdict {font-size:42px; font-weight:800; margin:10px 0 4px; line-height:1.05}
.zd-prob {font-size:46px; font-weight:800; text-align:right; line-height:1}
.zd-muted {font-size:13px; opacity:.75}
.zd-bar {position:relative; height:14px; border-radius:999px; margin:22px 0 8px}
.zd-mark {position:absolute; top:-6px; width:4px; height:26px; border-radius:2px; background:var(--body-text-color)}
.zd-thr {position:absolute; top:-9px; width:2px; height:32px; background:#c2412d}
.zd-scale {display:flex; justify-content:space-between; font-size:12px; opacity:.75}
.zd-why {margin-top:16px; font-size:15px; line-height:1.5; border-radius:10px; padding:12px 14px; background:var(--background-fill-secondary)}
.zd-sha {margin-top:12px; font-family:ui-monospace, monospace; font-size:12px; opacity:.7; word-break:break-all}
.zd-grid {display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:8px}
.zd-n {border-radius:10px; padding:10px 12px; font-size:13px; line-height:1.4}
.zd-empty {opacity:.7; font-size:15px; padding:40px 8px; text-align:center}
.zd-quick button {min-height:46px !important}
#zd-miss {background:#c2412d !important; color:#fff !important; border-color:#c2412d !important}
@media (max-width: 700px) {.zd-grid {grid-template-columns:1fr} .zd-verdict {font-size:34px} .zd-prob {font-size:36px}}
"""

# Keyboard shortcuts. Typing in a text box never triggers them.
SHORTCUTS = """
() => {
  const keys = {r: "zd-any", m: "zd-miss", c: "zd-catch", f: "zd-alarm"};
  document.addEventListener("keydown", (e) => {
    const t = e.target;
    if (e.ctrlKey || e.metaKey || e.altKey || (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable))) return;
    const id = keys[e.key.toLowerCase()];
    if (id) { const b = document.getElementById(id); if (b) { e.preventDefault(); b.click(); } }
  });
}
"""


def search(det: Detector, query: str) -> list[tuple[str, str]]:
    """Test and challenge files whose sha256 starts with the query (4+ characters) or whose family is the query."""
    q = (query or "").strip().lower()
    if len(q) < 3:
        return []
    found = []
    for split in ("challenge", "test"):
        meta = det.splits[split].meta.with_row_index("row")
        by_sha = pl.col("sha256").str.starts_with(q) if len(q) >= 4 else pl.lit(False)
        hit = meta.filter(by_sha | (pl.col("family").str.to_lowercase() == q))
        for r in hit.head(SEARCH_LIMIT - len(found)).iter_rows(named=True):
            truth = "malware" if r["label"] == 1 else "clean"
            found.append((f"{split} row {r['row']} · {truth} · {r['family'] or 'no family'} · {r['sha256'][:12]}", f"{split}:{r['row']}"))
        if len(found) >= SEARCH_LIMIT:
            break
    return found


def explanation(res: Result, truth: int | None) -> str:
    """One sentence on why the model decided as it did, from the nearest training files."""
    n = len(res.neighbours)
    malware = int((res.neighbours["label"] == "malware").sum())
    if malware == 0:
        look = f"All {n} most similar training files are clean"
    elif malware == n:
        look = f"All {n} most similar training files are malware"
    else:
        look = f"{malware} of its {n} most similar training files are malware"
    verdict = "so the model flags it" if res.flagged else "so the model lets it through"
    if truth == 1 and not res.flagged and malware > n / 2:
        verdict = "but its score still stays under the threshold"
    if truth == 0 and res.flagged and malware < n / 2:
        verdict = "but its score still goes over the threshold"
    return f"{look}, {verdict}."


def verdict_html(det: Detector, res: Result, split: str | None = None, row: int | None = None, record: dict | None = None) -> str:
    """The verdict card: chip, decision, probability, threshold bar and explanation."""
    truth, lines = None, []
    if split is not None:
        meta = det.splits[split].meta.row(row, named=True)
        truth = int(meta["label"])
        family = f", family <b>{html.escape(meta['family'])}</b>" if meta.get("family") else ""
        lines.append(f"Truth: <b>{'malware' if truth == 1 else 'clean'}</b>{family}, first seen in week {meta['week']} "
                     f"({det.period(meta['week'])}) · {split} row {row}")
        sha = meta["sha256"]
    else:
        if record.get("label") in (0, 1):
            truth = int(record["label"])
            family = f", family <b>{html.escape(str(record['family']))}</b>" if record.get("family") else ""
            lines.append(f"Truth in the record: <b>{'malware' if truth == 1 else 'clean'}</b>{family} · pasted record")
        else:
            lines.append("Pasted record, truth unknown")
        if record.get("file_type") not in (None, det.file_type):
            lines.append(f"Note: this model was trained on {html.escape(det.file_type)} files only")
        sha = str(record.get("sha256", ""))

    if truth is None:
        chip, chip_bg, chip_fg = "SCORED", "var(--background-fill-secondary)", "var(--body-text-color)"
    elif truth == 1:
        chip, chip_bg, chip_fg = ("✓ CAUGHT", "#dff3ea", CLEAN) if res.flagged else ("✕ MISSED", "#fbe3df", MISS)
    else:
        chip, chip_bg, chip_fg = ("! FALSE ALARM", "#fff0d4", ALARM) if res.flagged else ("✓ CORRECTLY LEFT ALONE", "#dff3ea", CLEAN)
    word, color = ("Malware", MISS) if res.flagged else ("Clean", CLEAN)

    av = ""
    if split == "challenge" and det.tags is not None:
        tag = det.tags.filter(pl.col("sha256") == sha)
        if len(tag):
            t = tag.row(0, named=True)
            signed = " It is digitally signed." if t["signed"] else ""
            av = f" No antivirus product caught it at first; today {t['av_detected']} of {t['av_engines']} engines do.{signed}"
    p, thr = 100 * res.probability, 100 * sigmoid(det.threshold)
    return f"""
<div class="zd-card">
  <div class="zd-top">
    <div>
      <span class="zd-chip" style="background:{chip_bg}; color:{chip_fg}">{chip}</span>
      <div class="zd-verdict" style="color:{color}">{word}</div>
      <div class="zd-muted">{"<br>".join(lines)}</div>
    </div>
    <div><div class="zd-prob">{p:.1f}%</div><div class="zd-muted" style="text-align:right">malware probability</div></div>
  </div>
  <div class="zd-bar" style="background:linear-gradient(90deg, #cdeee1 0%, #cdeee1 {thr:.1f}%, #f6d1cb {thr:.1f}%, #f6d1cb 100%)"
       role="img" aria-label="Score {p:.1f}% against the threshold {thr:.1f}%">
    <div class="zd-mark" style="left:calc({min(p, 99.4):.2f}% - 2px)"></div>
    <div class="zd-thr" style="left:{thr:.1f}%"></div>
  </div>
  <div class="zd-scale"><span>0% · this file at {p:.1f}%</span><span>flagged above {thr:.1f}% (1% false alarms on the validation weeks)</span></div>
  <div class="zd-why">{html.escape(explanation(res, truth))}{html.escape(av)}</div>
  {f'<div class="zd-sha">sha256 {html.escape(sha)}</div>' if sha else ''}
</div>"""


def neighbours_html(res: Result) -> str:
    cards = []
    for r in res.neighbours.iter_rows(named=True):
        is_mal = r["label"] == "malware"
        bg, fg = ("#e2ecfb", MALWARE) if is_mal else ("#dff3ea", CLEAN)
        family = f" · {html.escape(r['family'])}" if r["family"] != "-" else ""
        cards.append(f'<div class="zd-n" style="background:{bg}; color:#16202e"><b style="color:{fg}">{r["label"].capitalize()}</b>'
                     f'{family} · week {r["week"]}<br>similarity {r["similarity"]:.4f}</div>')
    return f'<div class="zd-grid">{"".join(cards)}</div>'


def map_plot(det: Detector, res: Result):
    """Interactive map: training files by label, hover for family and week, and this file as a star."""
    if det.map is None or res.position is None:
        return None
    import plotly.graph_objects as go

    train = det.map.filter(pl.col("split") == "train")
    fig = go.Figure()
    for label, color, name in ((0, CLEAN, "Clean training files"), (1, MALWARE, "Malware training files")):
        part = train.filter(pl.col("label") == label)
        text = [f"{name[:-15]} · {f or 'no family'} · week {w}" for f, w in zip(part["family"], part["week"])]
        fig.add_trace(go.Scattergl(x=part["x"], y=part["y"], mode="markers", name=name, text=text, hoverinfo="text",
                                   marker={"size": 4, "color": color, "opacity": 0.45}))
    fig.add_trace(go.Scatter(x=[res.position[0]], y=[res.position[1]], mode="markers", name="This file", hoverinfo="name",
                             marker={"size": 26, "symbol": "star", "color": "#f2a600", "line": {"width": 2, "color": "#16202e"}}))
    fig.update_layout(height=420, margin={"l": 0, "r": 0, "t": 10, "b": 0}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend={"orientation": "h", "y": -0.02, "x": 0.5, "xanchor": "center", "yanchor": "top"},
                      xaxis={"visible": False}, yaxis={"visible": False, "scaleanchor": "x"}, dragmode="pan",
                      font={"color": "#7a8597"})  # readable on light and dark pages
    return fig


def test_results(cfg: dict, run: str, file_type: str) -> dict | None:
    """The newest row of this run in results/zerodrift.csv, if there is one."""
    path = REPO_ROOT / cfg["paths"]["results"] / "zerodrift.csv"
    if not path.exists():
        return None
    rows = pl.read_csv(path).filter((pl.col("run") == run) & (pl.col("file_type") == file_type))
    return rows.row(-1, named=True) if len(rows) else None


def header_html(det: Detector, results: dict | None) -> str:
    pills = []
    if results:
        pills = [f"Test weeks: {100 * results['test_tpr_at_1fpr']:.1f}% of malware caught at 1% false alarms",
                 f"Challenge set: {100 * results['challenge_detection']:.1f}% caught"]
    pills_html = "".join(f'<span class="zd-pill">{html.escape(p)}</span>' for p in pills)
    return f"""
<div class="zd-header">
  <div class="zd-brand">
    <div class="zd-logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" aria-hidden="true"><path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"></path></svg></div>
    <div><div class="zd-title">ZeroDrift</div>
    <div class="zd-sub">Malware detector demo · E-JUST Deep Learning · model {html.escape(det.run)} on {html.escape(det.file_type)} files · no program is ever opened or run</div></div>
  </div>
  <div class="zd-pills">{pills_html}</div>
</div>"""


def blocks_and_launch_options(gr) -> tuple[dict, dict]:
    """Gradio 4-5 take theme, css and js in Blocks(); Gradio 6 takes them in launch()."""
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])
    options = {"theme": theme, "css": CSS, "js": SHORTCUTS}
    if "css" in inspect.signature(gr.Blocks.launch).parameters:
        return {}, options
    return options, {}


def build_ui(det: Detector, results: dict | None = None):
    """The page, unlaunched, and the options its launch() needs."""
    import gradio as gr

    blocks_options, launch_options = blocks_and_launch_options(gr)
    empty = '<div class="zd-card zd-empty">Pick a file on the left: try <b>Show me a miss</b>, or press M.</div>'

    def outputs(res: Result, card: str):
        return card, neighbours_html(res), map_plot(det, res)

    def show(split: str, row):
        try:
            row = int(row)
            res = det.explain_row(split, row)
        except (TypeError, ValueError) as e:
            raise gr.Error(str(e)) from None
        return outputs(res, verdict_html(det, res, split=split, row=row))

    def quick(split: str, key: str):
        rows = det.candidates(split, QUICK[key])
        if not len(rows):  # the challenge set has no clean files, so false alarms come from the test weeks
            split = next(s for s in det.splits if s != split)
            rows = det.candidates(split, QUICK[key])
        if not len(rows):
            raise gr.Error(f"No {QUICK[key]} in any split")
        row = int(np.random.default_rng().choice(rows))
        return (split, row, *show(split, row))

    def find(query: str):
        found = search(det, query)
        info = f"{len(found)} file{'s' * (len(found) != 1)}" + (" (first 50)" if len(found) == SEARCH_LIMIT else "") if found else "Nothing found"
        return gr.update(choices=found, value=None, info=info)

    def open_found(choice):
        if not choice:
            return gr.update(), gr.update(), *(gr.update(),) * 3
        split, row = choice.split(":")
        return split, int(row), *show(split, int(row))

    def paste(text: str):
        try:
            res, record = det.score_record(text or "")
        except (ValueError, KeyError, TypeError) as e:
            raise gr.Error(str(e)) from None
        return outputs(res, verdict_html(det, res, record=record))

    def example():
        try:
            return det.example_record()
        except (FileNotFoundError, ValueError) as e:
            raise gr.Error(str(e)) from None

    counts = {s: len(det.splits[s].y) for s in det.splits}
    with gr.Blocks(title="ZeroDrift demo", analytics_enabled=False, **blocks_options) as ui:
        gr.HTML(header_html(det, results))
        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                with gr.Tab("Pick a file"):
                    split = gr.Radio(["challenge", "test"], value="challenge", show_label=False,
                                     info=f"challenge: {counts['challenge']:,} malware files no antivirus caught at first · "
                                          f"test: {counts['test']:,} files from the newest weeks")
                    with gr.Row(elem_classes="zd-quick"):
                        miss = gr.Button("Show me a miss", variant="stop", elem_id="zd-miss")
                        catch = gr.Button("Show me a catch", variant="primary", elem_id="zd-catch")
                    with gr.Row(elem_classes="zd-quick"):
                        alarm = gr.Button("False alarm", elem_id="zd-alarm")
                        anyone = gr.Button("Any file", elem_id="zd-any")
                    query = gr.Textbox(label="Search a sha256 (start) or a family", placeholder="e.g. heracles or 3cd4f70e")
                    found = gr.Dropdown(label="Results", choices=[], interactive=True)
                    with gr.Accordion("Open a row by number", open=False):
                        row = gr.Number(label="Row in the split", value=0, precision=0, minimum=0)
                        show_row = gr.Button("Show this row")
                with gr.Tab("Paste a feature record"):
                    record = gr.Textbox(label="One EMBER2024 feature record (JSON)", lines=10, max_lines=10)
                    with gr.Row():
                        load = gr.Button("Load a challenge example")
                        score = gr.Button("Score it", variant="primary")
                gr.Markdown("Shortcuts: **R** random · **M** miss · **C** catch · **F** false alarm")
                dark = gr.Button("Dark mode", size="sm")
            with gr.Column(scale=7, min_width=360):
                card = gr.HTML(empty)
                with gr.Row(equal_height=False):
                    with gr.Column(scale=6, min_width=320):
                        figure = gr.Plot(label="Where it lands among the training files (zoom, pan, hover)")
                    with gr.Column(scale=5, min_width=260):
                        gr.Markdown("**Most similar training files**")
                        cards = gr.HTML()
        results = [card, cards, figure]
        for button, key in ((miss, "miss"), (catch, "catch"), (alarm, "alarm"), (anyone, "any")):
            button.click(lambda s, k=key: quick(s, k), split, [split, row, *results])
        show_row.click(show, [split, row], results)
        query.submit(find, query, found)
        found.change(open_found, found, [split, row, *results])
        load.click(example, None, record)
        score.click(paste, record, results)
        dark.click(None, None, None, js="() => document.body.classList.toggle('dark')")
    return ui, launch_options


def main() -> None:
    parser = argparse.ArgumentParser(description="ZeroDrift demo, polished Gradio page")
    parser.add_argument("--run", default="zerodrift", help="checkpoint name in checkpoints/<file_type>/")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="also make a temporary public link")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="change settings, e.g. data.file_type=Win64")
    args = parser.parse_args()

    cfg = apply_overrides(load_config(), args.set)
    det = Detector(cfg, args.run)
    ui, launch_options = build_ui(det, test_results(cfg, args.run, det.file_type))
    ui.launch(server_port=args.port, share=args.share, **launch_options)


if __name__ == "__main__":
    main()
