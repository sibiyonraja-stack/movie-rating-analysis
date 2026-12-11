"""Generate PNG charts and output summary screenshots for Movie Rating Analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.data_loader import explode_genre_counts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
SCREENSHOTS_DIR = PROJECT_ROOT / "outputs" / "screenshots"

BG_COLOR = "#0F1117"
CARD_COLOR = "#1A1D26"
GRID_COLOR = "#2B3040"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"
IMDB_GOLD = "#F5C518"
BLUE_ACCENT = "#38BDF8"
GREEN_ACCENT = "#10B981"
RED_ACCENT = "#EF4444"
PURPLE_ACCENT = "#A855F7"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"] if bold else ["segoeui.ttf", "arial.ttf", "calibri.ttf"]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _new_canvas(width: int = 1200, height: int = 680) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (width, height), BG_COLOR)
    return img, ImageDraw.Draw(img)


def _draw_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, width: int = 1200) -> None:
    draw.rectangle([0, 0, width, 6], fill=IMDB_GOLD)
    draw.text((48, 28), title, fill=TEXT_PRIMARY, font=_load_font(30, bold=True))
    draw.text((48, 68), subtitle, fill=TEXT_MUTED, font=_load_font(17))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: Any) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _truncate(text: str, max_len: int = 24) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def export_imdb_histogram(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "IMDb Rating Distribution", "Frequency histogram of movie scores with median & 7.5 High-Rated threshold")

    scores = df["imdb_rating"].dropna().astype(float).to_numpy()
    if len(scores) == 0:
        img.save(out_path)
        return

    counts, bin_edges = np.histogram(scores, bins=10, range=(2.5, 9.5))
    max_cnt = max(1, int(counts.max()))
    median_val = float(np.median(scores))

    x0, y0, x1, y1 = 90, 145, 1130, 565
    axis_font = _load_font(14)
    val_font = _load_font(14, bold=True)

    for step in range(5):
        gy = int(y1 - (y1 - y0) * step / 4)
        gval = int(round(max_cnt * step / 4))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = str(gval)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    slot_w = (x1 - x0) / len(counts)
    for i, cnt in enumerate(counts):
        bx0 = int(x0 + i * slot_w + 4)
        bx1 = int(x0 + (i + 1) * slot_w - 4)
        bh = int((cnt / max_cnt) * (y1 - y0))
        bar_col = GREEN_ACCENT if bin_edges[i] >= 7.4 else IMDB_GOLD
        if bh > 0:
            draw.rectangle([bx0, y1 - bh, bx1, y1], fill=bar_col)
            lbl = str(int(cnt))
            draw.text(((bx0 + bx1 - _text_width(draw, lbl, val_font)) // 2, y1 - bh - 20), lbl, fill=TEXT_PRIMARY, font=val_font)

        bin_lbl = f"{bin_edges[i]:.1f}-{bin_edges[i+1]:.1f}"
        draw.text(((bx0 + bx1 - _text_width(draw, bin_lbl, axis_font)) // 2, y1 + 14), bin_lbl, fill=TEXT_MUTED, font=axis_font)

    # Median line
    mx = int(x0 + ((median_val - 2.5) / (9.5 - 2.5)) * (x1 - x0))
    for dy in range(y0, y1, 14):
        draw.line([(mx, dy), (mx, min(dy + 8, y1))], fill=BLUE_ACCENT, width=3)
    draw.text((mx - 140, y0 + 8), f"Median: {median_val:.2f}", fill=BLUE_ACCENT, font=_load_font(17, bold=True))

    img.save(out_path)


def export_rating_tier_donut(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    _draw_header(draw, "Movie Rating Tiers Breakdown", "Distribution across Acclaimed, Solid, Mixed, and Low tiers", 1000)

    tier_order = [
        ("Acclaimed (8.0+)", GREEN_ACCENT),
        ("Solid (7.0–7.9)", IMDB_GOLD),
        ("Mixed (5.5–6.9)", BLUE_ACCENT),
        ("Low (<5.5)", RED_ACCENT),
    ]
    counts = df["rating_tier"].value_counts()
    total = max(1, int(len(df)))

    cx, cy, r_outer, r_inner = 300, 355, 175, 95
    bbox = [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer]
    start_angle = -90.0
    for tier_name, color in tier_order:
        cnt = int(counts.get(tier_name, 0))
        sweep = 360.0 * cnt / total
        if sweep > 0:
            draw.pieslice(bbox, start=start_angle, end=start_angle + sweep, fill=color, outline=BG_COLOR, width=3)
            start_angle += sweep
    draw.ellipse([cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner], fill=BG_COLOR)

    big_font = _load_font(36, bold=True)
    lbl_font = _load_font(17)
    t_str = f"{total:,}"
    draw.text((cx - _text_width(draw, t_str, big_font) // 2, cy - 26), t_str, fill=TEXT_PRIMARY, font=big_font)
    s_str = "Movies"
    draw.text((cx - _text_width(draw, s_str, lbl_font) // 2, cy + 16), s_str, fill=TEXT_MUTED, font=lbl_font)

    for idx, (tier_name, color) in enumerate(tier_order):
        cnt = int(counts.get(tier_name, 0))
        pct = 100.0 * cnt / total
        y0 = 175 + idx * 95
        draw.rounded_rectangle([545, y0, 930, y0 + 78], radius=10, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([545, y0, 557, y0 + 78], fill=color)
        draw.text((578, y0 + 14), tier_name, fill=TEXT_PRIMARY, font=_load_font(19, bold=True))
        draw.text((578, y0 + 44), f"{cnt:,} movies  ({pct:.1f}%)", fill=TEXT_MUTED, font=_load_font(16))

    img.save(out_path)


def export_top_genres_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Top 10 Movie Genres by Average IMDb Rating", "Sorted by average IMDb score among the 10 most frequent genres")

    top_genres = explode_genre_counts(df, top_n=10).sort_values("avg_imdb", ascending=True)
    if top_genres.empty:
        img.save(out_path)
        return

    x0, y0, x1, y1 = 270, 135, 1080, 600
    lbl_font = _load_font(17)
    val_font = _load_font(16, bold=True)

    for score_tick in (0, 2, 4, 6, 8, 10):
        gx = int(x0 + (score_tick / 10.0) * (x1 - x0))
        draw.line([(gx, y0), (gx, y1)], fill=GRID_COLOR, width=1)
        tick_str = str(score_tick)
        draw.text((gx - _text_width(draw, tick_str, lbl_font) // 2, y1 + 12), tick_str, fill=TEXT_MUTED, font=lbl_font)

    row_h = (y1 - y0) / len(top_genres)
    bar_h = max(18, int(row_h * 0.6))
    for idx, (_, row) in enumerate(top_genres.iterrows()):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        avg = float(row["avg_imdb"])
        cnt = int(row["count"])
        bw = int((avg / 10.0) * (x1 - x0))
        draw.rounded_rectangle([x0, cy, x0 + bw, cy + bar_h], radius=5, fill=IMDB_GOLD)

        g_name = _truncate(str(row["genre"]), 22)
        draw.text((x0 - _text_width(draw, g_name, lbl_font) - 16, cy + 5), g_name, fill=TEXT_PRIMARY, font=lbl_font)
        draw.text((x0 + bw + 12, cy + 5), f"{avg:.2f}  (n={cnt})", fill=TEXT_PRIMARY, font=val_font)

    img.save(out_path)


def export_decade_trend_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Average IMDb Rating by Decade", "Decade-level rating stability and volume across cinema eras")

    dec = (
        df.dropna(subset=["decade", "imdb_rating"])
        .assign(decade=lambda d: d["decade"].astype(int))
        .groupby("decade", as_index=False)
        .agg(count=("movie_id", "size"), avg_imdb=("imdb_rating", "mean"))
        .sort_values("decade")
    )
    if dec.empty:
        img.save(out_path)
        return

    x0, y0, x1, y1 = 100, 145, 1120, 565
    axis_font = _load_font(15)
    val_font = _load_font(15, bold=True)

    for score_tick in (0, 2, 4, 6, 8, 10):
        gy = int(y1 - (score_tick / 10.0) * (y1 - y0))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = str(score_tick)
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 12, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    slot_w = (x1 - x0) / len(dec)
    bar_w = max(24, int(slot_w * 0.5))
    points = []
    for i, (_, row) in enumerate(dec.iterrows()):
        bx = int(x0 + i * slot_w + (slot_w - bar_w) / 2)
        avg = float(row["avg_imdb"])
        cnt = int(row["count"])
        bh = int((avg / 10.0) * (y1 - y0))
        draw.rounded_rectangle([bx, y1 - bh, bx + bar_w, y1], radius=6, fill=BLUE_ACCENT)
        points.append((bx + bar_w // 2, y1 - bh))

        lbl = f"{avg:.2f} (n={cnt})"
        draw.text((bx + (bar_w - _text_width(draw, lbl, val_font)) // 2, y1 - bh - 24), lbl, fill=TEXT_PRIMARY, font=val_font)
        d_lbl = f"{int(row['decade'])}s"
        draw.text((bx + (bar_w - _text_width(draw, d_lbl, axis_font)) // 2, y1 + 14), d_lbl, fill=TEXT_MUTED, font=axis_font)

    if len(points) > 1:
        draw.line(points, fill=IMDB_GOLD, width=4)
        for px, py in points:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=IMDB_GOLD, outline=BG_COLOR, width=2)

    img.save(out_path)


def export_critic_audience_scatter(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Critics vs. Audience: Rotten Tomatoes (%) vs. IMDb Rating", "Green points = High-Rated (IMDb ≥ 7.5), Amber/Red = Standard (< 7.5)")

    valid = df.dropna(subset=["rotten_tomatoes_pct", "imdb_rating"]).copy()
    x0, y0, x1, y1 = 100, 140, 1130, 565
    axis_font = _load_font(14)

    for rt_tick in (0, 20, 40, 60, 80, 100):
        gx = int(x0 + (rt_tick / 100.0) * (x1 - x0))
        draw.line([(gx, y0), (gx, y1)], fill=GRID_COLOR, width=1)
        lbl = f"{rt_tick}%"
        draw.text((gx - _text_width(draw, lbl, axis_font) // 2, y1 + 12), lbl, fill=TEXT_MUTED, font=axis_font)

    for imdb_tick in (2, 4, 6, 8, 10):
        gy = int(y1 - ((imdb_tick - 2.0) / 8.0) * (y1 - y0))
        draw.line([(x0, gy), (x1, gy)], fill=GRID_COLOR, width=1)
        lbl = f"{imdb_tick}.0"
        draw.text((x0 - _text_width(draw, lbl, axis_font) - 10, gy - 8), lbl, fill=TEXT_MUTED, font=axis_font)

    # Diagonal parity guide (RT% == IMDb * 10)
    p_start = (int(x0 + 0.2 * (x1 - x0)), y1)
    p_end = (x1, y0)
    draw.line([p_start, p_end], fill="#475569", width=2)

    for _, row in valid.iterrows():
        rt = float(row["rotten_tomatoes_pct"])
        imdb = float(row["imdb_rating"])
        px = int(x0 + (np.clip(rt, 0.0, 100.0) / 100.0) * (x1 - x0))
        py = int(y1 - (np.clip((imdb - 2.0) / 8.0, 0.0, 1.0)) * (y1 - y0))
        col = GREEN_ACCENT if imdb >= 7.5 else (IMDB_GOLD if imdb >= 6.0 else RED_ACCENT)
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col, outline=BG_COLOR, width=1)

    draw.text((x0 + 20, y0 + 12), "Dashed/Gray line = Critic-Audience Parity (RT% ≈ 10 × IMDb)", fill=TEXT_MUTED, font=_load_font(15))
    img.save(out_path)


def export_platform_chart(df: pd.DataFrame, out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(draw, "Streaming Platform Catalog & Mean IMDb Rating", "Title volume per platform annotated with average IMDb score")

    plat = (
        df.groupby("streaming_platform", as_index=False)
        .agg(count=("movie_id", "size"), avg_imdb=("imdb_rating", "mean"))
        .sort_values("count", ascending=True)
        .tail(8)
    )
    if plat.empty:
        img.save(out_path)
        return

    max_cnt = max(1, int(plat["count"].max()))
    x0, y0, x1, y1 = 260, 135, 1080, 600
    lbl_font = _load_font(17)
    val_font = _load_font(16, bold=True)

    for step in range(5):
        gx = int(x0 + (x1 - x0) * step / 4)
        draw.line([(gx, y0), (gx, y1)], fill=GRID_COLOR, width=1)
        tick = str(int(round(max_cnt * step / 4)))
        draw.text((gx - _text_width(draw, tick, lbl_font) // 2, y1 + 12), tick, fill=TEXT_MUTED, font=lbl_font)

    row_h = (y1 - y0) / len(plat)
    bar_h = max(18, int(row_h * 0.6))
    for idx, (_, row) in enumerate(plat.iterrows()):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        cnt = int(row["count"])
        avg = float(row["avg_imdb"])
        bw = int((cnt / max_cnt) * (x1 - x0))
        draw.rounded_rectangle([x0, cy, max(x0 + 6, x0 + bw), cy + bar_h], radius=5, fill=PURPLE_ACCENT)

        p_name = _truncate(str(row["streaming_platform"]), 20)
        draw.text((x0 - _text_width(draw, p_name, lbl_font) - 16, cy + 5), p_name, fill=TEXT_PRIMARY, font=lbl_font)
        draw.text((x0 + bw + 12, cy + 5), f"{cnt} movies  (avg {avg:.2f})", fill=TEXT_PRIMARY, font=val_font)

    img.save(out_path)


def export_confusion_matrix_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1000, 620)
    clf = eval_summary["classification_task"]
    lr = clf["logistic_regression"]
    cm = lr["confusion_matrix"]
    _draw_header(
        draw,
        "High-Rated Classifier (IMDb ≥ 7.5) — Confusion Matrix",
        f"Logistic Regression Test Evaluation (n={clf['test_samples']}, Accuracy={lr['accuracy']*100:.1f}%)",
        1000,
    )

    cells = [
        ("True Standard (TN)", cm["tn"], GREEN_ACCENT, 260, 210),
        ("False High-Rated (FP)", cm["fp"], RED_ACCENT, 490, 210),
        ("False Standard (FN)", cm["fn"], RED_ACCENT, 260, 390),
        ("True High-Rated (TP)", cm["tp"], GREEN_ACCENT, 490, 390),
    ]
    num_font = _load_font(42, bold=True)
    sub_font = _load_font(15, bold=True)
    hdr_font = _load_font(17, bold=True)

    draw.text((285, 165), "Predicted: < 7.5", fill=TEXT_MUTED, font=hdr_font)
    draw.text((515, 165), "Predicted: ≥ 7.5", fill=TEXT_MUTED, font=hdr_font)
    draw.text((80, 285), "Actual: < 7.5", fill=TEXT_MUTED, font=hdr_font)
    draw.text((80, 465), "Actual: ≥ 7.5", fill=TEXT_MUTED, font=hdr_font)

    for label, value, color, cx0, cy0 in cells:
        draw.rounded_rectangle([cx0, cy0, cx0 + 210, cy0 + 155], radius=12, fill=CARD_COLOR, outline=color, width=3)
        val_str = str(value)
        draw.text((cx0 + (210 - _text_width(draw, val_str, num_font)) // 2, cy0 + 38), val_str, fill=color, font=num_font)
        draw.text((cx0 + (210 - _text_width(draw, label, sub_font)) // 2, cy0 + 106), label, fill=TEXT_PRIMARY, font=sub_font)

    draw.rounded_rectangle([740, 210, 945, 545], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((765, 235), "Test Metrics", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for i, (m_name, m_val) in enumerate(
        [
            ("Accuracy", f"{lr['accuracy']*100:.1f}%"),
            ("Precision", f"{lr['precision']*100:.1f}%"),
            ("Recall", f"{lr['recall']*100:.1f}%"),
            ("F1 Score", f"{lr['f1_score']*100:.1f}%"),
        ]
    ):
        yy = 290 + i * 60
        draw.text((765, yy), m_name, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((765, yy + 22), m_val, fill=TEXT_PRIMARY, font=_load_font(20, bold=True))

    img.save(out_path)


def export_feature_importance_chart(eval_summary: dict[str, Any], out_path: Path) -> None:
    img, draw = _new_canvas(1200, 680)
    _draw_header(
        draw,
        "Top Predictive Features (Logistic Regression)",
        "Positive weights increase High-Rated (7.5+) odds; negative weights push toward Standard (<7.5)",
    )

    weights = eval_summary["classification_task"]["top_feature_weights"][:10][::-1]
    if not weights:
        img.save(out_path)
        return

    max_abs = max(0.1, max(abs(w["weight"]) for w in weights))
    mid_x, span, y0, y1 = 690, 370, 140, 610
    lbl_font = _load_font(16)
    val_font = _load_font(15, bold=True)

    draw.line([(mid_x, y0), (mid_x, y1)], fill=TEXT_MUTED, width=2)
    row_h = (y1 - y0) / len(weights)
    bar_h = max(18, int(row_h * 0.58))

    for idx, item in enumerate(weights):
        cy = int(y0 + idx * row_h + (row_h - bar_h) / 2)
        wt = float(item["weight"])
        bw = int((abs(wt) / max_abs) * span)
        color = GREEN_ACCENT if wt >= 0 else RED_ACCENT
        if wt >= 0:
            draw.rounded_rectangle([mid_x, cy, mid_x + max(4, bw), cy + bar_h], radius=4, fill=color)
            draw.text((mid_x + bw + 10, cy + 4), f"+{wt:.2f}", fill=TEXT_PRIMARY, font=val_font)
        else:
            draw.rounded_rectangle([mid_x - max(4, bw), cy, mid_x, cy + bar_h], radius=4, fill=color)
            val_str = f"{wt:.2f}"
            draw.text((mid_x - bw - _text_width(draw, val_str, val_font) - 10, cy + 4), val_str, fill=TEXT_PRIMARY, font=val_font)
        draw.text((48, cy + 4), _truncate(item["feature"], 28), fill=TEXT_PRIMARY, font=lbl_font)

    draw.text((mid_x - 165, 108), "← Lower Rating", fill=RED_ACCENT, font=_load_font(16, bold=True))
    draw.text((mid_x + 15, 108), "High-Rated (7.5+) →", fill=GREEN_ACCENT, font=_load_font(16, bold=True))
    img.save(out_path)


def export_output_screenshots(
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> list[Path]:
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Dashboard Overview
    dash_path = screenshots_dir / "dashboard_overview.png"
    img, draw = _new_canvas(1400, 860)
    _draw_header(draw, "Movie Rating Analysis — Dashboard Overview", "Streamlit + Altair Interactive Rating Analytics Summary", 1400)

    kpis = [
        ("Total Movies", f"{analysis_summary['total_movies']:,}", IMDB_GOLD),
        ("Mean IMDb", f"{analysis_summary['imdb_stats']['mean']}", IMDB_GOLD),
        ("Median RT", f"{analysis_summary['rotten_tomatoes_stats']['median']}%", GREEN_ACCENT),
        ("High-Rated (7.5+)", f"{analysis_summary['high_rated_pct']}%", BLUE_ACCENT),
        ("Critic-Audience r", f"{analysis_summary['correlations_with_imdb']['rotten_tomatoes_pct']}", PURPLE_ACCENT),
    ]
    for i, (lbl, val, accent) in enumerate(kpis):
        x0 = 48 + i * 265
        draw.rounded_rectangle([x0, 120, x0 + 245, 225], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
        draw.rectangle([x0, 120, x0 + 245, 126], fill=accent)
        draw.text((x0 + 18, 142), lbl, fill=TEXT_MUTED, font=_load_font(16))
        draw.text((x0 + 18, 174), val, fill=TEXT_PRIMARY, font=_load_font(30, bold=True))

    img.paste(Image.open(CHARTS_DIR / "01_imdb_rating_distribution.png").resize((660, 390)), (48, 255))
    img.paste(Image.open(CHARTS_DIR / "02_rating_tier_breakdown.png").resize((630, 390)), (722, 255))

    draw.rounded_rectangle([48, 668, 1352, 825], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw.text((70, 686), "Key Analytical Findings", fill=TEXT_PRIMARY, font=_load_font(20, bold=True))
    for idx, insight in enumerate(analysis_summary["key_insights"][:4]):
        draw.text((70, 722 + idx * 24), f"•  {insight}", fill=TEXT_MUTED, font=_load_font(15))
    img.save(dash_path)
    saved.append(dash_path)

    # 2. Data Cleaning & EDA Summary
    eda_path = screenshots_dir / "eda_analysis_summary.png"
    img2, draw2 = _new_canvas(1300, 780)
    _draw_header(draw2, "Data Cleaning Audit & Exploratory Rating Analysis", "Deduplication, median imputation, correlations & genre profiling", 1300)

    draw2.rounded_rectangle([48, 125, 630, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((70, 145), "Data Cleaning Audit", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    mb = cleaning_report["missing_values_before"]
    clean_lines = [
        f"Raw rows loaded: {cleaning_report['raw_row_count']:,}",
        f"Cleaned rows exported: {cleaning_report['cleaned_row_count']:,}",
        f"Duplicate records removed: {cleaning_report['rows_removed']}",
        f"Missing 'director' imputed: {mb.get('director', 0)} → 0",
        f"Missing 'budget_musd' imputed: {mb.get('budget_musd', 0)} → 0",
        f"Missing 'rotten_tomatoes_pct' imputed: {mb.get('rotten_tomatoes_pct', 0)} → 0",
    ]
    for idx, line in enumerate(clean_lines):
        draw2.text((70, 195 + idx * 36), f"✓  {line}", fill=TEXT_PRIMARY if idx < 3 else GREEN_ACCENT, font=_load_font(17))

    draw2.rounded_rectangle([660, 125, 1252, 455], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw2.text((682, 145), "Correlations & Rating Profile", fill=TEXT_PRIMARY, font=_load_font(22, bold=True))
    corrs = analysis_summary["correlations_with_imdb"]
    ims = analysis_summary["imdb_stats"]
    stat_lines = [
        f"IMDb Mean ± SD: {ims['mean']} ± {ims['std']}  (IQR: {ims['q25']}–{ims['q75']})",
        f"Rotten Tomatoes Mean: {analysis_summary['rotten_tomatoes_stats']['mean']}%",
        f"IMDb vs. Rotten Tomatoes Corr: r = {corrs['rotten_tomatoes_pct']}",
        f"IMDb vs. Runtime Corr: r = {corrs['runtime_min']}",
        f"IMDb vs. Log(Votes) Corr: r = {corrs['log_votes_k']}",
        f"IMDb vs. Budget Corr: r = {corrs['budget_musd']}",
    ]
    for idx, line in enumerate(stat_lines):
        draw2.text((682, 195 + idx * 36), f"•  {line}", fill=TEXT_PRIMARY, font=_load_font(17))

    img2.paste(Image.open(CHARTS_DIR / "03_top_genres_by_rating.png").resize((580, 290)), (48, 475))
    img2.paste(Image.open(CHARTS_DIR / "05_critic_vs_audience_scatter.png").resize((590, 290)), (660, 475))
    img2.save(eda_path)
    saved.append(eda_path)

    # 3. Prediction Models Summary
    ml_path = screenshots_dir / "prediction_models_output.png"
    img3, draw3 = _new_canvas(1300, 780)
    _draw_header(draw3, "Prediction Models — Evaluation Summary", "Leak-free High-Rated Classifier & Numeric IMDb Rating Ridge Regressor", 1300)

    clf = eval_summary["classification_task"]
    lr = clf["logistic_regression"]
    nb = clf["naive_bayes"]
    reg = eval_summary["regression_task"]
    ridge = reg["ridge_regression"]
    base = reg["mean_baseline"]

    draw3.rounded_rectangle([48, 125, 635, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((70, 145), "Classification: High-Rated (IMDb ≥ 7.5)", fill=TEXT_PRIMARY, font=_load_font(21, bold=True))
    draw3.text((70, 185), f"Train: {clf['train_samples']}  |  Test: {clf['test_samples']}  (rating fields excluded)", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((70, 225), f"Logistic Regression  →  Acc: {lr['accuracy']*100:.1f}%  |  F1: {lr['f1_score']*100:.1f}%", fill=GREEN_ACCENT, font=_load_font(18, bold=True))
    draw3.text((70, 262), f"Naive Bayes             →  Acc: {nb['accuracy']*100:.1f}%  |  F1: {nb['f1_score']*100:.1f}%", fill=BLUE_ACCENT, font=_load_font(18, bold=True))
    draw3.text((70, 310), f"Confusion Matrix (LogReg): TN={lr['confusion_matrix']['tn']}, FP={lr['confusion_matrix']['fp']}, FN={lr['confusion_matrix']['fn']}, TP={lr['confusion_matrix']['tp']}", fill=TEXT_PRIMARY, font=_load_font(15))

    draw3.rounded_rectangle([660, 125, 1252, 390], radius=12, fill=CARD_COLOR, outline=GRID_COLOR, width=2)
    draw3.text((682, 145), "Regression: Numeric IMDb Score (1–10)", fill=TEXT_PRIMARY, font=_load_font(21, bold=True))
    draw3.text((682, 185), f"Train: {reg['train_samples']}  |  Test: {reg['test_samples']}", fill=TEXT_MUTED, font=_load_font(14))
    draw3.text((682, 225), f"Ridge Regression  →  MAE: {ridge['mae_rating']}  |  RMSE: {ridge['rmse_rating']}", fill=IMDB_GOLD, font=_load_font(18, bold=True))
    draw3.text((682, 262), f"Mean Baseline     →  MAE: {base['mae_rating']}  |  RMSE: {base['rmse_rating']}", fill=TEXT_MUTED, font=_load_font(17))
    draw3.text((682, 310), f"Ridge R² Score: {ridge['r2_score']}", fill=TEXT_PRIMARY, font=_load_font(17, bold=True))

    img3.paste(Image.open(CHARTS_DIR / "07_model_confusion_matrix.png").resize((585, 355)), (48, 405))
    img3.paste(Image.open(CHARTS_DIR / "08_feature_importance.png").resize((590, 355)), (660, 405))
    img3.save(ml_path)
    saved.append(ml_path)

    return saved


def export_all_visuals(
    df: pd.DataFrame,
    cleaning_report: dict[str, Any],
    analysis_summary: dict[str, Any],
    eval_summary: dict[str, Any],
    charts_dir: Path = CHARTS_DIR,
    screenshots_dir: Path = SCREENSHOTS_DIR,
) -> dict[str, list[Path]]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_paths = [
        charts_dir / "01_imdb_rating_distribution.png",
        charts_dir / "02_rating_tier_breakdown.png",
        charts_dir / "03_top_genres_by_rating.png",
        charts_dir / "04_decade_rating_trend.png",
        charts_dir / "05_critic_vs_audience_scatter.png",
        charts_dir / "06_platform_avg_ratings.png",
        charts_dir / "07_model_confusion_matrix.png",
        charts_dir / "08_feature_importance.png",
    ]

    export_imdb_histogram(df, chart_paths[0])
    export_rating_tier_donut(df, chart_paths[1])
    export_top_genres_chart(df, chart_paths[2])
    export_decade_trend_chart(df, chart_paths[3])
    export_critic_audience_scatter(df, chart_paths[4])
    export_platform_chart(df, chart_paths[5])
    export_confusion_matrix_chart(eval_summary, chart_paths[6])
    export_feature_importance_chart(eval_summary, chart_paths[7])

    screenshots = export_output_screenshots(
        cleaning_report=cleaning_report,
        analysis_summary=analysis_summary,
        eval_summary=eval_summary,
        screenshots_dir=screenshots_dir,
    )
    return {"charts": chart_paths, "screenshots": screenshots}
