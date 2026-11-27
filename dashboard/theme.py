"""
dashboard/theme.py — Дизайн-система «Obsidian Precision» для аналітичної консолі SENTINEL.

Містить:
    - Витончену карбон-обсидіанову палітру та конфігурацію Plotly
    - Бібліотеку векторних SVG-іконок (без візуального шуму емодзі)
    - Скляні hairline-компоненти: Hero з анімованим SVG-радаром, компактні заголовки сторінок,
      KPI-сітка, Bento-картки, прогрес-бари порівнянь, KV-таблиці, pipeline-стрічка
"""

from __future__ import annotations

import html
from typing import Iterable, Optional

import streamlit as st

PALETTE = {
    "blue":    "#3B82F6",
    "cyan":    "#38BDF8",
    "indigo":  "#818CF8",
    "emerald": "#10B981",
    "amber":   "#F59E0B",
    "orange":  "#F97316",
    "crimson": "#F43F5E",
    "slate":   "#71717A",
}

SIDE_COLORS = {
    "pro-Ukrainian": "#3B82F6",
    "pro-Russian":   "#F43F5E",
    "Neutral":       "#71717A",
    "neutral":       "#71717A",
    "Unknown":       "#3F3F46",
}

SENTIMENT_COLORS = {
    "positive": "#10B981",
    "neutral":  "#52525B",
    "negative": "#F43F5E",
}

RISK_LEVEL_COLORS = {
    "Low":      "#10B981",
    "Medium":   "#F59E0B",
    "High":     "#F97316",
    "Critical": "#F43F5E",
}

ALGO_COLORS = {
    "HDBSCAN": "#3B82F6",
    "K-Means": "#F43F5E",
    "DBSCAN":  "#F59E0B",
}

CLUSTER_SEQUENCE = [
    "#3B82F6", "#818CF8", "#10B981", "#F59E0B",
    "#F43F5E", "#06B6D4", "#A78BFA", "#F97316",
    "#60A5FA", "#71717A",
]

PLOTLY_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

ICONS = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "message": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "book": '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
    "radar": '<path d="M19.07 4.93A10 10 0 0 0 6.99 3.34"/><path d="M4 6h.01"/><path d="M2.29 9.62A10 10 0 1 0 21.31 8.35"/><path d="M16.24 7.76A6 6 0 1 0 8.23 16.67"/><path d="M12 18h.01"/><path d="M17.99 11.66A6 6 0 0 1 15.77 16.67"/><circle cx="12" cy="12" r="2"/><path d="m13.41 10.59 5.66-5.66"/>',
    "sparkles": '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>',
    "check": '<polyline points="20 6 9 17 4 12"/>',
    "bolt": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "compass": '<circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
    "table": '<path d="M12 3v18"/><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/>',
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Повернути чисту вбудовану SVG-іконку без зайвих переносів рядків."""
    paths = ICONS.get(name, ICONS["activity"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">{paths}</svg>'
    )


_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
  --bg-canvas: #09090B;
  --bg-card: rgba(17, 19, 24, 0.78);
  --bg-card-hover: rgba(24, 27, 34, 0.90);
  --border-hairline: rgba(255, 255, 255, 0.08);
  --border-strong: rgba(255, 255, 255, 0.14);
  --text-primary: #F4F4F5;
  --text-secondary: #A1A1AA;
  --text-muted: #71717A;
  --accent-blue: #3B82F6;
  --accent-cyan: #38BDF8;
  --accent-emerald: #10B981;
  --accent-amber: #F59E0B;
  --accent-crimson: #F43F5E;
}

@keyframes fadeInUp {
  0% { opacity: 0; transform: translateY(10px); }
  100% { opacity: 1; transform: translateY(0); }
}

@keyframes pulseBeacon {
  0%, 100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65); }
  50% { transform: scale(1.15); box-shadow: 0 0 0 6px rgba(16, 185, 129, 0); }
}

@keyframes radarSpin {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

@keyframes nodePulse {
  0%, 100% { opacity: 0.75; r: 4; }
  50% { opacity: 1; r: 5.5; }
}

@keyframes barGrow {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Тонка архітектурна точкова сітка + м'яке верхнє підсвічування */
.stApp {
  background-color: var(--bg-canvas);
  background-image:
    radial-gradient(ellipse 80% 45% at 50% -10%, rgba(59, 130, 246, 0.12), transparent),
    radial-gradient(rgba(255, 255, 255, 0.045) 1px, transparent 1px);
  background-size: 100% 100%, 24px 24px;
  color: var(--text-primary);
}

.block-container {
  padding-top: 1.2rem;
  padding-bottom: 2.5rem;
  max-width: 1380px;
}

/* Custom thin dark scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #09090B; }
::-webkit-scrollbar-thumb { background: #27272A; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #3F3F46; }

/* Прибрати стандартний декор Streamlit */
[data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #0C0D10;
  border-right: 1px solid var(--border-hairline);
}

[data-testid="stSidebar"] [role="radiogroup"] {
  gap: 0.28rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
  display: flex;
  align-items: center;
  width: 100%;
  background: transparent;
  border: 1px solid transparent;
  border-radius: 9px;
  padding: 0.50rem 0.78rem;
  margin: 0 !important;
  transition: all 0.18s ease;
}

[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
  display: none !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
  font-size: 0.88rem;
  font-weight: 500;
  color: var(--text-secondary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
  margin: 0;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: rgba(255, 255, 255, 0.04);
  border-color: rgba(255, 255, 255, 0.06);
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover p {
  color: var(--text-primary);
}

[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"],
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: rgba(59, 130, 246, 0.12);
  border-color: rgba(59, 130, 246, 0.35);
  box-shadow: inset 3px 0 0 #3B82F6;
}

[data-testid="stSidebar"] [role="radiogroup"] label[data-checked="true"] p,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
  color: #F4F4F5;
  font-weight: 600;
}

/* Plotly containers */
[data-testid="stPlotlyChart"] {
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
  border-radius: 14px;
  padding: 0.45rem 0.55rem;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
  overflow: hidden;
}

[data-testid="stPlotlyChart"]:hover {
  border-color: rgba(59, 130, 246, 0.32);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 12px 28px rgba(0, 0, 0, 0.45);
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
  border-radius: 9px;
  font-size: 0.86rem;
  font-weight: 600;
  white-space: nowrap;
  transition: all 0.2s cubic-bezier(0.22, 1, 0.36, 1);
}

.stButton > button[kind="primary"] {
  background: linear-gradient(180deg, #3B82F6 0%, #2563EB 100%);
  border: 1px solid rgba(96, 165, 250, 0.45);
  color: #FFFFFF;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20), 0 4px 14px rgba(37, 99, 235, 0.32);
}

.stButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  background: linear-gradient(180deg, #60A5FA 0%, #3B82F6 100%);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25), 0 8px 22px rgba(59, 130, 246, 0.42);
}

.stButton > button[kind="secondary"], .stDownloadButton > button {
  background: rgba(24, 24, 27, 0.82);
  border: 1px solid var(--border-hairline);
  color: var(--text-primary);
}

.stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
  border-color: rgba(59, 130, 246, 0.55);
  background: rgba(39, 39, 42, 0.72);
  transform: translateY(-1px);
}

/* Underline-style modern Tabs */
[data-baseweb="tab-list"] {
  gap: 1.5rem;
  background: transparent;
  padding: 0;
  border-bottom: 1px solid var(--border-hairline);
  border-radius: 0;
}

[data-baseweb="tab"] {
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 0.62rem 0.2rem !important;
  color: var(--text-muted);
  font-weight: 600;
  font-size: 0.90rem;
  transition: color 0.18s ease, border-color 0.18s ease;
}

[data-baseweb="tab"]:hover {
  color: var(--text-primary);
}

[aria-selected="true"][data-baseweb="tab"] {
  color: #F4F4F5 !important;
  border-bottom: 2px solid #3B82F6 !important;
}

/* DataFrames & Expanders */
[data-testid="stDataFrame"], .stExpander {
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-radius: 14px;
  overflow: hidden;
}

/* Brand Sidebar Block */
.brand-box {
  background: linear-gradient(160deg, rgba(24, 27, 34, 0.95), rgba(15, 17, 22, 0.95));
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  border-radius: 12px;
  padding: 0.9rem 0.95rem;
  margin-bottom: 0.85rem;
  animation: fadeInUp 0.35s ease both;
}

.brand-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.35rem;
}

.brand-id {
  display: flex;
  align-items: center;
  gap: 0.48rem;
}

.brand-name {
  font-size: 0.98rem;
  font-weight: 800;
  letter-spacing: 0.04em;
  color: #F4F4F5;
}

.live-badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.66rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: #10B981;
  background: rgba(16, 185, 129, 0.10);
  border: 1px solid rgba(16, 185, 129, 0.28);
  padding: 0.14rem 0.48rem;
  border-radius: 999px;
}

.live-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: #10B981;
  animation: pulseBeacon 2.2s infinite;
}

.brand-sub {
  font-size: 0.76rem;
  color: var(--text-muted);
  margin-bottom: 0.55rem;
  line-height: 1.35;
}

.status-pills {
  display: flex;
  gap: 0.4rem;
  flex-wrap: wrap;
}

.status-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  padding: 0.16rem 0.45rem;
  border-radius: 6px;
  border: 1px solid var(--border-hairline);
  color: var(--text-muted);
  background: rgba(9, 9, 11, 0.6);
}

.status-pill.ready {
  color: #60A5FA;
  border-color: rgba(59, 130, 246, 0.38);
  background: rgba(59, 130, 246, 0.10);
}

/* Main Hero with Asymmetric SVG Radar */
.hero-shell {
  display: grid;
  grid-template-columns: minmax(0, 1.75fr) 230px;
  gap: 1.5rem;
  align-items: center;
  background: linear-gradient(135deg, rgba(17, 19, 24, 0.94) 0%, rgba(12, 16, 28, 0.88) 100%);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), 0 20px 50px rgba(0, 0, 0, 0.55);
  border-radius: 16px;
  padding: 1.5rem 1.75rem;
  margin-bottom: 1.2rem;
  animation: fadeInUp 0.4s ease both;
}

.hero-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.70rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #60A5FA;
  margin-bottom: 0.45rem;
}

.hero-title {
  font-size: clamp(1.35rem, 2.2vw, 1.72rem);
  font-weight: 800;
  line-height: 1.20;
  letter-spacing: -0.025em;
  color: #FAFAFA;
  margin-bottom: 0.5rem;
}

.hero-sub {
  font-size: 0.93rem;
  line-height: 1.55;
  color: #A1A1AA;
  margin-bottom: 0.9rem;
  max-width: 780px;
}

.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.42rem;
}

.pill-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  color: #E4E4E7;
  background: rgba(39, 39, 42, 0.55);
  border: 1px solid rgba(255, 255, 255, 0.10);
  padding: 0.22rem 0.62rem;
  border-radius: 999px;
  white-space: nowrap;
}

.hero-radar-wrap {
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(9, 9, 11, 0.55);
  border: 1px solid rgba(255, 255, 255, 0.06);
  border-radius: 14px;
  padding: 0.45rem;
}

/* Compact Subpage Header (keeps charts above the fold) */
.page-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.9rem;
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  border-radius: 14px;
  padding: 1rem 1.35rem;
  margin-bottom: 1.05rem;
  animation: fadeInUp 0.35s ease both;
}

.ph-left {
  display: flex;
  align-items: center;
  gap: 0.9rem;
  min-width: 0;
}

.ph-icon {
  width: 42px;
  height: 42px;
  border-radius: 10px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(59, 130, 246, 0.12);
  border: 1px solid rgba(59, 130, 246, 0.28);
  color: #60A5FA;
  flex-shrink: 0;
}

.ph-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.10em;
  color: #60A5FA;
  margin-bottom: 0.15rem;
}

.ph-title {
  font-size: 1.28rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: #FAFAFA;
  line-height: 1.2;
}

.ph-sub {
  font-size: 0.84rem;
  color: var(--text-secondary);
  margin-top: 0.18rem;
}

/* KPI Grid */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(var(--cols, 4), minmax(0, 1fr));
  gap: 0.85rem;
  margin: 0.35rem 0 1.2rem 0;
}

.kpi-card {
  position: relative;
  min-width: 0;
  overflow: hidden;
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  border-radius: 14px;
  padding: 0.95rem 1.05rem;
  transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease;
  animation: fadeInUp 0.42s ease both;
}

.kpi-card:hover {
  transform: translateY(-2px);
  background: var(--bg-card-hover);
  border-color: var(--kpi-accent, #3B82F6);
}

.kpi-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  margin-bottom: 0.45rem;
}

.kpi-label {
  font-size: 0.77rem;
  font-weight: 600;
  color: var(--text-secondary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kpi-icon-badge {
  width: 26px;
  height: 26px;
  border-radius: 7px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.07);
  color: var(--kpi-accent, #3B82F6);
  flex-shrink: 0;
}

.kpi-value {
  font-family: 'JetBrains Mono', monospace;
  font-variant-numeric: tabular-nums;
  font-size: clamp(1.22rem, 1.8vw, 1.54rem);
  font-weight: 700;
  color: #FAFAFA;
  line-height: 1.15;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.kpi-sub {
  font-size: 0.74rem;
  color: var(--kpi-accent, #60A5FA);
  margin-top: 0.34rem;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Section Headers */
.section-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin: 1.15rem 0 0.75rem 0;
  padding-bottom: 0.48rem;
  border-bottom: 1px solid var(--border-hairline);
}

.section-left {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  min-width: 0;
}

.section-icon {
  color: #60A5FA;
  display: inline-flex;
  align-items: center;
}

.section-title {
  font-size: 1.04rem;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: #FAFAFA;
}

.section-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  color: var(--text-muted);
}

/* Bento Feature Cards */
.feature-card {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  border-radius: 14px;
  padding: 1.15rem 1.25rem;
  margin-bottom: 0.55rem;
  min-height: 200px;
  transition: transform 0.22s ease, border-color 0.22s ease, background 0.22s ease;
  animation: fadeInUp 0.48s ease both;
}

.feature-card:hover {
  transform: translateY(-3px);
  background: var(--bg-card-hover);
  border-color: var(--card-accent, #3B82F6);
}

.fc-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.65rem;
  margin-bottom: 0.65rem;
}

.fc-left {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  min-width: 0;
}

.fc-icon {
  width: 34px;
  height: 34px;
  border-radius: 9px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  background: rgba(255, 255, 255, 0.04);
  border: 1px solid rgba(255, 255, 255, 0.08);
  color: var(--card-accent, #3B82F6);
  flex-shrink: 0;
}

.fc-title {
  font-size: 1.02rem;
  font-weight: 700;
  color: #FAFAFA;
  line-height: 1.25;
}

.fc-tag {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 600;
  color: var(--card-accent, #60A5FA);
  background: rgba(59, 130, 246, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.10);
  padding: 0.18rem 0.54rem;
  border-radius: 999px;
  white-space: nowrap;
  flex-shrink: 0;
}

.fc-summary {
  font-size: 0.85rem;
  color: var(--text-secondary);
  line-height: 1.48;
  margin-bottom: 0.7rem;
}

.fc-list {
  margin: 0;
  padding-left: 1.1rem;
  color: #D4D4D8;
  font-size: 0.84rem;
  line-height: 1.52;
}

.fc-list li {
  margin-bottom: 0.20rem;
}

/* Metric Bars Card */
.mbars-card {
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  border-radius: 14px;
  padding: 1.1rem 1.25rem;
  animation: fadeInUp 0.5s ease both;
}

.mb-row {
  margin-bottom: 0.78rem;
}

.mb-row:last-child {
  margin-bottom: 0;
}

.mb-meta {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.82rem;
  margin-bottom: 0.30rem;
}

.mb-lbl { color: #E4E4E7; font-weight: 600; }
.mb-val { font-family: 'JetBrains Mono', monospace; color: #FAFAFA; font-weight: 700; font-size: 0.80rem; }

.mb-track {
  width: 100%;
  height: 7px;
  background: rgba(255, 255, 255, 0.06);
  border-radius: 999px;
  overflow: hidden;
}

.mb-fill {
  height: 100%;
  border-radius: 999px;
  transform-origin: left center;
  animation: barGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}

/* Pipeline Flow */
.pipeline-grid {
  display: grid;
  grid-template-columns: repeat(var(--cols, 5), minmax(0, 1fr));
  gap: 0.75rem;
  margin: 0.4rem 0 1.15rem 0;
}

.pipeline-step {
  min-width: 0;
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
  border-radius: 14px;
  padding: 0.92rem 1rem;
  transition: transform 0.2s ease, border-color 0.2s ease;
  animation: fadeInUp 0.55s ease both;
}

.pipeline-step:hover {
  transform: translateY(-2px);
  border-color: rgba(59, 130, 246, 0.40);
}

.ps-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 700;
  color: #60A5FA;
  margin-bottom: 0.28rem;
}

.ps-title {
  font-size: 0.92rem;
  font-weight: 700;
  color: #FAFAFA;
  margin-bottom: 0.26rem;
}

.ps-desc {
  font-size: 0.80rem;
  color: var(--text-secondary);
  line-height: 1.44;
}

/* Glass Key-Value Table Card */
.kv-card {
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.05);
  border-radius: 14px;
  padding: 1.05rem 1.2rem;
  animation: fadeInUp 0.5s ease both;
}

.kv-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.65rem;
  padding-bottom: 0.45rem;
  border-bottom: 1px solid var(--border-hairline);
}

.kv-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: #FAFAFA;
}

.kv-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.70rem;
  color: var(--text-muted);
}

.kv-row {
  display: grid;
  grid-template-columns: minmax(115px, 1.15fr) minmax(110px, 1.1fr) minmax(130px, 1.5fr);
  gap: 0.6rem;
  align-items: center;
  padding: 0.42rem 0.45rem;
  border-radius: 8px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.04);
  transition: background 0.15s ease;
}

.kv-row:last-child { border-bottom: none; }
.kv-row:hover { background: rgba(59, 130, 246, 0.07); }

.kv-key {
  font-size: 0.82rem;
  font-weight: 600;
  color: #FAFAFA;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.kv-code {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #60A5FA;
  background: rgba(59, 130, 246, 0.10);
  border: 1px solid rgba(59, 130, 246, 0.22);
  border-radius: 6px;
  padding: 0.14rem 0.42rem;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.kv-val {
  font-size: 0.80rem;
  color: #D4D4D8;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

/* Empty State */
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  background: var(--bg-card);
  border: 1px dashed rgba(59, 130, 246, 0.35);
  border-radius: 14px;
  padding: 2.2rem 1.5rem;
  margin: 0.85rem 0;
  animation: fadeInUp 0.4s ease both;
}

.es-icon {
  width: 48px;
  height: 48px;
  border-radius: 12px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: rgba(59, 130, 246, 0.10);
  border: 1px solid rgba(59, 130, 246, 0.28);
  color: #60A5FA;
  margin-bottom: 0.75rem;
}

.es-title { font-size: 1.06rem; font-weight: 700; color: #FAFAFA; margin-bottom: 0.28rem; }
.es-msg { font-size: 0.88rem; color: var(--text-secondary); max-width: 560px; }

/* Factor Chips & Alert Cards & Post Cards */
.chip-wrap {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.4rem;
}

.factor-chip {
  font-size: 0.80rem;
  font-weight: 600;
  padding: 0.26rem 0.70rem;
  border-radius: 999px;
  border: 1px solid rgba(255, 255, 255, 0.14);
  background: rgba(24, 24, 27, 0.82);
  color: #F4F4F5;
}

.alert-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 0.75rem;
  margin: 0.5rem 0 1rem 0;
}

.alert-card {
  background: rgba(244, 63, 94, 0.08);
  border: 1px solid rgba(244, 63, 94, 0.30);
  border-radius: 12px;
  padding: 0.82rem 0.95rem;
}

.post-card {
  background: var(--bg-card);
  border: 1px solid var(--border-hairline);
  border-left: 3px solid var(--post-accent, #3B82F6);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  margin-bottom: 0.65rem;
}

.post-meta {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  color: var(--text-muted);
  margin-bottom: 0.35rem;
}

.post-body {
  font-size: 0.90rem;
  color: #E4E4E7;
  line-height: 1.5;
}

@media (max-width: 1100px) {
  .hero-shell { grid-template-columns: 1fr; }
  .hero-radar-wrap { display: none; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  .pipeline-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
}

@media (max-width: 640px) {
  .kpi-grid { grid-template-columns: 1fr !important; }
  .pipeline-grid { grid-template-columns: 1fr !important; }
  .kv-row { grid-template-columns: 1fr; gap: 0.25rem; }
}
</style>
"""


def inject_theme() -> None:
    """Підключити глобальні CSS-стилі та анімації до Streamlit-сторінки."""
    st.markdown(_CSS, unsafe_allow_html=True)


def render_sidebar_brand(seg_ready: bool = False, sent_ready: bool = False) -> None:
    """Відобразити брендований заголовок та індикатори готовності сесії у сайдбарі."""
    seg_cls = "ready" if seg_ready else ""
    sent_cls = "ready" if sent_ready else ""
    seg_txt = "HDBSCAN ON" if seg_ready else "HDBSCAN IDLE"
    sent_txt = "NLP ON" if sent_ready else "NLP IDLE"
    shield_svg = svg_icon("shield", size=19, color="#3B82F6")
    markup = (
        '<div class="brand-box">'
        '<div class="brand-top">'
        f'<div class="brand-id">{shield_svg}<span class="brand-name">SENTINEL</span></div>'
        '<span class="live-badge"><span class="live-dot"></span>ONLINE</span>'
        '</div>'
        '<div class="brand-sub">Аналітика інформаційних ризиків у соцмережах</div>'
        '<div class="status-pills">'
        f'<span class="status-pill {seg_cls}">{seg_txt}</span>'
        f'<span class="status-pill {sent_cls}">{sent_txt}</span>'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_main_hero(
    title: str,
    subtitle: str,
    badges: Optional[Iterable[str]] = None,
    kicker: str = "SENTINEL • RISK INTELLIGENCE CONSOLE",
) -> None:
    """Відобразити асиметричний Hero-блок із живим SVG-радаром кластерів."""
    badges_html = ""
    if badges:
        pills = "".join(f'<span class="pill-badge">{html.escape(b)}</span>' for b in badges)
        badges_html = f'<div class="pill-row">{pills}</div>'

    radar_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="204" height="204" viewBox="0 0 220 220">'
        '<defs>'
        '<linearGradient id="sweepGrad" x1="0%" y1="0%" x2="100%" y2="100%">'
        '<stop offset="0%" stop-color="#3B82F6" stop-opacity="0.34"/>'
        '<stop offset="100%" stop-color="#3B82F6" stop-opacity="0"/>'
        '</linearGradient>'
        '</defs>'
        '<circle cx="110" cy="110" r="94" fill="none" stroke="rgba(255,255,255,0.08)" stroke-dasharray="3 4"/>'
        '<circle cx="110" cy="110" r="64" fill="none" stroke="rgba(255,255,255,0.09)"/>'
        '<circle cx="110" cy="110" r="34" fill="none" stroke="rgba(59,130,246,0.22)"/>'
        '<line x1="16" y1="110" x2="204" y2="110" stroke="rgba(255,255,255,0.06)"/>'
        '<line x1="110" y1="16" x2="110" y2="204" stroke="rgba(255,255,255,0.06)"/>'
        '<g style="transform-origin:110px 110px; animation: radarSpin 8s linear infinite;">'
        '<path d="M110,110 L110,16 A94,94 0 0,1 191,63 Z" fill="url(#sweepGrad)"/>'
        '<line x1="110" y1="110" x2="110" y2="16" stroke="#3B82F6" stroke-width="1.5" stroke-opacity="0.7"/>'
        '</g>'
        '<line x1="68" y1="74" x2="110" y2="110" stroke="rgba(59,130,246,0.35)" stroke-width="1"/>'
        '<line x1="154" y1="80" x2="110" y2="110" stroke="rgba(16,185,129,0.35)" stroke-width="1"/>'
        '<line x1="78" y1="156" x2="110" y2="110" stroke="rgba(244,63,94,0.40)" stroke-width="1" stroke-dasharray="2 3"/>'
        '<circle cx="110" cy="110" r="4.5" fill="#FAFAFA"/>'
        '<circle cx="68" cy="74" r="4.5" fill="#3B82F6" style="animation: nodePulse 2.6s ease-in-out infinite;"/>'
        '<circle cx="56" cy="86" r="3" fill="#60A5FA" opacity="0.8"/>'
        '<circle cx="154" cy="80" r="4.5" fill="#10B981" style="animation: nodePulse 3.1s ease-in-out infinite;"/>'
        '<circle cx="164" cy="96" r="3" fill="#34D399" opacity="0.8"/>'
        '<circle cx="78" cy="156" r="4.5" fill="#F43F5E" style="animation: nodePulse 1.9s ease-in-out infinite;"/>'
        '<circle cx="145" cy="152" r="3.5" fill="#F59E0B" opacity="0.9"/>'
        '</svg>'
    )

    markup = (
        '<div class="hero-shell">'
        '<div>'
        f'<div class="hero-kicker">{html.escape(kicker)}</div>'
        f'<div class="hero-title">{html.escape(title)}</div>'
        f'<div class="hero-sub">{html.escape(subtitle)}</div>'
        f'{badges_html}'
        '</div>'
        f'<div class="hero-radar-wrap">{radar_svg}</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_page_header(
    title: str,
    subtitle: str,
    kicker: str = "SENTINEL",
    icon_name: str = "activity",
    badges: Optional[Iterable[str]] = None,
) -> None:
    """Компактний заголовок аналітичної сторінки, що залишає графіки на першому екрані."""
    icon_html = svg_icon(icon_name, size=20, color="#60A5FA")
    badges_html = ""
    if badges:
        pills = "".join(f'<span class="pill-badge">{html.escape(b)}</span>' for b in badges)
        badges_html = f'<div class="pill-row">{pills}</div>'

    markup = (
        '<div class="page-hdr">'
        '<div class="ph-left">'
        f'<div class="ph-icon">{icon_html}</div>'
        '<div>'
        f'<div class="ph-kicker">{html.escape(kicker)}</div>'
        f'<div class="ph-title">{html.escape(title)}</div>'
        f'<div class="ph-sub">{html.escape(subtitle)}</div>'
        '</div>'
        '</div>'
        f'{badges_html}'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_hero(
    title: str,
    subtitle: str,
    badges: Optional[Iterable[str]] = None,
    kicker: str = "SENTINEL",
) -> None:
    """Аліас сумісності для компактної шапки сторінок."""
    render_page_header(title=title, subtitle=subtitle, kicker=kicker, badges=badges)


def render_section_header(
    title: str,
    subtitle: str = "",
    icon: str = "",
    icon_name: str = "",
) -> None:
    """Відобразити заголовок секції з векторною іконкою та підписом."""
    icon_html = ""
    if icon_name:
        icon_html = f'<span class="section-icon">{svg_icon(icon_name, size=17, color="#60A5FA")}</span>'
    elif icon:
        icon_html = f'<span class="section-icon">{html.escape(icon)}</span>'
    sub_html = f'<span class="section-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    markup = (
        '<div class="section-hdr">'
        '<div class="section-left">'
        f'{icon_html}'
        f'<span class="section-title">{html.escape(title)}</span>'
        '</div>'
        f'{sub_html}'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_row(items: list[dict]) -> None:
    """
    Відобразити рядок glassmorphism KPI-карток із точним числом колонок.
    Елемент: {"label": str, "value": str, "sub": str (опц.), "accent": str (опц.), "icon": str (опц.)}.
    """
    cols = max(1, min(len(items), 4))
    cards = []
    for item in items:
        accent_key = item.get("accent", "blue")
        color = PALETTE.get(accent_key, accent_key)
        icon_key = item.get("icon", "activity")
        icon_badge = f'<span class="kpi-icon-badge">{svg_icon(icon_key, size=14, color=color)}</span>'
        sub = item.get("sub", "")
        sub_html = f'<div class="kpi-sub">{html.escape(str(sub))}</div>' if sub else ""
        cards.append(
            f'<div class="kpi-card" style="--kpi-accent:{color};">'
            '<div class="kpi-top">'
            f'<span class="kpi-label">{html.escape(str(item["label"]))}</span>'
            f'{icon_badge}'
            '</div>'
            f'<div class="kpi-value">{html.escape(str(item["value"]))}</div>'
            f'{sub_html}'
            '</div>'
        )
    st.markdown(
        f'<div class="kpi-grid" style="--cols:{cols};">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def render_feature_card(
    icon_name: str,
    title: str,
    tag: str,
    summary: str,
    bullets: list[str],
    accent: str = "blue",
    min_height_px: int = 205,
) -> None:
    """Відобразити Bento-картку модуля з SVG-іконкою."""
    color = PALETTE.get(accent, accent)
    icon_html = svg_icon(icon_name, size=18, color=color)
    items_html = "".join(f"<li>{html.escape(b)}</li>" for b in bullets)
    markup = (
        f'<div class="feature-card" style="--card-accent:{color};min-height:{min_height_px}px;">'
        '<div>'
        '<div class="fc-top">'
        '<div class="fc-left">'
        f'<span class="fc-icon">{icon_html}</span>'
        f'<span class="fc-title">{html.escape(title)}</span>'
        '</div>'
        f'<span class="fc-tag">{html.escape(tag)}</span>'
        '</div>'
        f'<div class="fc-summary">{html.escape(summary)}</div>'
        f'<ul class="fc-list">{items_html}</ul>'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_metric_bars_card(
    title: str,
    subtitle: str,
    bars: list[dict],
) -> None:
    """Відобразити картку з анімованими горизонтальними прогрес-барами порівняння."""
    rows_html = []
    for b in bars:
        color = PALETTE.get(b.get("accent", "blue"), b.get("accent", "#3B82F6"))
        pct = max(2, min(100, float(b["pct"])))
        rows_html.append(
            '<div class="mb-row">'
            '<div class="mb-meta">'
            f'<span class="mb-lbl">{html.escape(str(b["label"]))}</span>'
            f'<span class="mb-val" style="color:{color};">{html.escape(str(b["value"]))}</span>'
            '</div>'
            '<div class="mb-track">'
            f'<div class="mb-fill" style="width:{pct}%;background:{color};"></div>'
            '</div>'
            '</div>'
        )
    markup = (
        '<div class="mbars-card">'
        '<div class="kv-hdr">'
        f'<span class="kv-title">{html.escape(title)}</span>'
        f'<span class="kv-sub">{html.escape(subtitle)}</span>'
        '</div>'
        f'{"".join(rows_html)}'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_pipeline_flow(steps: list[tuple[str, str, str]]) -> None:
    """Відобразити етапи архітектури пайплайна у рівній сітці."""
    cols = max(1, min(len(steps), 5))
    blocks = []
    for idx, (num, title, desc) in enumerate(steps, start=1):
        delay = idx * 55
        blocks.append(
            f'<div class="pipeline-step" style="animation-delay:{delay}ms;">'
            f'<div class="ps-num">{html.escape(num)}</div>'
            f'<div class="ps-title">{html.escape(title)}</div>'
            f'<div class="ps-desc">{html.escape(desc)}</div>'
            '</div>'
        )
    st.markdown(
        f'<div class="pipeline-grid" style="--cols:{cols};">{"".join(blocks)}</div>',
        unsafe_allow_html=True,
    )


def render_kv_table_card(
    title: str,
    subtitle: str,
    rows: list[tuple[str, str, str]],
    accent: str = "blue",
) -> None:
    """Відобразити структуровану таблицю у вигляді стильної картки."""
    color = PALETTE.get(accent, accent)
    row_html = []
    for key, code, desc in rows:
        row_html.append(
            '<div class="kv-row">'
            f'<span class="kv-key" title="{html.escape(key)}">{html.escape(key)}</span>'
            f'<span class="kv-code" title="{html.escape(code)}">{html.escape(code)}</span>'
            f'<span class="kv-val" title="{html.escape(desc)}">{html.escape(desc)}</span>'
            '</div>'
        )
    markup = (
        f'<div class="kv-card" style="--kv-accent:{color};">'
        '<div class="kv-hdr">'
        f'<span class="kv-title">{html.escape(title)}</span>'
        f'<span class="kv-sub">{html.escape(subtitle)}</span>'
        '</div>'
        f'{"".join(row_html)}'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_empty_state(icon_name: str, title: str, message: str) -> None:
    """Відобразити стилізовану підказку з SVG-іконкою перед запуском аналізу."""
    icon_html = svg_icon(icon_name, size=22, color="#60A5FA") if icon_name in ICONS else html.escape(icon_name)
    markup = (
        '<div class="empty-state">'
        f'<div class="es-icon">{icon_html}</div>'
        f'<div class="es-title">{html.escape(title)}</div>'
        f'<div class="es-msg">{html.escape(message)}</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_factor_chips(factors: list[str], level: str = "Medium") -> None:
    """Відобразити виявлені фактори ризику у вигляді кольорових чіпів."""
    color = RISK_LEVEL_COLORS.get(level, "#3B82F6")
    chips = "".join(
        f'<span class="factor-chip" style="border-color:{color}66; color:#FAFAFA;">{html.escape(f)}</span>'
        for f in factors
    )
    st.markdown(f'<div class="chip-wrap">{chips}</div>', unsafe_allow_html=True)


def render_post_card(side: str, sentiment: str, score: float | str, message: str) -> None:
    """Відобразити картку прикладу повідомлення."""
    accent = SENTIMENT_COLORS.get(str(sentiment).lower(), "#3B82F6")
    markup = (
        f'<div class="post-card" style="--post-accent:{accent};">'
        f'<div class="post-meta">[{html.escape(str(side))}] • sentiment: {html.escape(str(sentiment))} • score: {html.escape(str(score))}</div>'
        f'<div class="post-body">{html.escape(str(message))}</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def style_plotly(
    fig,
    height: Optional[int] = None,
    showlegend: Optional[bool] = None,
    margin: Optional[dict] = None,
):
    """Застосувати єдиний карбон-обсидіановий стиль до фігур Plotly."""
    layout_kwargs: dict = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(17,19,24,0.55)",
        "font": {"family": "Inter, sans-serif", "color": "#D4D4D8", "size": 12},
        "title": {"font": {"size": 14, "color": "#FAFAFA"}, "x": 0.02, "xanchor": "left"},
        "legend": {
            "bgcolor": "rgba(17,19,24,0.65)",
            "bordercolor": "rgba(255,255,255,0.10)",
            "borderwidth": 1,
        },
        "hoverlabel": {
            "bgcolor": "#111318",
            "bordercolor": "#3B82F6",
            "font": {"color": "#FAFAFA", "family": "Inter, sans-serif"},
        },
        "margin": margin or {"t": 44, "b": 28, "l": 16, "r": 16},
    }
    if height is not None:
        layout_kwargs["height"] = height
    if showlegend is not None:
        layout_kwargs["showlegend"] = showlegend

    fig.update_layout(**layout_kwargs)
    fig.update_traces(marker_cornerradius=6, selector=dict(type="bar"))
    fig.update_xaxes(
        automargin=True,
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.12)",
    )
    fig.update_yaxes(
        automargin=True,
        gridcolor="rgba(255, 255, 255, 0.06)",
        zerolinecolor="rgba(255, 255, 255, 0.12)",
    )
    return fig
