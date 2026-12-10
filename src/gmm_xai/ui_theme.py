"""Visual system for the local Streamlit explanation workbench."""

from __future__ import annotations

from html import escape
from typing import Any


APP_CSS = """
<style>
:root {
  --gx-navy:#18324b; --gx-ink:#1d2b38; --gx-muted:#687889;
  --gx-blue:#2f75b5; --gx-blue-dark:#245f96; --gx-teal:#148a79;
  --gx-orange:#d97706; --gx-paper:#f4f7f9; --gx-surface:#fff;
  --gx-rule:#dce4ea; --gx-soft-blue:#eaf2f8;
  --gx-shadow:0 16px 40px rgba(24,50,75,.07);
}
html,body,[class*="css"],[data-testid="stAppViewContainer"] {
  font-family:Inter,ui-sans-serif,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  color:var(--gx-ink);
}
.stApp,[data-testid="stAppViewContainer"] {
  background:radial-gradient(circle at 82% -8%,rgba(47,117,181,.10),transparent 28rem),var(--gx-paper);
}
[data-testid="stHeader"] { background:transparent; }
[data-testid="stMainBlockContainer"] { max-width:1280px; padding:3.5rem 3.8rem 5rem; }
[data-testid="stSidebar"] {
  width:336px!important; background:rgba(255,255,255,.98); border-right:1px solid var(--gx-rule);
}
[data-testid="stSidebarContent"] { padding:1.65rem 1.35rem 3rem; }
[data-testid="stSidebar"] hr { border-color:var(--gx-rule); }
h1,h2,h3 { color:var(--gx-navy)!important; letter-spacing:-.025em; }
h1 {
  max-width:900px; margin:.35rem 0 .75rem!important;
  font-family:"Iowan Old Style",Charter,Georgia,serif!important;
  font-size:clamp(2.35rem,4vw,4.15rem)!important; font-weight:600!important; line-height:1.02!important;
}
h2 { font-family:"Iowan Old Style",Charter,Georgia,serif!important; font-weight:600!important; }
h3 { margin-top:1.75rem!important; }
p,label,[data-testid="stCaptionContainer"] { color:var(--gx-muted); }
.gx-eyebrow {
  display:flex; align-items:center; gap:.55rem; color:var(--gx-blue);
  font-size:.73rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase;
}
.gx-eyebrow:before { width:1.7rem; height:2px; background:var(--gx-blue); content:""; }
.gx-lede { max-width:790px; margin:0 0 1.35rem; color:var(--gx-muted); font-size:1.05rem; line-height:1.72; }
.gx-side-brand { margin:-.25rem 0 1.75rem; padding-bottom:1.15rem; border-bottom:1px solid var(--gx-rule); }
.gx-side-brand strong {
  display:block; color:var(--gx-navy); font-family:"Iowan Old Style",Charter,Georgia,serif;
  font-size:1.4rem; letter-spacing:-.02em;
}
.gx-side-brand span { color:var(--gx-muted); font-size:.77rem; }
.gx-side-section {
  display:flex; align-items:center; gap:.55rem; margin:1.55rem 0 .65rem;
  color:var(--gx-navy); font-size:.77rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase;
}
.gx-side-section span {
  display:inline-grid; width:1.45rem; height:1.45rem; place-items:center; border-radius:50%;
  background:var(--gx-soft-blue); color:var(--gx-blue); font-size:.66rem;
}
[data-baseweb="select"]>div,[data-testid="stNumberInput"]>div>div,[data-testid="stTextInput"]>div>div {
  border-color:#cfdbe4!important; border-radius:9px!important; background:#fff!important;
}
[data-testid="stExpander"] {
  overflow:hidden; border:1px solid var(--gx-rule); border-radius:10px; background:#fbfcfd;
}
[data-testid="stFileUploader"] {
  padding:.15rem; border-radius:10px; background:#fbfcfd;
}
[data-testid="stBaseButton-primary"] {
  min-height:2.85rem; border:0; border-radius:9px; background:var(--gx-navy);
  box-shadow:0 8px 18px rgba(24,50,75,.15); font-weight:750;
}
[data-testid="stBaseButton-primary"]:hover { background:var(--gx-blue-dark); }
[data-testid="stMetric"] {
  min-height:112px; padding:1rem 1.1rem; border:1px solid var(--gx-rule); border-radius:12px;
  background:var(--gx-surface); box-shadow:0 8px 24px rgba(24,50,75,.045);
}
[data-testid="stMetricLabel"] {
  color:var(--gx-muted); font-size:.75rem; font-weight:750; letter-spacing:.05em; text-transform:uppercase;
}
[data-testid="stMetricValue"] { color:var(--gx-navy); font-family:"Iowan Old Style",Charter,Georgia,serif; }
.stTabs [data-baseweb="tab-list"] {
  width:fit-content; gap:.2rem; margin:1.2rem 0 1.4rem; padding:.28rem;
  border-radius:10px; background:#e9eef2;
}
.stTabs [data-baseweb="tab"] {
  height:2.45rem; padding:0 1rem; border-radius:8px; color:var(--gx-muted); font-weight:700;
}
.stTabs [aria-selected="true"] {
  background:#fff!important; color:var(--gx-navy)!important; box-shadow:0 2px 8px rgba(24,50,75,.10);
}
[data-testid="stDataFrame"],[data-testid="stImage"],[data-testid="stPyplotGlobalUse"] {
  overflow:hidden; border:1px solid var(--gx-rule); border-radius:12px; background:#fff;
}
.gx-welcome {
  overflow:hidden; margin-top:.5rem; border:1px solid var(--gx-rule); border-radius:18px;
  background:rgba(255,255,255,.92); box-shadow:var(--gx-shadow);
}
.gx-welcome-head {
  display:flex; align-items:center; justify-content:space-between; gap:1rem;
  padding:1.1rem 1.3rem; border-bottom:1px solid var(--gx-rule);
}
.gx-welcome-head strong { color:var(--gx-navy); }
.gx-welcome-head span { color:var(--gx-muted); font-size:.82rem; }
.gx-card-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); }
.gx-mode-card { min-height:176px; padding:1.35rem; border-right:1px solid var(--gx-rule); }
.gx-mode-card:last-child { border-right:0; }
.gx-mode-card b { display:block; margin-bottom:.55rem; color:var(--gx-navy); }
.gx-mode-card p { margin:0; font-size:.86rem; line-height:1.55; }
.gx-mode-card small { display:block; margin-bottom:.75rem; color:var(--gx-blue); font-weight:800; }
.gx-workflow {
  display:grid; grid-template-columns:repeat(3,1fr); margin-top:1rem;
  border:1px solid var(--gx-rule); border-radius:12px; background:rgba(255,255,255,.7);
}
.gx-workflow div { padding:.9rem 1rem; border-right:1px solid var(--gx-rule); }
.gx-workflow div:last-child { border-right:0; }
.gx-workflow b { margin-right:.4rem; color:var(--gx-blue); }
.gx-workflow span { color:var(--gx-muted); font-size:.82rem; }
.gx-result-heading {
  margin:.25rem 0 1.35rem; padding:1.25rem 1.4rem; border:1px solid var(--gx-rule);
  border-left:4px solid var(--gx-blue); border-radius:10px; background:rgba(255,255,255,.88);
}
.gx-result-heading strong { display:block; color:var(--gx-navy); font-size:1.12rem; }
.gx-result-heading span { color:var(--gx-muted); font-size:.84rem; }
.gx-upload-ok {
  margin:.55rem 0 .25rem; padding:.65rem .75rem; border-radius:8px;
  background:#eaf7f4; color:#116b60; font-size:.78rem; font-weight:700;
}
@media (max-width:980px) {
  [data-testid="stMainBlockContainer"] { padding:2.25rem 1.25rem 4rem; }
  .gx-card-grid { grid-template-columns:repeat(2,1fr); }
  .gx-mode-card:nth-child(2) { border-right:0; }
  .gx-mode-card:nth-child(-n+2) { border-bottom:1px solid var(--gx-rule); }
}
</style>
"""


def apply_visual_theme(st: Any) -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def sidebar_section(st: Any, number: str, label: str) -> None:
    st.markdown(
        f'<div class="gx-side-section"><span>{number}</span>{escape(label)}</div>',
        unsafe_allow_html=True,
    )
