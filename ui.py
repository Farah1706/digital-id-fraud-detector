"""Presentation layer. Scoring, policy and evidence stay in the shared pipeline.

Every screen is built from a few shared pieces: canvas, panel, stat, pill and meter.
"""
from html import escape
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

INK = "#0F1E2B"
MUTED = "#63798A"
ACCENT = "#1C6E8C"
COLORS = {"ALLOW": "#1E7A5A", "STEP-UP": "#B0741C", "BLOCK": "#B0393F"}
TINTS = {"ALLOW": "#ECF5F1", "STEP-UP": "#FBF3E6", "BLOCK": "#FAEDEE"}
ATTACK_LABELS = {"stuffing": "Credential stuffing", "synthetic": "Synthetic identity",
                 "forged": "Document forgery", "biometric": "Face mismatch"}
MODULES = [("Credential", "credential_score"), ("Identity", "synthetic_score"),
           ("Document", "document_score"), ("Biometric", "biometric_score")]
RESPONSE = {
    "ALLOW": "Continue verification.",
    "STEP-UP": "Request additional authentication or identity review.",
    "BLOCK": "Deny the attempt and review linked activity.",
}

CSS = """
<style>
:root{
  --ink:#0F1E2B; --ink-2:#24404F; --muted:#63798A; --faint:#8C9DA9;
  --line:#E2E8ED; --line-soft:#EDF1F4; --canvas:#F4F6F8; --surface:#FFFFFF;
  --accent:#1C6E8C; --accent-dark:#155972; --accent-tint:#E8F1F5;
  --allow:#1E7A5A; --stepup:#B0741C; --block:#B0393F;
  --shell:#101F2C; --shell-2:#17303F; --shell-line:#22404F; --shell-text:#B7C7D1;
  /* One field treatment for every control: same fill, same boundary, same
     height. Streamlit paints its own border white on a white card, which is
     what made values read as loose text. */
  --field:#F6F9FA; --field-line:#D3DEE5; --field-hover:#B9CCD6;
  --r:10px; --r-sm:6px;
  --shadow:0 1px 2px rgba(15,30,43,.04), 0 6px 16px rgba(15,30,43,.045);
}
html, body, .stApp{background:var(--canvas); color:var(--ink);}
/* client.toolbarMode = "minimal" removes the toolbar from the document, so the
   header band carries only the sidebar control. Keeping it transparent lets the
   product start at the top of the page instead of below an empty strip. */
[data-testid="stHeader"]{background:transparent;}
[data-testid="stMain"] .block-container{max-width:1480px; padding:1.35rem 1.5rem 3rem;}
*{font-variant-numeric:tabular-nums;}
h1,h2,h3,h4{color:var(--ink); font-feature-settings:"ss01";}
h1{font-size:1.92rem!important; font-weight:700!important; letter-spacing:-.05rem; line-height:1.16!important;}
h2{font-size:1.06rem!important; font-weight:650!important; letter-spacing:-.018rem;}
h3{font-size:.94rem!important; font-weight:650!important; letter-spacing:-.008rem;}
p, li, [data-testid="stMarkdownContainer"]{color:var(--ink-2); font-size:.855rem; line-height:1.62;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p{color:var(--muted); font-size:.765rem; line-height:1.55;}
hr{border-color:var(--line-soft);}

/* ---------- application shell ---------- */
[data-testid="stSidebar"]{background:var(--shell); border-right:0;}
[data-testid="stSidebar"] > div{padding-top:0;}
[data-testid="stSidebarContent"]{padding:1.5rem 1.05rem 1.2rem;}
[data-testid="stSidebar"] hr{border-color:var(--shell-line); margin:1.15rem 0;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"]{color:var(--shell-text);}
.brandmark{display:flex; align-items:center; gap:11px; margin-bottom:1.4rem;}
.brandmark .glyph{width:31px; height:31px; border-radius:8px; flex:none; position:relative;
  background:linear-gradient(150deg,#2C8BA8 0%,#1C6E8C 55%,#14526B 100%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.22);}
.brandmark .glyph:after{content:''; position:absolute; inset:9px 9px auto 9px; height:13px;
  border:1.6px solid rgba(255,255,255,.92); border-bottom:0; border-radius:7px 7px 0 0;}
.brandmark .glyph:before{content:''; position:absolute; left:8px; right:8px; bottom:8px; height:1.6px;
  background:rgba(255,255,255,.92); border-radius:2px;}
.brandmark .wordmark{line-height:1.25;}
.brandmark .wordmark b{display:block; color:#F2F7F9; font-size:.94rem; font-weight:650; letter-spacing:-.022rem;}
.brandmark .wordmark span{display:block; color:#7C9AAA; font-size:.63rem; letter-spacing:.13rem; text-transform:uppercase; margin-top:2px;}
.rail-label{color:#6F8DA0; font-size:.6rem; font-weight:700; letter-spacing:.15rem; text-transform:uppercase; margin:0 0 .55rem 2px;}
[data-testid="stSidebar"] [role="radiogroup"]{gap:3px; width:100%;}
[data-testid="stSidebar"] label[data-baseweb="radio"]{box-sizing:border-box; margin:0; padding:9px 12px; width:100%;
  border-radius:var(--r-sm); border-left:2px solid transparent; transition:background .12s ease;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover{background:#1A3444;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked){background:#1D3B4C; border-left-color:#43A6C4;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:focus-within{outline:2px solid #6FC0D6; outline-offset:1px;}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child{display:none;}
[data-testid="stSidebar"] label[data-baseweb="radio"] p{font-size:.825rem; font-weight:500; color:#C3D2DB;}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p{color:#FFFFFF; font-weight:600;}
.rail-health{display:flex; align-items:center; gap:9px; padding:6px 2px;}
.rail-health .nm{color:#A9BDC8; font-size:.755rem; flex:1; min-width:0;}
/* The word matters as much as the colour: a dot alone cannot say whether a
   component is loaded, waiting to load, or simulated. */
.rail-health .st{color:#7E97A6; font-size:.635rem; font-weight:600; letter-spacing:.06em;
  text-transform:uppercase; flex:none;}
.rail-dot{width:7px; height:7px; border-radius:50%; flex:none; background:#4FB292;}
.rail-dot.warn{background:#D8A34A;} .rail-dot.off{background:#6C8494;} .rail-dot.idle{background:#5A93AE;}
.rail-foot{color:#6F8898; font-size:.665rem; line-height:1.6; border-top:1px solid var(--shell-line); padding-top:.85rem; margin-top:.3rem;}

/* ---------- page header ---------- */
.page-head{display:flex; align-items:flex-end; justify-content:space-between; gap:24px;
  padding-bottom:17px; margin-bottom:1.4rem; border-bottom:1px solid var(--line);}
.page-head .eyebrow{color:var(--accent); font-size:.635rem; font-weight:700; letter-spacing:.14rem; text-transform:uppercase;}
.page-head h1{margin:.34rem 0 .38rem!important; padding:0!important;}
.page-head .lede{font-size:.845rem; color:var(--muted); margin:0; max-width:62ch; line-height:1.5;}
.page-head .aside{text-align:right; flex:none; padding-bottom:3px;}

/* ---------- panels ---------- */
[data-testid="stVerticalBlockBorderWrapper"] > div[style*="border"]{
  background:var(--surface); border-color:var(--line)!important; border-radius:var(--r)!important; box-shadow:var(--shadow);}
/* Chrome belongs to the panel itself. Styling its children instead gave every
   element inside a panel its own border, which is the boxes-inside-boxes look. */
[class*="st-key-panel_"]{background:var(--surface); border:1px solid var(--line)!important;
  border-radius:var(--r)!important; box-shadow:var(--shadow); padding:17px 19px 21px;}
[class*="st-key-panel_"] > div{background:transparent!important; border:0!important;
  border-radius:0!important; box-shadow:none!important; padding:0!important;}
/* Columns stretch so side-by-side panels end level instead of ragged. Streamlit
   nests a layout wrapper between the column and the panel, so the height chain
   is carried through every link that actually holds a panel or a hero. */
[data-testid="stHorizontalBlock"]{align-items:stretch;}
[data-testid="stColumn"]{min-width:0;}
[data-testid="stColumn"] > [data-testid="stVerticalBlock"]{height:100%;}
[data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has([class*="st-key-panel_"]),
[data-testid="stColumn"] [data-testid="stLayoutWrapper"]:has(.hero),
[data-testid="stColumn"] [data-testid="stElementContainer"]:has(.hero),
[data-testid="stColumn"] [data-testid="stMarkdown"]:has(.hero),
[data-testid="stColumn"] [data-testid="stMarkdownContainer"]:has(.hero),
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlockBorderWrapper"]{height:100%;}
[data-testid="stColumn"] [class*="st-key-panel_"]{height:100%;}
/* Keep the case row broad and balanced, with a compact 22px gutter. */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-panel_findings_"]){gap:12px!important;}
.panel-head{display:flex; align-items:baseline; justify-content:space-between; gap:14px; margin:-2px 0 2px;
  flex-wrap:wrap;}
.panel-head .title{font-size:.9rem; font-weight:650; color:var(--ink); letter-spacing:-.008rem;}
.panel-head .note{font-size:.71rem; color:var(--faint); overflow-wrap:anywhere;}
/* Streamlit sizes a custom-component iframe from the column width measured at
   render time, which ignores the panel padding and lets the camera frame sit
   past the card edge. Pin it to its own content box. */
[data-testid="stCustomComponentV1"]{width:100%!important; max-width:100%!important; display:block;}
[class*="st-key-panel_"] [data-testid="stElementContainer"]:has([data-testid="stCustomComponentV1"]){
  max-width:100%; overflow:hidden;}
/* A bordered table inside a bordered panel reads as a box in a box. */
[class*="st-key-panel_"] [data-testid="stDataFrame"]{border:0; border-radius:0;}
[class*="st-key-panel_"] [data-testid="stExpander"]{border-color:var(--line-soft);}
/* A quiet hierarchy marker, not a divider that cuts the card into pieces. */
.section-rule{display:flex; align-items:center; gap:10px; margin:.5rem 0 -.1rem;}
.section-rule .txt{font-size:.615rem; font-weight:700; letter-spacing:.13rem; text-transform:uppercase;
  color:#93A5B1; white-space:nowrap;}
.section-rule .ln{height:1px; background:var(--line-soft); flex:1;}
/* Tighten the stack inside a form panel so groups read as one record. */
[class*="st-key-panel_identity"] [data-testid="stVerticalBlock"]{gap:.55rem;}
[class*="st-key-panel_identity"] [data-testid="stHorizontalBlock"]{gap:.9rem;}

/* ---------- stats ---------- */
.statgrid{display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(158px,1fr)); align-items:stretch;}
.stat{background:var(--surface); border:1px solid var(--line); border-radius:var(--r);
  padding:14px 16px 13px 19px; box-shadow:var(--shadow); position:relative; overflow:hidden;
  display:flex; flex-direction:column; gap:2px; min-width:0;}
.stat:before{content:''; position:absolute; left:0; top:0; bottom:0; width:3px; background:var(--tone,#9FB2BE);}
.stat .k{font-size:.615rem; font-weight:700; letter-spacing:.1rem; text-transform:uppercase; color:var(--faint);
  display:block; overflow-wrap:anywhere;}
.stat .v{font-size:1.6rem; font-weight:680; letter-spacing:-.045rem; line-height:1.25; display:block;
  color:var(--ink); overflow-wrap:anywhere;}
.stat .h{font-size:.7rem; color:var(--muted); display:block; margin-top:auto; padding-top:4px;
  overflow-wrap:anywhere; line-height:1.4;}

/* ---------- pills ---------- */
.pill{display:inline-flex; align-items:center; gap:.42rem; font-size:.685rem; font-weight:650; letter-spacing:.01rem;
  padding:4px 9px; border-radius:100px; border:1px solid #CFE3DB; background:#EEF6F2; color:#1E7A5A; white-space:nowrap; line-height:1.5;}
.pill:before{content:''; width:5px; height:5px; border-radius:50%; background:currentColor; flex:none;}
.pill.warn{background:#FCF5E8; color:#94631E; border-color:#EDDCBC;}
.pill.off{background:#EFF3F5; color:#5F7482; border-color:#DCE4E9;}
.pill.info{background:var(--accent-tint); color:var(--accent-dark); border-color:#CBE0EA;}
.pill.plain:before{display:none;}

/* ---------- verification stepper ---------- */
.stepper{display:flex; align-items:center; gap:10px; margin:0 0 1.15rem; max-width:760px;}
.step{display:flex; align-items:center; gap:9px; padding:8px 14px 8px 10px; border-radius:100px;
  background:var(--surface); border:1px solid var(--line); font-size:.775rem; font-weight:550; color:var(--muted); white-space:nowrap;}
.step .n{width:21px; height:21px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center;
  font-size:.66rem; font-weight:700; background:#EDF1F4; color:#7A8F9C; flex:none;}
.step.done{color:var(--ink); border-color:#C9E1D8; background:#F4FAF7;}
.step.done .n{background:var(--allow); color:#fff;}
.step.active{color:var(--ink); border-color:#BFD9E5; background:var(--accent-tint);}
.step.active .n{background:var(--accent); color:#fff;}
.stepper .link{height:1px; flex:1; background:var(--line); min-width:12px;}

/* ---------- verdict ---------- */
.verdict{border:1px solid var(--line); border-radius:var(--r); background:var(--surface); box-shadow:var(--shadow); overflow:hidden;}
.verdict .bar{height:3px; background:var(--tone);}
.verdict .body{display:flex; align-items:center; gap:28px; padding:19px 22px;}
.verdict .lead{flex:1; min-width:0;}
.verdict .k{font-size:.62rem; font-weight:700; letter-spacing:.14rem; text-transform:uppercase; color:var(--faint);}
.verdict .v{font-size:1.62rem; font-weight:750; color:var(--tone); letter-spacing:-.01rem; line-height:1.28; margin-top:2px;}
.verdict .why{font-size:.83rem; color:var(--ink-2); margin:.4rem 0 0; line-height:1.55; max-width:70ch;}
.verdict .meterwrap{flex:0 1 236px; min-width:186px;}
.verdict .mrow{display:flex; align-items:baseline; justify-content:space-between; gap:8px;}
.verdict .score{font-size:1.62rem; font-weight:700; letter-spacing:-.045rem; color:var(--ink); line-height:1.28;}
.verdict .score small{font-size:.78rem; color:var(--faint); font-weight:500; letter-spacing:0;}
.meter{position:relative; height:7px; border-radius:100px; background:#E7ECF0; margin-top:9px; overflow:visible;}
.meter .fill{position:absolute; inset:0 auto 0 0; border-radius:100px; background:var(--tone);}
.meter .tick{position:absolute; top:-3px; bottom:-3px; width:1px; background:#B6C4CD;}
.meter .tick i{position:absolute; top:14px; left:50%; transform:translateX(-50%); font-style:normal;
  font-size:.6rem; color:var(--faint); letter-spacing:.02rem;}
.meter-legend{height:16px;}

/* ---------- signal bars ---------- */
.signals{display:grid; grid-template-columns:repeat(auto-fit,minmax(168px,1fr)); gap:10px; align-items:stretch;}
.signal{background:#FAFCFD; border:1px solid var(--line-soft); border-radius:var(--r-sm); padding:11px 13px 12px; min-width:0;}
.signal .k{display:flex; align-items:baseline; justify-content:space-between; gap:6px;}
.signal .k b{font-size:.735rem; font-weight:600; color:var(--ink-2);}
.signal .k em{font-style:normal; font-size:1.06rem; font-weight:700; color:var(--ink); letter-spacing:-.03rem;}
.signal.hot{background:#FEF8F8; border-color:#F0D9DB;}
.signal.hot .k em{color:var(--block);}
.signal .track{position:relative; height:5px; border-radius:100px; background:#E4EAEE; margin-top:8px;}
.signal .track > span{position:absolute; inset:0 auto 0 0; border-radius:100px; background:#7FA2B4;}
.signal.hot .track > span{background:var(--block);}
.signal .track:after{content:''; position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:#AFC0CA;}
.signal .h{font-size:.665rem; color:var(--faint); margin-top:7px; display:block;}

/* ---------- key/value evidence ---------- */
.kv{display:grid; grid-template-columns:minmax(0,auto) minmax(0,1fr); gap:8px 18px; margin:4px 0 2px;}
.kv dt{font-size:.715rem; color:var(--muted); line-height:1.45; overflow-wrap:anywhere;}
.kv dd{font-size:.75rem; color:var(--ink-2); margin:0; text-align:right; font-weight:550; line-height:1.45;
  overflow-wrap:anywhere;}
.findings{list-style:none; padding:0; margin:2px 0 0;}
.findings li{position:relative; padding:0 0 0 19px; margin:0 0 9px; font-size:.815rem; line-height:1.55; color:var(--ink-2);}
.findings li:last-child{margin-bottom:0;}
.findings li:before{content:''; position:absolute; left:2px; top:.52em; width:6px; height:6px; border-radius:2px; background:#9FB6C2;}
.findings li.policy:before{background:var(--stepup);}

/* ---------- timeline ---------- */
.timeline{margin:6px 0 2px 5px; border-left:1px solid #D5E0E6; padding-left:20px;}
.event{position:relative; padding:0 0 16px;}
.event:last-child{padding-bottom:0;}
.event:before{content:''; position:absolute; width:6px; height:6px; border-radius:50%; left:-23.5px; top:6px;
  background:#A3B7C2; border:2px solid var(--surface); box-sizing:content-box;}
.event.current:before{background:var(--accent); box-shadow:0 0 0 3px var(--accent-tint);}
.event time{font-size:.685rem; color:var(--faint); display:inline-block; min-width:60px;}
.event strong{font-size:.775rem; font-weight:600; color:var(--ink-2);}
.event span{font-size:.7rem; color:var(--faint); display:block; margin:3px 0 0 60px; overflow-wrap:anywhere; line-height:1.45;}

/* ---------- service cards: one grid, one card, equal heights ---------- */
/* Six components divide evenly into three or two, never four, so the column
   count is fixed per breakpoint instead of auto-fitting into an orphan row. */
.servicegrid{display:grid; gap:12px; grid-template-columns:repeat(3,minmax(0,1fr));
  grid-auto-rows:1fr; align-items:stretch;}
.service{background:var(--surface); border:1px solid var(--line); border-radius:var(--r); padding:15px 17px 14px;
  box-shadow:var(--shadow); display:flex; flex-direction:column; gap:8px; min-width:0;}
.service .top{display:flex; align-items:flex-start; justify-content:space-between; gap:10px;}
.service .nm{font-size:.84rem; font-weight:650; color:var(--ink); line-height:1.35; overflow-wrap:anywhere;}
.service .top .pill{flex:none;}
.service p{font-size:.735rem; color:var(--muted); margin:0; line-height:1.5; overflow-wrap:anywhere;}

/* ---------- decision policy bands ---------- */
.bands{display:grid; grid-template-columns:repeat(auto-fit,minmax(132px,1fr)); gap:8px; margin:2px 0 0;}
.band{border:1px solid var(--line); border-radius:var(--r-sm); padding:10px 12px; background:#FBFCFD;
  border-top:3px solid var(--tone); min-width:0;}
.band b{display:block; font-size:.72rem; font-weight:700; letter-spacing:.055rem; text-transform:uppercase;
  color:var(--tone); line-height:1.3;}
.band span{display:block; font-size:.95rem; font-weight:650; color:var(--ink); margin-top:3px; line-height:1.3;}
.band em{display:block; font-style:normal; font-size:.68rem; color:var(--faint); margin-top:2px; line-height:1.4;}
/* Fixed at two tracks: an auto-fit grid leaves the fourth rule alone on its
   own row at most panel widths. */
.rules{display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:9px 18px; margin:2px 0 0;}
.rule{min-width:0;}
.rule b{display:block; font-size:.665rem; font-weight:700; letter-spacing:.075rem; text-transform:uppercase;
  color:var(--faint); line-height:1.4;}
.rule span{display:block; font-size:.78rem; color:var(--ink-2); font-weight:550; margin-top:1px;
  line-height:1.45; overflow-wrap:anywhere;}

/* ---------- evaluation summary card ----------
   This is the strongest single piece of evidence in the release, so it is
   given room: one caption row, a divider, four figures each carrying its own
   denominator, and a closing line that never touches the lower edge. Seed,
   timestamps and provenance live in the expander beneath. */
.hero{background:linear-gradient(135deg,#12283A 0%,#17364A 58%,#1B4356 100%); border-radius:var(--r);
  padding:26px 30px 26px; color:#fff; box-shadow:0 1px 2px rgba(15,30,43,.06), 0 10px 28px rgba(15,30,43,.10);
  height:100%; min-height:250px; display:flex; flex-direction:column; align-items:stretch;
  justify-content:flex-start; min-width:0;}
.hero > *{max-width:100%;}
.hero .cap{display:flex; align-items:center; justify-content:space-between; gap:16px; min-height:24px;}
.hero .eyebrow{color:#7FB6C9; font-size:.645rem; font-weight:700; letter-spacing:.15rem; text-transform:uppercase;}
.hero .lock{flex:none; display:inline-flex; align-items:center; gap:.42rem; font-size:.6rem; font-weight:700;
  letter-spacing:.11rem; text-transform:uppercase; color:#CFE6EE; background:rgba(255,255,255,.1);
  border:1px solid rgba(255,255,255,.22); border-radius:100px; padding:4px 11px; white-space:nowrap;}
.hero .lock:before{content:''; width:5px; height:5px; border-radius:50%; background:#6FC0D6; flex:none;}
.hero h3{color:#fff!important; margin:.7rem 0 0!important; font-size:1.02rem!important; line-height:1.4!important;
  font-weight:600!important;}
/* Four fixed tracks, dropping to a balanced 2x2 rather than auto-fitting: an
   auto-fit grid strands the fourth figure alone on its own row at exactly the
   widths this card is usually viewed at. */
.hero .figures{display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:22px 20px;
  width:100%; margin-top:26px; padding-top:24px; border-top:1px solid rgba(255,255,255,.16);}
.hero .fig{min-width:0;}
.hero .fig b{display:block; font-size:1.72rem; font-weight:680; letter-spacing:-.045rem; color:#fff;
  line-height:1.15; overflow-wrap:anywhere;}
.hero .fig span{display:block; font-size:.605rem; letter-spacing:.1rem; text-transform:uppercase; color:#8FB0BF;
  margin-top:7px; line-height:1.4; overflow-wrap:anywhere;}
/* The denominator sits with its metric: 100% precision is not 100% accuracy. */
.hero .fig em{display:block; font-style:normal; font-size:.685rem; color:#7C9BAB; margin-top:9px;
  line-height:1.45; overflow-wrap:anywhere;}
.hero .foot{color:#8FB0BF; font-size:.72rem; margin:26px 0 0; padding-top:0; line-height:1.5;}

/* Streamlit collapses a markdown container holding a single block element by
   pulling 16px off its bottom margin. Every design-system block is that shape,
   which is why the last row of a card kept ending up against the lower border.
   Neutralise it for the blocks that close a card, and leave it in place for the
   heading blocks where the tightening is wanted. */
[data-testid="stMain"] [data-testid="stMarkdownContainer"]:has(> .panel-foot),
[data-testid="stMain"] [data-testid="stMarkdownContainer"]:has(> .kv),
[data-testid="stMain"] [data-testid="stMarkdownContainer"]:has(> .timeline),
[data-testid="stMain"] [data-testid="stMarkdownContainer"]:has(> .findings),
[data-testid="stMain"] [data-testid="stMarkdownContainer"]:has(> .notes){margin-bottom:0!important;}

/* ---------- panel footer ----------
   A summary strip pinned to the base of a card. Two panels side by side are
   held to the same height, so the shorter one ends on something useful rather
   than on an empty rectangle. */
.panel-foot{display:grid; grid-template-columns:repeat(auto-fit,minmax(126px,1fr)); gap:9px 16px;
  margin-top:18px; padding:16px 0 4px; border-top:1px solid var(--line-soft);}
.panel-foot .item{display:flex; align-items:baseline; gap:8px; font-size:.715rem; color:var(--muted);
  line-height:1.45; min-width:0;}
.panel-foot .item:before{content:''; width:5px; height:5px; border-radius:1px; background:#AEC0CB; flex:none;
  position:relative; top:-1px;}
.panel-foot .cap{grid-column:1/-1; font-size:.615rem; font-weight:700; letter-spacing:.13rem;
  text-transform:uppercase; color:#93A5B1; margin-bottom:2px;}
[class*="st-key-panel_document"] > div{display:flex; flex-direction:column;}
[class*="st-key-panel_document"] [data-testid="stElementContainer"]:has(.panel-foot){margin-top:auto;}

/* ---------- limitation notes ---------- */
.notes{list-style:none; padding:0; margin:0;}
.notes li{position:relative; padding:0 0 0 17px; margin:0 0 8px; font-size:.775rem; line-height:1.55; color:var(--ink-2);}
.notes li:last-child{margin-bottom:0;}
.notes li:before{content:''; position:absolute; left:1px; top:.55em; width:7px; height:1.5px; background:#B6C6D0;}

/* ---------- controls ---------- */
/* ---------- form controls ----------
   Streamlit paints a 1px border in white on a white card, so values read as
   text floating in space. Every control gets the same visible boundary, fill,
   height and focus treatment so a record looks like a form. */
[data-testid="stWidgetLabel"] p{font-size:.715rem; font-weight:600; color:#5A7080;
  letter-spacing:.03em; text-transform:uppercase;}
/* Streamlit lets the tooltip wrapper grow and right-aligns the icon, which
   strands a question mark in the middle of a form row. Pin it to the label.
   Emotion injects its own class rules after this sheet, so these need to win
   on specificity rather than order. */
[data-testid="stMain"] label[data-testid="stWidgetLabel"]{align-items:center!important; gap:5px!important;}
[data-testid="stMain"] label[data-testid="stWidgetLabel"] > div:last-child{flex:0 0 auto!important;}
[data-testid="stMain"] label[data-testid="stWidgetLabel"] [data-testid="stTooltipHoverTarget"]{
  justify-content:flex-start!important;}
[data-testid="stMain"] label[data-testid="stWidgetLabel"] [data-testid="stTooltipIcon"] svg{color:#9DAFBA;}
[data-testid="stMain"] [data-baseweb="input"],
[data-testid="stMain"] [data-baseweb="textarea"],
[data-testid="stMain"] [data-baseweb="select"] > div:first-child{
  background:var(--field)!important; border:1px solid var(--field-line)!important;
  border-radius:var(--r-sm)!important; min-height:40px; width:100%;
  transition:border-color .12s ease, box-shadow .12s ease, background .12s ease;}
/* Date and number controls carry extra inner chrome; hold them to one height
   and one width so a row of fields reads as a single rhythm. The number
   stepper sits outside the bordered box by default, leaving a short field
   beside detached buttons, so the boundary moves to the outer container. */
[data-testid="stMain"] [data-testid="stDateInput"] [data-baseweb="input"]{min-height:40px;}
[data-testid="stMain"] [data-testid="stNumberInput"] > div{
  display:flex; align-items:stretch; width:100%; min-height:40px;
  background:var(--field); border:1px solid var(--field-line); border-radius:var(--r-sm);
  transition:border-color .12s ease, box-shadow .12s ease, background .12s ease;}
[data-testid="stMain"] [data-testid="stNumberInput"] > div:hover{border-color:var(--field-hover); background:#FFFFFF;}
[data-testid="stMain"] [data-testid="stNumberInput"] > div:focus-within{
  border-color:var(--accent); background:#FFFFFF; box-shadow:0 0 0 3px rgba(28,110,140,.13);}
[data-testid="stMain"] [data-testid="stNumberInput"] [data-baseweb="input"]{
  flex:1 1 auto; min-height:38px; border:0!important; background:transparent!important; box-shadow:none!important;}
[data-testid="stMain"] [data-testid="stNumberInput"],
[data-testid="stMain"] [data-testid="stDateInput"],
[data-testid="stMain"] [data-testid="stTextInput"],
[data-testid="stMain"] [data-testid="stSelectbox"]{width:100%;}
[data-testid="stMain"] [data-baseweb="input"]:hover,
[data-testid="stMain"] [data-baseweb="select"] > div:first-child:hover{
  border-color:var(--field-hover)!important; background:#FFFFFF!important;}
[data-testid="stMain"] [data-baseweb="input"]:focus-within,
[data-testid="stMain"] [data-baseweb="select"] > div:first-child:focus-within{
  border-color:var(--accent)!important; background:#FFFFFF!important;
  box-shadow:0 0 0 3px rgba(28,110,140,.13)!important;}
/* Inner wrappers must not repaint their own surface over the control. */
[data-testid="stMain"] [data-baseweb="base-input"],
[data-testid="stMain"] [data-baseweb="input"] > div{background:transparent!important; border:0!important;}
[data-testid="stMain"] input,[data-testid="stMain"] textarea{
  background:transparent!important; font-size:.82rem; color:var(--ink);}
[data-testid="stMain"] [data-testid="stNumberInputStepUp"],
[data-testid="stMain"] [data-testid="stNumberInputStepDown"]{background:transparent; border-left:1px solid var(--line-soft);}
/* Read-only value rows keep the same rhythm without pretending to be editable. */
.fieldset{display:grid; gap:10px 14px; margin:2px 0 0;}
/* A primary button is a dark fill, so its label is forced light in every state.
   Streamlit's own hover and active rules were repainting the text dark, which
   left a readable-looking button with an invisible label. */
[data-testid="stBaseButton-primary"]{background:var(--accent); border-color:var(--accent);
  color:#FFFFFF!important; font-weight:600;}
[data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primary"] div,
[data-testid="stBaseButton-primary"] span{color:#FFFFFF!important;}
[data-testid="stBaseButton-primary"]:hover:not(:disabled),
[data-testid="stBaseButton-primary"]:active:not(:disabled),
[data-testid="stBaseButton-primary"]:focus:not(:disabled){
  background:var(--accent-dark)!important; border-color:var(--accent-dark)!important; color:#FFFFFF!important;}
[data-testid="stBaseButton-primary"]:focus-visible{outline:2px solid #6FC0D6; outline-offset:2px;}
/* Disabled is a flat, muted control with legible text, never dark on dark. */
[data-testid="stMain"] button:disabled, [data-testid="stMain"] button[disabled]{
  background:#EDF1F4!important; border-color:#DCE4E9!important; color:#8496A2!important;
  box-shadow:none!important; opacity:1!important; cursor:not-allowed;}
[data-testid="stMain"] button:disabled p, [data-testid="stMain"] button[disabled] p,
[data-testid="stMain"] button:disabled span, [data-testid="stMain"] button[disabled] span{
  color:#8496A2!important;}
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button{border-radius:var(--r-sm); font-weight:550; min-height:38px;}
[data-testid="stFileUploaderDropzone"]{background:#F8FAFB; border:1px dashed #C6D5DE; border-radius:var(--r-sm); padding:14px 16px;}
[data-testid="stFileUploaderDropzone"] button{min-height:33px;}
[data-testid="stExpander"]{border:1px solid var(--line); border-radius:var(--r-sm); background:var(--surface); box-shadow:none;}
[data-testid="stExpander"] summary{font-size:.775rem; color:#4E6876; min-height:42px;}
[data-testid="stExpander"] summary p{font-size:.775rem;}
[data-testid="stDataFrame"]{border:1px solid var(--line); border-radius:var(--r-sm); overflow:hidden;}
[data-testid="stTabs"] button[role="tab"]{font-size:.8rem; font-weight:550; color:var(--muted);}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--accent-dark);}
[data-testid="stElementContainer"]:has(.ghost){display:none;}
[data-testid="stProgress"] > div > div > div{background:var(--accent);}
.footer{border-top:1px solid var(--line); padding-top:14px; margin-top:2.2rem; font-size:.66rem; color:#8496A2; letter-spacing:.015rem;
  display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap;}

@media(max-width:1300px){
  .hero .figures{grid-template-columns:repeat(2,minmax(0,1fr)); gap:22px 26px;}
}
@media(max-width:1240px){
  [data-testid="stMain"] .block-container{padding:2rem 1.5rem 2.5rem;}
}
@media(max-width:1100px){
  .page-head{flex-wrap:wrap; gap:10px;} .page-head .aside{text-align:left; white-space:normal;}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-panel_findings_"]){flex-wrap:wrap;}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-panel_findings_"]) > [data-testid="stColumn"]{flex:1 1 100%!important; min-width:100%!important;}

  .verdict .body{flex-wrap:wrap; gap:16px;} .verdict .meterwrap{flex-basis:100%;}
  .kv dd{text-align:left;}
}
@media(max-width:1000px){
  .servicegrid{grid-template-columns:repeat(2,minmax(0,1fr));}
}
@media(max-width:900px){
  .statgrid{grid-template-columns:repeat(2,minmax(0,1fr));}
  .servicegrid{grid-template-columns:minmax(0,1fr);}
  /* Streamlit keeps columns side by side below its own breakpoint; let them stack. */
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
  [data-testid="stColumn"]{flex:1 1 100%!important; min-width:100%!important;}
}
@media(max-width:760px){
  [data-testid="stMain"] .block-container{padding:1.35rem 1rem 2rem;}
  h1{font-size:1.6rem!important;} .page-head{flex-wrap:wrap; gap:10px;} .page-head .aside{text-align:left;}
  .stepper{flex-wrap:wrap; gap:7px;} .stepper .link{display:none;}
  .kv{grid-template-columns:minmax(0,1fr);} .kv dd{margin-bottom:4px;}
}
</style>
"""


def styles():
    st.markdown(CSS, unsafe_allow_html=True)


def _tone_of(decision):
    return COLORS.get(decision, MUTED)


def brandmark():
    st.markdown(
        '<div class="brandmark"><div class="glyph"></div><div class="wordmark">'
        '<b>Identity Assurance</b><span>Fraud intelligence</span></div></div>',
        unsafe_allow_html=True)


def rail_label(text):
    st.markdown(f'<div class="rail-label">{escape(text)}</div>', unsafe_allow_html=True)


def rail_health(label, state):
    """One component row: name, the state in words, then the colour.

    A dot on its own cannot distinguish a loaded model from one that is only
    ready to load, which is exactly the difference an operator needs.
    """
    word = capability_label(state)
    cls = {"Available": "", "Active": "", "Degraded": "warn", "Standby": "idle",
           "Simulated": "idle"}.get(word, "off")
    st.markdown(f'<div class="rail-health"><span class="nm">{escape(label)}</span>'
                f'<span class="st">{escape(word)}</span>'
                f'<span class="rail-dot {cls}" title="{escape(word)}"></span></div>', unsafe_allow_html=True)


def rail_footer(text):
    st.markdown(f'<div class="rail-foot">{escape(text)}</div>', unsafe_allow_html=True)


def header(eyebrow, title, lede="", aside_html=""):
    st.markdown(
        f'<div class="page-head"><div><div class="eyebrow">{escape(eyebrow)}</div>'
        f'<h1>{escape(title)}</h1><p class="lede">{escape(lede)}</p></div>'
        f'<div class="aside">{aside_html}</div></div>', unsafe_allow_html=True)


def pill(text, kind="ok"):
    cls = {"ok": "", "warn": "warn", "off": "off", "info": "info"}.get(kind, "")
    return f'<span class="pill {cls}">{escape(text)}</span>'


# Detectors report readiness in their own vocabulary. The product speaks about
# capability instead: "Ready" beside a face matcher reads as "this face has been
# verified", which is a verdict, not a service state.
CAPABILITY_WORDS = {"Ready": "Available", "Degraded": "Degraded", "Standby": "Standby",
                    "Simulated": "Simulated", "Unavailable": "Unavailable", "Active": "Active"}


def capability_label(state):
    """Display word for a component state, in capability rather than verdict terms."""
    return CAPABILITY_WORDS.get(str(state), str(state))


def state_kind(state):
    """Map a component state to a pill tone. Standby is normal, not impaired."""
    return {"Ready": "ok", "Available": "ok", "Active": "ok", "Degraded": "warn",
            "Standby": "info", "Simulated": "info"}.get(str(state), "off")


def status_pill(state):
    word = capability_label(state)
    return pill(word, state_kind(word))


def panel_head(title, note="", badge_html=""):
    """Card heading. ``badge_html`` carries an already-built pill, not free text."""
    tail = badge_html or f'<span class="note">{escape(note)}</span>'
    st.markdown(f'<div class="panel-head"><span class="title">{escape(title)}</span>'
                f'{tail}</div>', unsafe_allow_html=True)


def section_rule(text):
    st.markdown(f'<div class="section-rule"><span class="txt">{escape(text)}</span>'
                '<span class="ln"></span></div>', unsafe_allow_html=True)


def stat_row(items):
    """items: (label, value, hint, tone-key). Rendered as one responsive grid."""
    tones = {"allow": COLORS["ALLOW"], "stepup": COLORS["STEP-UP"], "block": COLORS["BLOCK"],
             "accent": ACCENT, "neutral": "#9FB2BE"}
    cards = "".join(
        f'<div class="stat" style="--tone:{tones.get(tone, tones["neutral"])}">'
        f'<span class="k">{escape(str(label))}</span><span class="v">{escape(str(value))}</span>'
        f'<span class="h">{escape(str(hint))}</span></div>'
        for label, value, hint, tone in items)
    # No inline column count: the grid auto-fits so a six-stat row reflows on a
    # laptop instead of squeezing every card past its text.
    st.markdown(f'<div class="statgrid">{cards}</div>', unsafe_allow_html=True)


def stepper(steps):
    """steps: (label, state) where state is done / active / idle."""
    parts = []
    for index, (label, state) in enumerate(steps, 1):
        mark = "✓" if state == "done" else str(index)
        parts.append(f'<div class="step {state if state != "idle" else ""}">'
                     f'<span class="n">{mark}</span>{escape(label)}</div>')
    st.markdown('<div class="stepper">' + '<span class="link"></span>'.join(parts) + '</div>',
                unsafe_allow_html=True)


def risk_meter(risk, tone, allow_max=34, step_up_max=69):
    width = max(0.0, min(100.0, float(risk)))
    return (f'<div class="meter"><span class="fill" style="width:{width:.2f}%"></span>'
            f'<span class="tick" style="left:{allow_max + 1}%"><i>{allow_max + 1}</i></span>'
            f'<span class="tick" style="left:{step_up_max + 1}%"><i>{step_up_max + 1}</i></span></div>'
            '<div class="meter-legend"></div>')


def verdict_banner(row, allow_max=34, step_up_max=69):
    decision = row.get("decision", "STEP-UP")
    tone = _tone_of(decision)
    risk = float(row.get("total_risk") or 0)
    st.markdown(
        f'<div class="verdict" style="--tone:{tone}"><div class="bar"></div><div class="body">'
        f'<div class="lead"><div class="k">Operational decision</div><div class="v">{escape(decision)}</div>'
        f'<p class="why">{escape(str(top_reason(row)))}</p></div>'
        f'<div class="meterwrap"><div class="mrow"><span class="k">Fraud risk</span>'
        f'<span class="score">{risk:.0f}<small> / 100</small></span></div>'
        f'{risk_meter(risk, tone, allow_max, step_up_max)}</div></div></div>', unsafe_allow_html=True)
    if row.get("policy_reasons") and row.get("decision") != row.get("risk_decision"):
        st.caption(f"Risk decision {row.get('risk_decision', '—')} raised to {decision} by the verification "
                   "completeness policy. Fraud risk is unchanged.")


def signal_bars(row, threshold=50):
    cells = []
    for label, key in MODULES:
        value = float(row.get(key) or 0)
        hot = value >= threshold
        cells.append(
            f'<div class="signal {"hot" if hot else ""}"><div class="k"><b>{escape(label)}</b>'
            f'<em>{value:.0f}</em></div>'
            f'<div class="track"><span style="width:{max(0, min(100, value)):.2f}%"></span></div>'
            f'<span class="h">{"Above" if hot else "Below"} suspicion threshold {threshold}</span></div>')
    st.markdown('<div class="signals">' + "".join(cells) + '</div>', unsafe_allow_html=True)


def findings(reasons, policy_reasons=()):
    policy = {str(item) for item in policy_reasons}
    items = "".join(
        f'<li class="{"policy" if raw in policy else ""}">{escape(text)}</li>'
        for raw, text in reasons)
    st.markdown(f'<ul class="findings">{items}</ul>', unsafe_allow_html=True)


def key_values(pairs):
    body = "".join(f"<dt>{escape(str(k))}</dt><dd>{escape(str(v))}</dd>" for k, v in pairs)
    st.markdown(f'<dl class="kv">{body}</dl>', unsafe_allow_html=True)


def panel_footer(caption, items):
    """Closing strip for a card: a small caption and a few short items."""
    body = "".join(f'<div class="item">{escape(str(item))}</div>' for item in items)
    st.markdown(f'<div class="panel-foot"><span class="cap">{escape(str(caption))}</span>{body}</div>',
                unsafe_allow_html=True)


def notes(items):
    body = "".join(f"<li>{escape(str(item))}</li>" for item in items)
    st.markdown(f'<ul class="notes">{body}</ul>', unsafe_allow_html=True)


def service_card(name, detail, state):
    st.markdown(f'<div class="service"><div class="top"><span class="nm">{escape(name)}</span>'
                f'{status_pill(state)}</div><p>{escape(detail)}</p></div>', unsafe_allow_html=True)


def service_grid(components):
    """One responsive grid of identical health cards, so all six match exactly.

    components: (name, state, detail). A grid keeps the cards the same height
    and lets them reflow, which Streamlit columns cannot do on their own.
    """
    cards = "".join(
        f'<div class="service"><div class="top"><span class="nm">{escape(str(name))}</span>'
        f'{status_pill(str(state))}</div><p>{escape(str(detail))}</p></div>'
        for name, state, detail in components)
    # capability_label is applied inside status_pill, so a detector that reports
    # "Ready" is shown as "Available" without the detector changing vocabulary.
    st.markdown(f'<div class="servicegrid">{cards}</div>', unsafe_allow_html=True)


def policy_bands(bands, rules=()):
    """Decision thresholds as a scannable strip, with supporting rules beneath.

    bands: (label, range_text, note, tone-key). rules: (label, value).
    """
    tones = {"allow": COLORS["ALLOW"], "stepup": COLORS["STEP-UP"], "block": COLORS["BLOCK"]}
    cells = "".join(
        f'<div class="band" style="--tone:{tones.get(tone, ACCENT)}"><b>{escape(str(label))}</b>'
        f'<span>{escape(str(value))}</span><em>{escape(str(note))}</em></div>'
        for label, value, note, tone in bands)
    st.markdown(f'<div class="bands">{cells}</div>', unsafe_allow_html=True)
    if rules:
        body = "".join(f'<div class="rule"><b>{escape(str(label))}</b>'
                       f'<span>{escape(str(value))}</span></div>' for label, value in rules)
        st.markdown(f'<div class="rules">{body}</div>', unsafe_allow_html=True)


def hero(eyebrow, title, figures, footnote="", badge=""):
    """Evaluation summary card.

    ``figures`` is (label, value) or (label, value, denominator). The
    denominator is what stops a headline percentage from being read as overall
    accuracy, so it is rendered with the metric rather than hidden in a note.
    """
    cells = []
    for item in figures:
        label, value = item[0], item[1]
        hint = item[2] if len(item) > 2 else ""
        detail = f"<em>{escape(str(hint))}</em>" if hint else ""
        cells.append(f'<div class="fig"><b>{escape(str(value))}</b>'
                     f'<span>{escape(str(label))}</span>{detail}</div>')
    mark = f'<span class="lock">{escape(str(badge))}</span>' if badge else ""
    heading = f"<h3>{escape(title)}</h3>" if title else ""
    tail = f'<p class="foot">{escape(str(footnote))}</p>' if footnote else ""
    st.markdown(f'<div class="hero"><div class="cap"><span class="eyebrow">{escape(eyebrow)}</span>{mark}</div>'
                f'{heading}<div class="figures">{"".join(cells)}</div>{tail}</div>',
                unsafe_allow_html=True)


_FILE_SUFFIX = (r"pt|pth|db|sqlite3?|json|csv|py|zip|log|txt|md|toml|ya?ml|"
                r"jpe?g|png|webp|tiff?|bmp")
_HOST_DETAIL = re.compile(
    r"""(?xi)
    [A-Za-z]:[\\/][^\r\n)\]}'"<>|]*                 # C:\... including spaces in folder names
  | (?:\.{0,2}[\\/])?(?:[\w.\-]+[\\/])+[\w.\-]+\.(?:""" + _FILE_SUFFIX + r""")\b
  | \bpython(?:3(?:\.\d+)?)?\s+-m\s+[\w.]+          # CLI invocation
  | \b(?:Python|SQLite|torch|streamlit)\s+v?\d+(?:\.\d+)+   # component versions
    """)


def safe_text(value, fallback="Details withheld"):
    """Strip host filesystem paths, CLI commands and runtime versions from display.

    Runtime strings such as a loader's failure reason can carry the developer's
    directory layout. Nothing machine-specific belongs on an analyst's screen, so
    those fragments are replaced rather than relocated to another panel.
    """
    text = _HOST_DETAIL.sub("…", str(value or "")).strip(" ·-—;,")
    text = re.sub(r"\s{2,}", " ", text)
    text = re.sub(r"\(\s*…\s*\)|\[\s*…\s*\]", "", text).strip(" ·-—;,")
    return text or fallback


def concise_reason(reason):
    """Translate stored evidence for display; originals remain in technical details."""
    text = str(reason or "No elevated fraud risk observed.")
    if text.startswith("Face verification unavailable"):
        return "Face verification unavailable; additional identity review required."
    if text.startswith("Document verification unavailable"):
        return "Document verification unavailable; readable document required."
    if text.startswith("Exact document SHA-256 reused by"):
        match = re.search(r"reused by (\d+)", text)
        if match:
            count = int(match.group(1))
            return f"Exact document reused across {count} other {'identity' if count == 1 else 'identities'}."
    if text.startswith("Visually similar document under another user ID"):
        return "Similar document found under another identity; review linked activity."
    if text.startswith("No identity consistency or reuse threshold exceeded"):
        return "No identity inconsistencies or elevated reuse observed."
    if text.startswith("Observed ") and "no credential threshold exceeded" in text:
        return text.split(";", 1)[0].replace("Observed ", "").replace("device usernames", "device accounts") + "; no elevated credential activity."
    if text.startswith("No descriptive/EXIF metadata found"):
        return "Document metadata absent; weak risk signal."
    if text.startswith("Editing-software metadata observed"):
        return "Image editing metadata detected; review document."
    if text.startswith("Image could not be safely decoded"):
        return "Document image unreadable; a new upload is required."
    if text.startswith("CNN-only document signal capped"):
        return "Document model signal held below denial pending corroborating evidence."
    if text.startswith("Document model forged probability"):
        return text.replace("Document model forged probability", "Document forgery probability").split(";", 1)[0] + "."
    if text.startswith("Face cosine similarity"):
        return text.split(";", 1)[0].replace("Face cosine similarity", "Face similarity") + "."
    if text.startswith("Liveness ACTIVE challenge-response:"):
        return text.split(";", 1)[0].replace("Liveness ACTIVE challenge-response:", "Liveness (active challenge):") + "."
    if text.startswith("Liveness SIMULATED"):
        state = text.split(";", 1)[0].split(":", 1)[-1].strip()
        return f"Liveness (simulated): {state}."
    if text.startswith("Decoded ") and "no configured metadata warnings" in text:
        return "Document readable; no metadata warnings."
    if text.startswith("Declared age "):
        text = re.sub(r" as of \d{4}-\d{2}-\d{2}.*", "", text).replace("DOB-derived age", "age from birth date")
    if text.startswith("Document date inconsistency"):
        return text.replace("Document date inconsistency: ", "Document dates: ", 1)
    text = re.sub(r" \(threshold > [^)]+\)", "", text)
    text = text.replace(" distinct user IDs", " identities").replace(" distinct usernames", " accounts")
    text = text.replace(" in the last ", " in ")
    # Runtime diagnostics can contain OS paths or commands. The original is retained.
    if re.search(r"[A-Za-z]:[\\/]", text) or "python -m " in text:
        return "Verification component unavailable; review technical details."
    return text


def liveness_label(row):
    """Render source-authoritative mode without rewriting historical evidence.

    Legacy replay rows received a simulated_upload migration default. Source
    still identifies their actual provenance, including on retained final rows.
    """
    mode = row.get("liveness_mode") or "simulated_upload"
    if row.get("source") == "replay":
        mode = "simulated_replay"
    elif row.get("source") == "demo":
        mode = "simulated_demo"
    return f"{row.get('liveness_state') or 'UNAVAILABLE'} · {mode.replace('_', ' ')}"


def top_reason(row):
    policy = row.get("policy_reasons") or []
    if policy and row.get("decision") != row.get("risk_decision"):
        return concise_reason(policy[0])
    return concise_reason((row.get("reasons") or ["No elevated fraud risk observed."])[0])


def timeline(rows):
    if not rows:
        st.caption("No related activity in the evidence windows.")
        return
    parts = ['<div class="timeline">']
    for row in rows[-10:]:
        relation = str(row.get("relationship") or row.get("relation") or row.get("match_type") or "")
        current = relation == "current attempt"
        login = "Successful login" if row.get("login_success") else "Failed login"
        label = str(row.get("username") or row.get("user_id") or "Unknown identity")
        title = "Current attempt" if current else login
        stamp = str(row.get("timestamp", ""))
        # Linked activity can contain generated replay events.  Showing the
        # date beside the time keeps an August event from looking like a live
        # action that happened moments ago.
        short_stamp = stamp.replace("T", " ")[:19] if stamp else "—"
        time_kind = "Event time" if row.get("source") == "replay" else "Attempt time"
        context = " · ".join(str(value) for value in
                             (row.get("ip_address"), row.get("device_id"), None if current else relation) if value)
        parts.append(f'<div class="event {"current" if current else ""}">'
                     f'<time title="{escape(time_kind)}: {escape(stamp)} UTC">{escape(short_stamp)}</time>'
                     f'<strong>{escape(title)} — {escape(label)}</strong><span>{escape(context)}</span></div>')
    st.markdown("".join(parts) + "</div>", unsafe_allow_html=True)


def chart_layout(fig, height=250):
    fig.update_layout(height=height, margin=dict(l=6, r=10, t=12, b=6), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Source Sans Pro, system-ui, sans-serif", color=MUTED, size=11),
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#DDE5E9", font_color=INK),
                      showlegend=False, xaxis=dict(showgrid=False),
                      yaxis=dict(gridcolor="#EAF0F3", zeroline=False))
    return fig


def decision_chart(rows):
    counts = {name: sum(r.get("decision") == name for r in rows) for name in COLORS}
    fig = go.Figure(go.Bar(y=list(counts), x=list(counts.values()), orientation="h",
                           marker_color=list(COLORS.values()), text=list(counts.values()),
                           textposition="outside", width=.55,
                           hovertemplate="%{y}<br>%{x} attempts<extra></extra>"))
    fig.update_xaxes(range=[0, max(1, max(counts.values())) * 1.22], showgrid=True, gridcolor="#EAF0F3")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return chart_layout(fig, 190)


def risk_chart(rows):
    frame = pd.DataFrame(rows)
    fig = go.Figure()
    if not frame.empty:
        frame = frame.sort_values("timestamp")
        fig.add_trace(go.Scatter(x=frame.timestamp, y=frame.total_risk, mode="markers",
                                 marker=dict(size=6, opacity=.85,
                                             color=[COLORS.get(x, "#7A8F9C") for x in frame.decision]),
                                 hovertemplate="%{x}<br>Risk %{y:.0f}<extra></extra>"))
    fig.add_hrect(y0=70, y1=105, fillcolor=COLORS["BLOCK"], opacity=.045, line_width=0)
    fig.add_hrect(y0=35, y1=70, fillcolor=COLORS["STEP-UP"], opacity=.05, line_width=0)
    fig.add_hline(y=70, line_dash="dot", line_color="#D4AEB1")
    fig.add_hline(y=35, line_dash="dot", line_color="#DDCBA9")
    fig.update_yaxes(range=[-3, 105], title="Fraud risk")
    return chart_layout(fig, 190)


def confusion_chart(view):
    matrix = view.get("confusion_matrix", [[0, 0], [0, 0]])
    if isinstance(matrix, dict):
        matrix = [[matrix.get("tn", 0), matrix.get("fp", 0)], [matrix.get("fn", 0), matrix.get("tp", 0)]]
    fig = go.Figure(go.Heatmap(z=matrix, x=["No action", "Intervened"], y=["Legitimate", "Fraud"],
                               text=matrix, texttemplate="%{text}", textfont={"size": 19}, showscale=False,
                               colorscale=[[0, "#F1F5F7"], [1, "#2A7A94"]], xgap=6, ygap=6,
                               hovertemplate="Actual %{y}<br>%{x}<br>%{z} attempts<extra></extra>"))
    chart_layout(fig, 236)
    fig.update_yaxes(autorange="reversed", title="", showgrid=False)
    fig.update_xaxes(title="")
    return fig


def attack_chart(per_attack):
    rows = [r for r in per_attack if r.get("support")]
    labels = [ATTACK_LABELS.get(r["attack_type"], r["attack_type"]) for r in rows]
    values = [r.get("recall", 0) for r in rows]
    fig = go.Figure(go.Bar(y=labels, x=values, orientation="h", width=.58,
                           marker_color=[ACCENT if v >= .75 else "#5E93AB" if v >= .5 else "#9DB6C2" for v in values],
                           text=[f"{v:.0%}" for v in values], textposition="outside",
                           customdata=[[r.get("detected", 0), r.get("support", 0)] for r in rows],
                           hovertemplate="%{y}<br>%{customdata[0]} of %{customdata[1]} detected<extra></extra>"))
    chart_layout(fig, 236)
    fig.update_xaxes(range=[0, 1.16], tickformat=".0%", showgrid=True, gridcolor="#EAF0F3")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return fig
