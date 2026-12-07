"""Logos and names shared by the web app and the exported files. Replace the files in assets/ to re-brand."""
import base64
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
POLICE_NAME = "Punjab Police"
COMPANY_NAME = "Arcana Info"
TITLE = "Police & Law document assistant"
NAVY, RED, PURPLE = "#2E3192", "#ED1C24", "#6C2FFF"  # blue and red from the crest, purple from Arcana
# name: (file, width / height)
LOGOS = {"police": ("punjab_police.png", 1.0), "arcana": ("arcana.png", 720 / 232)}


def logo_path(name):
    """The logo file, or None if it is missing: a missing picture must never stop an answer or an export."""
    path = ASSETS / LOGOS[name][0]
    return path if path.is_file() else None


def aspect(name):
    return LOGOS[name][1]


def data_uri(name):
    path = logo_path(name)
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode()}" if path else ""


def header_html():
    """The banner at the top of the web page: crest, title, Arcana logo, and a red-blue-purple rule."""
    police = f'<img src="{data_uri("police")}" alt="{POLICE_NAME} logo" class="crest">' if logo_path("police") else ""
    company = f'<img src="{data_uri("arcana")}" alt="{COMPANY_NAME} logo" class="company">' if logo_path("arcana") else ""
    return f"""<style>
.brand {{background:#ffffff; border:1px solid #e6e8f0; border-radius:16px; overflow:hidden;
         box-shadow:0 4px 18px rgba(30,32,100,0.08); margin-bottom:8px;}}
.brand-row {{display:flex; align-items:center; gap:20px; padding:18px 26px; flex-wrap:wrap;}}
.brand .crest {{width:84px; height:84px;}}
.brand-text {{flex:1; min-width:240px;}}
.brand-title {{font-size:1.75rem; font-weight:700; color:{NAVY}; line-height:1.2;}}
.brand-sub {{font-size:0.95rem; color:#5b6072; margin-top:4px;}}
.brand-partner {{text-align:right;}}
.brand-partner span {{display:block; font-size:0.68rem; letter-spacing:0.14em; color:#8a8fa3; margin-bottom:4px;}}
.brand .company {{width:160px;}}
.brand-rule {{height:5px; background:linear-gradient(90deg,{RED} 0%,{NAVY} 50%,{PURPLE} 100%);}}
</style>
<div class="brand">
  <div class="brand-row">
    {police}
    <div class="brand-text">
      <div class="brand-title">{TITLE.replace("&", "&amp;")}</div>
      <div class="brand-sub">{POLICE_NAME} &middot; Answers from police and legal documents, with sources</div>
    </div>
    <div class="brand-partner"><span>POWERED BY</span>{company}</div>
  </div>
  <div class="brand-rule"></div>
</div>"""
