"""
Dashboard Klasifikasi Motif Batik Indonesia
CNN (MobileNetV2, Transfer Learning) + Explainable AI (Grad-CAM)
==================================================================
Penelitian tesis Magister Sistem Informasi
Fakultas Sekolah Pascasarjana, Universitas Diponegoro
Peneliti : Munasyifa Alfiah (NIM 30000325410018)

Cara menjalankan:
    streamlit run app.py

File yang dibutuhkan di folder models/:
    model_batik_final.weights.h5   -> bobot model 18 kelas (model.save_weights)
    class_names.json               -> daftar 18 nama kelas, urutan sama dengan saat training

File opsional:
    motif_info.json                -> keterangan singkat tiap motif (asal & deskripsi)
"""

import base64
import html
import io
import json
import math
import os
from functools import lru_cache
from urllib.parse import quote

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ----------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------
IMG_SIZE = 224  # HARUS SAMA dengan IMG_SIZE saat training
EXPECTED_NUM_CLASSES = 18
WEIGHTS_PATH = os.path.join("models", "model_batik_final.weights.h5")
CLASS_NAMES_PATH = os.path.join("models", "class_names.json")
MOTIF_INFO_PATH = "motif_info.json"
UNDIP_LOGO_PATH = os.path.join("assets", "logo_undip.png")

RESEARCHER = "Munasyifa Alfiah"
NIM = "30000325410018"
PROGRAM = "Magister Sistem Informasi"
FACULTY = "Fakultas Sekolah Pascasarjana"
UNIVERSITY = "Universitas Diponegoro"
THESIS_TITLE = "Klasifikasi Motif Batik Indonesia Menggunakan Metode CNN dan Explainable AI"

# Hasil pengujian (sesuai abstrak tesis)
ACC_BEFORE, LOSS_BEFORE = "80,74%", "0,8227"
ACC_AFTER, LOSS_AFTER = "83,33%", "0,7471"

def make_favicon(size: int = 128):
    """Ikon tab browser: medali batik emas di atas kotak navy (digambar dengan PIL)."""
    try:
        k = 4
        S = size * k
        img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, S - 1, S - 1], radius=S // 4, fill=(20, 48, 79, 255))
        c = S / 2
        all_pts = []
        for angle in range(0, 360, 45):
            a = math.radians(angle)
            pts = []
            for t in range(0, 361, 10):
                x = 0.085 * S * math.cos(math.radians(t))
                y = -0.26 * S + 0.19 * S * math.sin(math.radians(t))
                pts.append((c + x * math.cos(a) - y * math.sin(a), c + x * math.sin(a) + y * math.cos(a)))
            all_pts.append(pts)
        # isi kelopak semi-transparan digambar di lapisan terpisah agar menyatu dengan latar navy
        overlay = Image.new("RGBA", (S, S), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for pts in all_pts:
            od.polygon(pts, fill=(212, 175, 55, 80))
        img = Image.alpha_composite(img, overlay)
        d = ImageDraw.Draw(img)
        for pts in all_pts:
            d.line(pts, fill=(244, 228, 166, 255), width=2 * k, joint="curve")
        r = 0.44 * S
        d.ellipse([c - r, c - r, c + r, c + r], outline=(212, 175, 55, 255), width=3 * k)
        r = 0.065 * S
        d.ellipse([c - r, c - r, c + r, c + r], fill=(244, 228, 166, 255))
        return img.resize((size, size), Image.LANCZOS)
    except Exception:  # noqa: BLE001
        return "🧵"


st.set_page_config(
    page_title="Klasifikasi Motif Batik | Universitas Diponegoro",
    page_icon=make_favicon(),
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# GENERATOR POLA BATIK (SVG -> data URI, tanpa file gambar tambahan)
# ----------------------------------------------------------------------
GOLD = "#D4AF37"


def _svg(inner: str, w: int, h: int, bg=None, viewbox=None) -> str:
    rect = f"<rect width='{w}' height='{h}' fill='{bg}'/>" if bg else ""
    vb = viewbox or f"0 0 {w} {h}"
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' "
        f"viewBox='{vb}'>{rect}{inner}</svg>"
    )


def _uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + quote(svg, safe="")


def p_kawung(fg, bg, op=1.0):
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='1.6' opacity='{op}'>"
        "<ellipse cx='24' cy='11' rx='8' ry='11'/><ellipse cx='24' cy='37' rx='8' ry='11'/>"
        "<ellipse cx='11' cy='24' rx='11' ry='8'/><ellipse cx='37' cy='24' rx='11' ry='8'/></g>"
        f"<circle cx='24' cy='24' r='2.6' fill='{fg}' opacity='{op}'/>"
    )
    return _svg(inner, 48, 48, bg)


def p_parang(fg, bg, op=1.0):
    line = "M0 40 C10 30 10 20 20 20 C30 20 30 10 40 0"
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='2.6' stroke-linecap='round' opacity='{op}'>"
        f"<path d='{line}'/><path d='{line}' transform='translate(0 -20)'/>"
        f"<path d='{line}' transform='translate(0 20)'/></g>"
        f"<g fill='{fg}' opacity='{op}'><circle cx='20' cy='20' r='1.8'/><circle cx='0' cy='40' r='1.8'/>"
        "<circle cx='40' cy='0' r='1.8'/></g>"
    )
    return _svg(inner, 40, 40, bg)


def p_cloud(fg, bg, op=1.0):
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='2' stroke-linecap='round' opacity='{op}'>"
        "<path d='M6 36 C3 22 18 17 25 24 C27 11 46 9 50 22 C61 20 64 33 55 37 Z'/>"
        "<path d='M14 34 C13 27 20 25 24 29 C26 22 36 22 38 28'/>"
        "<path d='M32 33 a4 4 0 1 1 4 -4'/></g>"
    )
    return _svg(inner, 64, 44, bg)


def p_ceplok(fg, bg, op=1.0):
    inner = (
        f"<g fill='none' stroke='{fg}' stroke-width='1.6' opacity='{op}'>"
        "<circle cx='22' cy='9' r='7'/><circle cx='22' cy='35' r='7'/>"
        "<circle cx='9' cy='22' r='7'/><circle cx='35' cy='22' r='7'/>"
        "<polygon points='22,15 29,22 22,29 15,22'/></g>"
        f"<g fill='{fg}' opacity='{op}'><circle cx='22' cy='22' r='2.4'/><circle cx='0' cy='0' r='2'/>"
        "<circle cx='44' cy='0' r='2'/><circle cx='0' cy='44' r='2'/><circle cx='44' cy='44' r='2'/></g>"
    )
    return _svg(inner, 44, 44, bg)


def p_floral(fg, bg, op=1.0):
    petals = "".join(
        f"<ellipse cx='0' cy='-10' rx='4.5' ry='9' transform='rotate({a})'/>" for a in range(0, 360, 60)
    )
    inner = (
        f"<g transform='translate(28 28)' fill='none' stroke='{fg}' stroke-width='1.5' opacity='{op}'>{petals}</g>"
        f"<g fill='{fg}' opacity='{op}'><circle cx='28' cy='28' r='3.2'/><circle cx='0' cy='0' r='2.2'/>"
        "<circle cx='56' cy='0' r='2.2'/><circle cx='0' cy='56' r='2.2'/><circle cx='56' cy='56' r='2.2'/></g>"
    )
    return _svg(inner, 56, 56, bg)


def p_tambal(fg, bg, op=1.0):
    inner = (
        f"<g stroke='{fg}' stroke-width='1.5' opacity='{op}'>"
        f"<rect x='2' y='2' width='26' height='26' fill='none'/><path d='M2 2 L28 28 M28 2 L2 28' fill='none'/>"
        f"<rect x='32' y='2' width='26' height='26' fill='{fg}' fill-opacity='.28'/>"
        f"<rect x='2' y='32' width='26' height='26' fill='{fg}' fill-opacity='.28'/>"
        f"<rect x='32' y='32' width='26' height='26' fill='none'/><path d='M45 32 L58 45 L45 58 L32 45 Z' fill='none'/></g>"
    )
    return _svg(inner, 60, 60, bg)


def p_dots(fg, bg, op=1.0):
    inner = (
        f"<g fill='{fg}' opacity='{op}'><circle cx='5.5' cy='5.5' r='2.4'/>"
        "<circle cx='16.5' cy='16.5' r='2.4'/></g>"
    )
    return _svg(inner, 22, 22, bg)


KIND_FN = {
    "kawung": p_kawung,
    "parang": p_parang,
    "cloud": p_cloud,
    "ceplok": p_ceplok,
    "floral": p_floral,
    "tambal": p_tambal,
    "dots": p_dots,
}

def norm_key(slug) -> str:
    """'batik_bokor_kencono' / 'Batik Bokor Kencono' / 'batik-bokor-kencono' -> 'bokor-kencono'."""
    key = str(slug).strip().lower().replace("_", "-").replace(" ", "-")
    while "--" in key:
        key = key.replace("--", "-")
    if key.startswith("batik-"):
        key = key[6:]
    return key


# kunci (tanpa awalan 'batik-') -> (jenis pola, warna latar, warna garis)
MOTIF_STYLE = {
    "bokor-kencono": ("floral", "#5E1F3C", "#F0C96B"),
    "dayak": ("tambal", "#17301F", "#E0A458"),
    "jlamprang": ("kawung", "#0B3C49", "#F2C14E"),
    "kawung": ("kawung", "#3B2412", "#D9A441"),
    "liong": ("cloud", "#7A1F1F", "#F2C94C"),
    "mega-mendung": ("cloud", "#162B55", "#D8A94A"),
    "parang": ("parang", "#3E2616", "#E2B766"),
    "sekarjagad": ("tambal", "#46235A", "#F5CBA7"),
    "sidoluhur": ("ceplok", "#5A1F1F", "#E7B96A"),
    "sidomukti": ("ceplok", "#6B3A12", "#F0C875"),
    "sidomulyo": ("ceplok", "#7A4A2B", "#F3E2C7"),
    "singa-barong": ("cloud", "#1F3B4D", "#E8B04B"),
    "srikaton": ("floral", "#5B3A1E", "#E9A23B"),
    "tribusono": ("floral", "#1F3A5F", "#E8C27A"),
    "tujuh-rupa": ("floral", "#8A2D4B", "#FBE3A5"),
    "tuntrum": ("floral", "#2F2A24", "#E6C27A"),
    "wahyu-tumurun": ("kawung", "#4B1E1E", "#E0B25A"),
    "wirasat": ("ceplok", "#2C3E50", "#F4D58D"),
}
DEFAULT_STYLE = ("dots", "#1E3A5F", "#D4AF37")

# Foto contoh motif (opsional). Taruh file di assets/motif/ dengan nama kelas,
# mis. batik_parang.jpg. Jika tidak ada, kartu memakai pola ilustrasi.
MOTIF_PHOTO_DIR = os.path.join("assets", "motif")
RESULT_DIR = os.path.join("assets", "hasil")
PHOTO_EXTS = (".jpg", ".jpeg", ".png", ".webp")


@lru_cache(maxsize=1)
def photo_index() -> dict:
    idx = {}
    if os.path.isdir(MOTIF_PHOTO_DIR):
        for fn in sorted(os.listdir(MOTIF_PHOTO_DIR)):
            stem, ext = os.path.splitext(fn)
            if ext.lower() in PHOTO_EXTS:
                idx.setdefault(norm_key(stem), os.path.join(MOTIF_PHOTO_DIR, fn))
    return idx


@lru_cache(maxsize=None)
def photo_uri(key: str):
    path = photo_index().get(key)
    if not path:
        return None
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((560, 560))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=80, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=None)
def motif_bg_css(slug: str, opacity: float = 0.9) -> str:
    key = norm_key(slug)
    uri = photo_uri(key)
    if uri:
        return (
            f"background-color:#2B2118;background-image:url('{uri}');"
            "background-size:cover;background-position:center;"
        )
    kind, bg, fg = MOTIF_STYLE.get(key, DEFAULT_STYLE)
    pattern = _uri(KIND_FN[kind](fg, None, opacity))
    return f"background-color:{bg};background-image:url('{pattern}');"


@lru_cache(maxsize=None)
def hero_pattern_uri() -> str:
    return _uri(p_kawung(GOLD, None, 0.16))


@lru_cache(maxsize=None)
def medallion_uri() -> str:
    petals = "".join(
        f"<ellipse cx='0' cy='-58' rx='15' ry='40' transform='rotate({a})'/>" for a in range(0, 360, 30)
    )
    inner_petals = "".join(
        f"<ellipse cx='0' cy='-28' rx='8' ry='20' transform='rotate({a})'/>" for a in range(15, 360, 45)
    )
    dots = "".join(
        f"<circle cx='0' cy='-96' r='2.6' transform='rotate({a})' fill='{GOLD}'/>" for a in range(0, 360, 15)
    )
    inner = (
        f"<g fill='none' stroke='{GOLD}' stroke-width='1.6' opacity='.9'>{petals}"
        f"<circle r='99'/><circle r='92'/><circle r='22'/></g>"
        f"<g fill='none' stroke='#F4E4A6' stroke-width='1.4' opacity='.85'>{inner_petals}</g>"
        f"<circle r='6' fill='{GOLD}'/>{dots}"
    )
    return _uri(_svg(inner, 400, 400, None, viewbox="-104 -104 208 208"))


@lru_cache(maxsize=None)
def logo_uri() -> str:
    petals = "".join(
        f"<ellipse cx='0' cy='-22' rx='9' ry='18' transform='rotate({a})'/>" for a in range(0, 360, 45)
    )
    inner = (
        f"<g fill='{GOLD}' fill-opacity='.28' stroke='#F4E4A6' stroke-width='2.4'>{petals}</g>"
        f"<circle r='46' fill='none' stroke='{GOLD}' stroke-width='3.2'/>"
        "<circle r='6.5' fill='#F4E4A6'/>"
    )
    return _uri(_svg(inner, 100, 100, None, viewbox="-50 -50 100 100"))


@lru_cache(maxsize=None)
def ornament_uri() -> str:
    inner = (
        f"<g fill='none' stroke='{GOLD}' stroke-width='1.4'><polygon points='14,1 21,7 14,13 7,7'/></g>"
        f"<g fill='{GOLD}'><circle cx='0' cy='7' r='1.6'/><circle cx='28' cy='7' r='1.6'/>"
        "<circle cx='14' cy='7' r='1.6'/></g>"
    )
    return _uri(_svg(inner, 28, 14))


@lru_cache(maxsize=1)
def undip_logo_html(css_class: str) -> str:
    """Tag <img> logo Undip; kosong jika file logo belum ada."""
    if not os.path.exists(UNDIP_LOGO_PATH):
        return ""
    with open(UNDIP_LOGO_PATH, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f'<div class="{css_class}"><img src="data:image/png;base64,{data}" alt="Logo Universitas Diponegoro"></div>'


# ----------------------------------------------------------------------
# GAYA TAMPILAN (CSS)
# ----------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
  --navy: #14304F; --navy2: #1E4A78; --gold: #C9A227; --gold-soft: #F4E4A6;
  --soga: #8B5A2B; --cream: #FBF8F2; --sand: #F1EADB; --ink: #1F2937; --muted: #5B6472;
}
.stApp {background: var(--cream);}
html, body, .stApp, .stMarkdown, .stMarkdown p, .stMarkdown li, label, button, input, textarea,
[data-testid="stCaptionContainer"], [data-testid="stMetricValue"] {
  font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}
.stMarkdown p, .stMarkdown li {font-size: 1.06rem; line-height: 1.75; color: var(--ink);}
[data-testid="stCaptionContainer"] p {font-size: .98rem !important; line-height: 1.6; color: var(--muted);}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1240px;}
footer {visibility: hidden;}

/* ---------- animasi ---------- */
@keyframes rise {from {opacity: 0; transform: translateY(16px);} to {opacity: 1; transform: none;}}
@keyframes spin {to {transform: rotate(360deg);}}
@keyframes grow {from {transform: scaleX(0);} to {transform: scaleX(1);}}
@keyframes shimmer {0% {background-position: 0 0;} 100% {background-position: 200% 0;}}

/* ---------- hero ---------- */
.hero {position: relative; overflow: hidden; border-radius: 24px; padding: 2.8rem 3rem; margin-bottom: 1.8rem;
  color: #fff; animation: rise .7s ease both;
  background: linear-gradient(120deg, rgba(10,30,56,.97) 0%, rgba(24,66,110,.93) 60%, rgba(139,90,43,.88) 130%),
              url('__HERO_PATTERN__');
  box-shadow: 0 22px 50px rgba(20,48,79,.28);}
.hero::after {content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 8px;
  background: repeating-linear-gradient(90deg, #C9A227 0 18px, #F4E4A6 18px 26px, #8B5A2B 26px 44px);}
.hero-inner {position: relative; z-index: 2; max-width: 700px;}
.medal {position: absolute; right: -130px; top: 50%; width: 420px; height: 420px; margin-top: -210px; z-index: 1;
  background: url('__MEDALLION__') center/contain no-repeat; opacity: .42; animation: spin 90s linear infinite;}
.hero-aff {display: inline-flex; align-items: center; gap: .6rem; background: rgba(255,255,255,.12);
  border: 1px solid rgba(244,228,166,.55); padding: .45rem 1.05rem; border-radius: 999px; font-size: .92rem;
  font-weight: 600; letter-spacing: .02em; color: #F4E4A6; margin-bottom: 1.3rem; backdrop-filter: blur(4px);}
.hero-kicker {font-size: .9rem; letter-spacing: .2em; text-transform: uppercase; color: #F4E4A6; opacity: .95;
  margin-bottom: .5rem; font-weight: 600;}
.hero-title {font-family: 'Playfair Display', Georgia, serif !important; font-size: 3.4rem; font-weight: 800;
  line-height: 1.12; margin: 0 0 1rem 0; color: #fff;}
.hero-title span {color: #F4E4A6;}
.hero-sub {font-size: 1.15rem; line-height: 1.7; color: rgba(255,255,255,.93); margin-bottom: 1.5rem;}
.chips {display: flex; flex-wrap: wrap; gap: .6rem; margin-bottom: 1.4rem;}
.chip {background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); padding: .45rem 1rem;
  border-radius: 12px; font-size: .95rem; font-weight: 600; color: #fff;}
.chip b {color: #F4E4A6; font-size: 1.05rem;}
.hero-meta {font-size: 1rem; color: rgba(255,255,255,.9); border-top: 1px solid rgba(255,255,255,.28);
  padding-top: 1rem; line-height: 1.7;}
.hero-meta b {color: #fff;}

/* ---------- judul seksi ---------- */
.sec {margin: .4rem 0 1.3rem 0; animation: rise .6s ease both;}
.sec-kicker {font-size: .85rem; letter-spacing: .18em; text-transform: uppercase; color: var(--gold); font-weight: 700;}
.sec-title {font-family: 'Playfair Display', Georgia, serif !important; font-size: 2.2rem; font-weight: 700;
  color: var(--navy); line-height: 1.2; margin: .15rem 0 .35rem 0;}
.sec-sub {font-size: 1.08rem; color: var(--muted); line-height: 1.65; max-width: 860px;}
.orn {height: 14px; margin-top: .8rem; background: url('__ORNAMENT__') repeat-x left center; opacity: .85;}
.subhead {font-family: 'Playfair Display', Georgia, serif !important; font-size: 1.45rem; font-weight: 700;
  color: var(--navy); margin: 1.6rem 0 .8rem 0;}

/* ---------- tab ---------- */
.stTabs [data-baseweb="tab-list"] {gap: .4rem; background: #fff; padding: .45rem; border-radius: 16px;
  border: 1px solid #E8E0CC; box-shadow: 0 6px 18px rgba(20,48,79,.06); margin-bottom: 1.4rem;}
.stTabs button[data-baseweb="tab"] {padding: .7rem 1.4rem; border-radius: 12px; height: auto; transition: all .2s;}
.stTabs button[data-baseweb="tab"] p {font-size: 1.05rem !important; font-weight: 600; color: var(--muted);}
.stTabs button[data-baseweb="tab"]:hover {background: var(--sand);}
.stTabs button[aria-selected="true"] {background: linear-gradient(120deg, var(--navy), var(--navy2));}
.stTabs button[aria-selected="true"] p {color: #fff !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---------- langkah ---------- */
.steps {display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1.4rem;}
.step {display: flex; gap: 1rem; align-items: center; background: #fff; border: 1px solid #E8E0CC;
  border-radius: 16px; padding: 1.1rem 1.3rem; box-shadow: 0 4px 14px rgba(20,48,79,.05); animation: rise .6s ease both;
  transition: transform .2s, box-shadow .2s;}
.step:hover {transform: translateY(-3px); box-shadow: 0 12px 26px rgba(20,48,79,.12);}
.step-no {flex: 0 0 48px; height: 48px; border-radius: 14px; background: linear-gradient(135deg, var(--navy), var(--navy2));
  color: #F4E4A6; font-weight: 800; font-size: 1.3rem; display: flex; align-items: center; justify-content: center;}
.step-text {font-size: 1.02rem; color: var(--ink); line-height: 1.5; font-weight: 500;}

/* ---------- kartu ---------- */
.card {background: #fff; border: 1px solid #E8E0CC; border-radius: 18px; margin-bottom: 1.1rem; overflow: hidden;
  box-shadow: 0 6px 20px rgba(20,48,79,.07); animation: rise .6s ease both;}
.card-body {padding: 1.4rem 1.6rem;}
.card-banner {height: 150px; position: relative;}
.card-banner::after {content: ""; position: absolute; inset: 0;
  background: linear-gradient(180deg, rgba(0,0,0,0) 40%, rgba(0,0,0,.35) 100%);}
.card-title {font-size: .85rem; letter-spacing: .12em; text-transform: uppercase; color: var(--muted);
  font-weight: 700; margin-bottom: .5rem;}
.result-top {display: flex; justify-content: space-between; align-items: center; gap: 1rem;}
.result-name {font-family: 'Playfair Display', Georgia, serif !important; font-size: 2.35rem; font-weight: 800;
  color: var(--navy); line-height: 1.15; margin-bottom: .45rem;}
.origin-pill {display: inline-block; background: #FFF6DA; color: #7A5A12; border: 1px solid #E9D48A;
  padding: .28rem .85rem; border-radius: 999px; font-size: .92rem; font-weight: 600; margin-bottom: .6rem;}
.ring {flex: 0 0 104px; width: 104px; height: 104px; border-radius: 50%; position: relative;
  display: flex; align-items: center; justify-content: center;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), #E5E7EB 0);}
.ring::before {content: ""; position: absolute; inset: 10px; background: #fff; border-radius: 50%;}
.ring span {position: relative; font-weight: 800; font-size: 1.2rem; color: var(--navy);}
.ring small {position: absolute; bottom: 20px; font-size: .62rem; color: var(--muted); font-weight: 600;}
.badge {display: inline-block; padding: .35rem .95rem; border-radius: 999px; font-size: .95rem; font-weight: 700;}
.badge-high {background: #E6F4EA; color: #1E6B3A;}
.badge-mid {background: #FEF3C7; color: #92400E;}
.badge-low {background: #FDE8E8; color: #9B1C1C;}
.hint {font-size: 1.02rem; color: #4B5563; margin-top: .8rem; line-height: 1.65;}
.bar-row {display: flex; align-items: center; gap: .9rem; margin: .7rem 0;}
.bar-label {flex: 0 0 36%; font-size: 1.02rem; color: var(--ink); font-weight: 600;}
.bar-track {flex: 1; height: 14px; background: #ECE6D6; border-radius: 7px; overflow: hidden;}
.bar-fill {height: 100%; background: linear-gradient(90deg, #8FA9C7, #B7C8DD); border-radius: 7px;
  transform-origin: left; animation: grow 1s ease both;}
.bar-fill.top {background: linear-gradient(90deg, var(--navy), var(--gold));}
.bar-val {flex: 0 0 70px; text-align: right; font-size: 1rem; color: #374151; font-weight: 700;
  font-variant-numeric: tabular-nums;}
.legend {height: 14px; border-radius: 7px; background: linear-gradient(90deg,#00007F,#0000FF,#00FFFF,#FFFF00,#FF0000,#7F0000);
  margin-top: .6rem;}
.legend-labels {display: flex; justify-content: space-between; font-size: .92rem; color: var(--muted); margin-top: .3rem;}
.disclaimer {font-size: .98rem; color: var(--muted); border-left: 4px solid var(--gold); background: #FFFDF5;
  padding: .9rem 1.1rem; border-radius: 0 12px 12px 0; line-height: 1.65; margin-top: 1.2rem;}
.img-label {font-weight: 700; color: var(--navy); font-size: 1.15rem; margin-bottom: .6rem;}

/* ---------- galeri motif ---------- */
.empty {border: 2px dashed #D9C47A; background: #FFFDF5; border-radius: 18px; padding: 1.3rem 1.6rem;
  color: #6B5A1E; font-size: 1.05rem; font-weight: 500; margin: 1rem 0 1.6rem 0; line-height: 1.6;}
.tiles {display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr)); gap: 1rem;}
.tile {height: 150px; border-radius: 16px; position: relative; overflow: hidden; animation: rise .7s ease both;
  box-shadow: 0 8px 20px rgba(20,48,79,.16); transition: transform .25s;}
.tile:hover {transform: translateY(-5px) scale(1.02);}
.tile span {position: absolute; left: 0; right: 0; bottom: 0; padding: 1.4rem .8rem .55rem; color: #fff;
  font-weight: 700; font-size: .98rem; background: linear-gradient(180deg, transparent, rgba(0,0,0,.72));}
.mcard {background: #fff; border: 1px solid #E8E0CC; border-radius: 18px; overflow: hidden; margin-bottom: 1.2rem;
  box-shadow: 0 6px 18px rgba(20,48,79,.07); animation: rise .6s ease both; transition: transform .25s, box-shadow .25s;
  min-height: 300px;}
.mcard:hover {transform: translateY(-6px); box-shadow: 0 18px 34px rgba(20,48,79,.18);}
.mcard-banner {height: 130px;}
.mcard-body {padding: 1.1rem 1.3rem 1.3rem 1.3rem;}
.motif-name {font-family: 'Playfair Display', Georgia, serif !important; font-weight: 700; color: var(--navy); font-size: 1.35rem;}
.motif-origin {display: inline-block; font-size: .85rem; color: #7A5A12; background: #FFF6DA; border: 1px solid #E9D48A;
  padding: .15rem .65rem; border-radius: 999px; margin: .4rem 0 .6rem 0; font-weight: 600;}
.motif-desc {font-size: .98rem; color: #4B5563; line-height: 1.6;}

/* ---------- statistik & alur ---------- */
.stat-grid {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1rem;}
.stat {background: #fff; border: 1px solid #E8E0CC; border-radius: 18px; padding: 1.3rem 1.4rem; position: relative;
  overflow: hidden; box-shadow: 0 6px 18px rgba(20,48,79,.07); animation: rise .6s ease both;}
.stat::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--gold);}
.stat.hi {background: linear-gradient(135deg, var(--navy), var(--navy2)); border: none;}
.stat.hi::before {background: #F4E4A6;}
.stat-num {font-family: 'Playfair Display', Georgia, serif !important; font-size: 2.5rem; font-weight: 800; color: var(--navy);
  line-height: 1.1;}
.stat-lab {font-size: 1rem; color: var(--ink); font-weight: 600; margin-top: .3rem; line-height: 1.4;}
.stat-sub {font-size: .9rem; color: var(--muted); margin-top: .2rem;}
.stat.hi .stat-num, .stat.hi .stat-lab {color: #fff;}
.stat.hi .stat-sub {color: #F4E4A6; font-weight: 700;}
.pipe {display: grid; grid-template-columns: repeat(5, 1fr); gap: .9rem; margin: .5rem 0 1.2rem 0;}
.pipe-item {background: #fff; border: 1px solid #E8E0CC; border-radius: 16px; padding: 1.1rem 1rem; text-align: center;
  box-shadow: 0 4px 14px rgba(20,48,79,.06); position: relative; animation: rise .6s ease both; transition: transform .2s;}
.pipe-item:hover {transform: translateY(-4px);}
.pipe-ico {font-size: 2rem; margin-bottom: .3rem;}
.pipe-t {font-weight: 700; color: var(--navy); font-size: 1.02rem; margin-bottom: .25rem;}
.pipe-d {font-size: .9rem; color: var(--muted); line-height: 1.5;}
.pipe-n {position: absolute; top: -10px; left: -8px; width: 28px; height: 28px; border-radius: 50%; background: var(--gold);
  color: #fff; font-weight: 800; font-size: .85rem; display: flex; align-items: center; justify-content: center;}
.abstract {background: #fff; border: 1px solid #E8E0CC; border-radius: 18px; padding: 1.6rem 1.9rem;
  box-shadow: 0 6px 18px rgba(20,48,79,.06);}

/* ---------- widget ---------- */
[data-testid="stFileUploader"] label p {font-size: 1.12rem !important; font-weight: 700; color: var(--navy);}
[data-testid="stFileUploaderDropzone"] {border: 2px dashed var(--gold); background: #FFFDF5; border-radius: 18px;
  padding: 2rem 1.6rem; transition: background .2s, border-color .2s;}
[data-testid="stFileUploaderDropzone"]:hover {background: #FFF8DC; border-color: var(--navy);}
[data-testid="stFileUploaderDropzone"] button {background: var(--navy); color: #fff; border: none; border-radius: 10px;
  padding: .6rem 1.4rem; font-weight: 700; font-size: 1rem;}
[data-testid="stFileUploaderDropzone"] button:hover {background: var(--navy2); color: #fff;}
[data-testid="stImage"] img {border-radius: 16px; box-shadow: 0 10px 28px rgba(20,48,79,.2);}
[data-testid="stExpander"] {background: #fff; border: 1px solid #E8E0CC !important; border-radius: 16px; margin-bottom: .7rem;
  box-shadow: 0 4px 12px rgba(20,48,79,.05);}
[data-testid="stExpander"] summary p {font-size: 1.08rem !important; font-weight: 700; color: var(--navy);}
[data-testid="stTextInput"] input {font-size: 1.05rem; padding: .7rem 1rem; border-radius: 12px;}
[data-testid="stAlert"] {border-radius: 14px; font-size: 1.02rem;}

/* ---------- logo undip ---------- */
.hero-brand {display: flex; align-items: center; gap: .75rem; margin-bottom: 1.3rem;}
.hero-logo {flex: 0 0 auto; background: #fff; border-radius: 12px; padding: .35rem .4rem; line-height: 0;
  box-shadow: 0 8px 20px rgba(0,0,0,.25);}
.hero-logo img {height: 46px; width: auto;}
.hero-univ {font-family: 'Playfair Display', Georgia, serif !important; font-size: 1.1rem; font-weight: 700; color: #fff; line-height: 1.3;}
.hero-fac {font-size: .85rem; font-weight: 600; color: #F4E4A6;}
.footer-logo {line-height: 0; margin-bottom: .8rem;}
.footer-logo img {height: 40px; width: auto;}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {background: var(--sand); border-right: 1px solid #E3D9BF;}
section[data-testid="stSidebar"] label p {font-size: 1rem !important; font-weight: 600; color: var(--ink);}
.side-brand {display: flex; align-items: center; gap: .8rem; padding: .3rem 0 1rem 0;}
.side-logo {width: 62px; height: 62px; border-radius: 18px; flex: 0 0 62px;
  background: url('__LOGO__') center / 84% no-repeat, linear-gradient(135deg, var(--navy), var(--navy2));
  border: 1px solid rgba(244,228,166,.55); box-shadow: 0 8px 18px rgba(20,48,79,.35);}
.side-brand-t {font-family: 'Playfair Display', Georgia, serif !important; font-weight: 800; font-size: 1.3rem; color: var(--navy);
  line-height: 1.1;}
.side-brand-s {font-size: .82rem; color: var(--muted); font-weight: 600;}
.side-h {font-size: .85rem; letter-spacing: .14em; text-transform: uppercase; color: var(--soga); font-weight: 800; margin: .6rem 0 .5rem 0;}
.side-card {background: #fff; border: 1px solid #E3D9BF; border-radius: 14px; padding: .9rem 1rem; font-size: .95rem;
  line-height: 1.8; color: var(--ink);}
.side-card b {color: var(--navy);}

/* ---------- footer ---------- */
.app-footer {text-align: center; margin-top: 3rem; padding-top: .4rem;}
.app-footer .orn {margin: 0 auto 1.2rem auto; max-width: 560px;}
.app-footer .f1 {font-family: 'Playfair Display', Georgia, serif !important; font-size: 1.15rem; color: var(--navy); font-weight: 700;}
.app-footer .f2 {color: var(--muted); font-size: .95rem; margin-top: .3rem; line-height: 1.6;}

/* ---------- responsif ---------- */
@media (max-width: 900px) {
  .hero {padding: 1.8rem 1.5rem;} .hero-title {font-size: 2.3rem;} .medal {display: none;}
  .steps {grid-template-columns: 1fr;} .stat-grid {grid-template-columns: 1fr 1fr;}
  .pipe {grid-template-columns: 1fr 1fr;} .sec-title {font-size: 1.7rem;} .result-name {font-size: 1.8rem;}
  .bar-label {flex-basis: 42%;}
}
</style>
"""
CSS = (
    CSS.replace("__HERO_PATTERN__", hero_pattern_uri())
    .replace("__MEDALLION__", medallion_uri())
    .replace("__ORNAMENT__", ornament_uri())
    .replace("__LOGO__", logo_uri())
)
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# UTILITAS TAMPILAN
# ----------------------------------------------------------------------
def esc(text) -> str:
    return html.escape(str(text))


def pct(prob: float, digits: int = 2) -> str:
    """Format persen dengan koma desimal, contoh 83,33%."""
    return f"{prob * 100:.{digits}f}".replace(".", ",") + "%"


def pretty_name(slug: str) -> str:
    """'batik_bokor_kencono' -> 'Batik Bokor Kencono'."""
    return "Batik " + norm_key(slug).replace("-", " ").title()


def get_info(slug: str) -> dict:
    return motif_info.get(norm_key(slug), {})


def show_image(img, caption=None):
    """Kompatibel lintas versi Streamlit (width='stretch' vs use_container_width)."""
    try:
        st.image(img, width="stretch", caption=caption)
    except TypeError:
        st.image(img, use_container_width=True, caption=caption)


def section_header(title: str, sub: str = "", kicker: str = ""):
    k = f'<div class="sec-kicker">{esc(kicker)}</div>' if kicker else ""
    s = f'<div class="sec-sub">{esc(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="sec">{k}<div class="sec-title">{esc(title)}</div>{s}<div class="orn"></div></div>',
        unsafe_allow_html=True,
    )


def subhead(text: str):
    st.markdown(f'<div class="subhead">{esc(text)}</div>', unsafe_allow_html=True)


def confidence_level(conf: float):
    if conf >= 0.80:
        return "badge-high", "Keyakinan tinggi", "#2E7D4F", (
            "Model cukup yakin dengan hasil ini. Tetap disarankan membandingkannya "
            "dengan peta fokus (Grad-CAM) di bawah."
        )
    if conf >= 0.50:
        return "badge-mid", "Keyakinan sedang", "#D08A12", (
            "Model cukup condong ke motif ini, namun ada kemungkinan motif lain. "
            "Perhatikan juga hasil alternatif pada daftar di bawah."
        )
    return "badge-low", "Keyakinan rendah", "#C0392B", (
        "Model kurang yakin. Coba unggah foto yang lebih jelas dan fokus pada motif, "
        "atau mungkin motif pada gambar tidak termasuk dalam daftar motif yang dikenali model."
    )


def bars_html(items) -> str:
    rows = []
    for i, (name, prob) in enumerate(items):
        fill_cls = "bar-fill top" if i == 0 else "bar-fill"
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{esc(pretty_name(name))}</div>'
            f'<div class="bar-track"><div class="{fill_cls}" style="width:{prob * 100:.1f}%"></div></div>'
            f'<div class="bar-val">{pct(prob, 1)}</div></div>'
        )
    return "".join(rows)


def render_tiles(slugs):
    tiles = "".join(
        f'<div class="tile" style="{motif_bg_css(s)}"><span>{esc(pretty_name(s))}</span></div>' for s in slugs
    )
    st.markdown(f'<div class="tiles">{tiles}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------
# MODEL — arsitektur HARUS PERSIS SAMA dengan saat training (Model 1:
# MobileNetV2). Aplikasi membangun arsitektur di kode lalu memuat bobot
# (load_weights), sehingga tahan terhadap perbedaan versi Keras.
# ----------------------------------------------------------------------
def build_model(num_classes: int, img_size: int = IMG_SIZE):
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.15),
            layers.RandomTranslation(0.1, 0.1),
        ],
        name="data_augmentation",
    )

    # weights=None: seluruh bobot (termasuk backbone) ditimpa oleh load_weights().
    base_model = MobileNetV2(
        input_shape=(img_size, img_size, 3), include_top=False, weights=None
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="batik_mobilenetv2")
    return model, base_model


@st.cache_resource(show_spinner="Memuat model, mohon tunggu...")
def load_model_and_classes():
    if not os.path.exists(WEIGHTS_PATH):
        return None, None, None, (
            f"File bobot model tidak ditemukan di '{WEIGHTS_PATH}'. "
            "Letakkan file model_batik_final.weights.h5 (18 kelas) di folder models/."
        )
    if not os.path.exists(CLASS_NAMES_PATH):
        return None, None, None, (
            f"File daftar kelas tidak ditemukan di '{CLASS_NAMES_PATH}'. "
            "Letakkan class_names.json (18 kelas) di folder models/."
        )

    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    model, base_model = build_model(num_classes=len(class_names), img_size=IMG_SIZE)
    try:
        model.load_weights(WEIGHTS_PATH)
    except Exception as e:  # noqa: BLE001
        return None, None, None, (
            "Bobot model gagal dimuat. Kemungkinan jumlah kelas pada class_names.json "
            f"({len(class_names)}) tidak sama dengan jumlah kelas pada file bobot, atau "
            f"arsitektur di build_model() berbeda dengan saat training. Detail: {e}"
        )
    return model, base_model, class_names, None


def load_motif_info():
    # Sengaja tanpa cache: file kecil, dan perubahan isinya harus langsung terbaca.
    if os.path.exists(MOTIF_INFO_PATH):
        with open(MOTIF_INFO_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {norm_key(k): v for k, v in raw.items()}
    return {}


@st.cache_resource(show_spinner=False)
def build_gradcam_submodels(_model, _base_model):
    last_conv_layer_name = None
    for layer in reversed(_base_model.layers):
        if isinstance(layer, keras.layers.Conv2D):
            last_conv_layer_name = layer.name
            break
    if last_conv_layer_name is None:
        raise ValueError("Tidak ditemukan layer Conv2D pada backbone.")

    last_conv_layer_model = keras.Model(
        _base_model.input, _base_model.get_layer(last_conv_layer_name).output
    )

    base_model_index = _model.layers.index(_base_model)
    classifier_input = keras.Input(shape=_base_model.output.shape[1:])
    x = classifier_input
    for layer in _model.layers[base_model_index + 1:]:
        x = layer(x)
    classifier_model = keras.Model(classifier_input, x)

    return last_conv_layer_model, classifier_model, last_conv_layer_name


# ----------------------------------------------------------------------
# PRAPROSES, PREDIKSI & GRAD-CAM
# ----------------------------------------------------------------------
def open_image(uploaded) -> Image.Image:
    img = Image.open(uploaded)
    img = ImageOps.exif_transpose(img)  # koreksi orientasi foto dari ponsel
    return img.convert("RGB")


def preprocess_for_model(pil_image: Image.Image) -> np.ndarray:
    """Sama dengan notebook: resize_with_pad ke IMG_SIZE, skala 0-255."""
    img_array = keras.utils.img_to_array(pil_image.convert("RGB"))
    img_array = tf.image.resize_with_pad(img_array, IMG_SIZE, IMG_SIZE)
    img_array = tf.cast(img_array, tf.float32)
    img_array = tf.expand_dims(img_array, axis=0)
    return img_array.numpy()


def make_gradcam_heatmap(img_array, last_conv_layer_model, classifier_model, pred_index=None):
    img_array = preprocess_input(img_array.copy())

    with tf.GradientTape() as tape:
        conv_output = last_conv_layer_model(img_array)
        tape.watch(conv_output)
        preds = classifier_model(conv_output)
        if pred_index is None:
            pred_index = int(tf.argmax(preds[0]))
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index)


def overlay_gradcam(padded_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4, out_size: int = 448):
    """
    Overlay heatmap pada gambar yang sudah di-padding (sama dengan input model),
    sehingga posisi heatmap tepat sejajar dengan gambar yang dilihat model.
    """
    base = np.clip(padded_img, 0, 255).astype("uint8")
    base = cv2.resize(base, (out_size, out_size), interpolation=cv2.INTER_CUBIC)

    hm = cv2.resize(heatmap, (out_size, out_size), interpolation=cv2.INTER_CUBIC)
    hm = np.clip(hm, 0, 1)
    hm_color = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    hm_color = cv2.cvtColor(hm_color, cv2.COLOR_BGR2RGB)

    overlayed = hm_color * alpha + base
    return base, np.clip(overlayed, 0, 255).astype("uint8")


# ----------------------------------------------------------------------
# KEPALA HALAMAN
# ----------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
<div class="medal"></div>
<div class="hero-inner">
<div class="hero-brand">{undip_logo_html("hero-logo")}<div><div class="hero-univ">{esc(UNIVERSITY)}</div><div class="hero-fac">{esc(FACULTY)}</div></div></div>
<div class="hero-kicker">Penelitian Tesis · {esc(PROGRAM)}</div>
<div class="hero-title">Klasifikasi Motif <span>Batik Indonesia</span></div>
<div class="hero-sub">Sistem pengenalan motif batik berbasis kecerdasan buatan (Convolutional Neural Network, MobileNetV2)
yang dilengkapi Explainable AI (Grad-CAM) agar dasar keputusan model dapat dilihat dan dipahami.</div>
<div class="chips">
<div class="chip"><b>18</b> motif batik</div>
<div class="chip"><b>{esc(ACC_AFTER)}</b> akurasi uji</div>
<div class="chip">MobileNetV2</div>
<div class="chip">Grad-CAM</div>
</div>
<div class="hero-meta">Peneliti: <b>{esc(RESEARCHER)}</b> &nbsp;·&nbsp; NIM {esc(NIM)}<br>{esc(PROGRAM)} &nbsp;·&nbsp; {esc(FACULTY)}, {esc(UNIVERSITY)}</div>
</div>
</div>
""",
    unsafe_allow_html=True,
)

model, base_model, class_names, load_error = load_model_and_classes()
motif_info = load_motif_info()

if load_error:
    st.error(load_error)
    st.stop()

if len(class_names) != EXPECTED_NUM_CLASSES:
    st.warning(
        f"Model yang dimuat memiliki {len(class_names)} kelas, sedangkan penelitian ini menggunakan "
        f"{EXPECTED_NUM_CLASSES} kelas. Pastikan file bobot dan class_names.json di folder models/ "
        "sudah diganti dengan versi 18 kelas."
    )

# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="side-logo"></div><div>'
        '<div class="side-brand-t">Batik Vision</div>'
        '<div class="side-brand-s">CNN · Explainable AI</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-h">Pengaturan Tampilan</div>', unsafe_allow_html=True)
    top_k = st.slider(
        "Jumlah hasil alternatif",
        min_value=1,
        max_value=len(class_names),
        value=min(3, len(class_names)),
        help="Berapa banyak kemungkinan motif (urut dari yang paling mungkin) yang ditampilkan.",
    )
    show_gradcam = st.checkbox(
        "Tampilkan peta fokus model (Grad-CAM)",
        value=True,
        help="Menampilkan bagian gambar yang paling berpengaruh terhadap keputusan model.",
    )
    gradcam_alpha = st.slider(
        "Intensitas warna peta fokus",
        min_value=0.1,
        max_value=0.8,
        value=0.4,
        step=0.05,
        help="Semakin besar, warna peta fokus semakin pekat di atas gambar.",
        disabled=not show_gradcam,
    )
    st.markdown('<div class="side-h">Informasi Model</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-card"><b>Arsitektur:</b> MobileNetV2<br><b>Pendekatan:</b> Transfer learning<br>'
        f"<b>Kelas motif:</b> {len(class_names)}<br><b>Akurasi uji:</b> {esc(ACC_AFTER)}<br>"
        f"<b>Input:</b> {IMG_SIZE}×{IMG_SIZE} piksel</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-h">Peneliti</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="side-card"><b>{esc(RESEARCHER)}</b><br>NIM {esc(NIM)}<br>{esc(PROGRAM)}<br>'
        f"{esc(FACULTY)}<br>{esc(UNIVERSITY)}</div>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------
# HALAMAN UTAMA (TAB)
# ----------------------------------------------------------------------
tab_cls, tab_about, tab_motif, tab_guide = st.tabs(
    ["🔍  Klasifikasi", "📖  Tentang Penelitian", "🎨  Daftar Motif", "💡  Panduan Penggunaan"]
)

# ======================= TAB 1: KLASIFIKASI ============================
with tab_cls:
    section_header(
        "Identifikasi Motif Batik",
        "Unggah foto kain batik, lalu sistem akan menebak motifnya dan menunjukkan bagian gambar yang menjadi dasar keputusan.",
        kicker="Mulai dari sini",
    )
    st.markdown(
        '<div class="steps">'
        '<div class="step"><div class="step-no">1</div><div class="step-text">Unggah foto atau gambar kain batik '
        "pada kotak di bawah.</div></div>"
        '<div class="step"><div class="step-no">2</div><div class="step-text">Tunggu beberapa detik sampai sistem '
        "selesai menganalisis.</div></div>"
        '<div class="step"><div class="step-no">3</div><div class="step-text">Baca hasil motif, tingkat keyakinan, '
        "dan peta fokus model.</div></div></div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar motif batik (format JPG, JPEG, PNG, BMP, atau JFIF)",
        type=["jpg", "jpeg", "png", "bmp", "jfif"],
        help="Gunakan foto yang jelas, terang, dan didominasi oleh kain batik.",
    )

    if uploaded_file is None:
        st.markdown(
            '<div class="empty">📷 Belum ada gambar. Silakan unggah gambar motif batik untuk memulai klasifikasi. '
            "Di bawah ini adalah ragam motif yang dikenali model.</div>",
            unsafe_allow_html=True,
        )
        showcase = sorted(class_names, key=pretty_name)
        render_tiles(showcase)
    else:
        try:
            pil_image = open_image(uploaded_file)
        except Exception:  # noqa: BLE001
            st.error("Gambar tidak dapat dibaca. Pastikan file merupakan gambar yang valid, lalu coba lagi.")
            st.stop()

        with st.spinner("Menganalisis gambar..."):
            img_array = preprocess_for_model(pil_image)
            pred_probs = model.predict(img_array, verbose=0)[0]

        pred_idx = int(np.argmax(pred_probs))
        pred_slug = class_names[pred_idx]
        pred_conf = float(pred_probs[pred_idx])
        badge_cls, badge_text, ring_color, hint_text = confidence_level(pred_conf)
        info = get_info(pred_slug)

        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
        col_img, col_res = st.columns([1, 1.15], gap="large")

        with col_img:
            st.markdown('<div class="img-label">🖼️ Gambar yang Diunggah</div>', unsafe_allow_html=True)
            show_image(pil_image)

        with col_res:
            st.markdown('<div class="img-label">✅ Hasil Klasifikasi</div>', unsafe_allow_html=True)
            origin_html = (
                f'<div class="origin-pill">📍 {esc(info["asal"])}</div>' if info.get("asal") else ""
            )
            desc_html = f'<div class="hint" style="margin-top:0">{esc(info["deskripsi"])}</div>' if info.get("deskripsi") else (
                '<div class="hint" style="margin-top:0">Keterangan motif belum tersedia.</div>'
            )
            st.markdown(
                f'<div class="card"><div class="card-banner" style="{motif_bg_css(pred_slug)}"></div>'
                f'<div class="card-body"><div class="result-top"><div>'
                f'<div class="card-title">Motif terdeteksi</div>'
                f'<div class="result-name">{esc(pretty_name(pred_slug))}</div>{origin_html}</div>'
                f'<div class="ring" style="--p:{pred_conf * 100:.1f};--c:{ring_color}"><span>{pct(pred_conf, 0)}</span></div></div>'
                f'{desc_html}'
                f'<div style="margin-top:1rem"><span class="badge {badge_cls}">{badge_text}</span></div>'
                f'<div class="hint">{esc(hint_text)}</div></div></div>',
                unsafe_allow_html=True,
            )

            top_indices = np.argsort(pred_probs)[::-1][:top_k]
            bars = bars_html([(class_names[i], float(pred_probs[i])) for i in top_indices])
            st.markdown(
                f'<div class="card"><div class="card-body"><div class="card-title">Kemungkinan motif (Top-{top_k})</div>'
                f"{bars}</div></div>",
                unsafe_allow_html=True,
            )

        # ---------------- Grad-CAM ----------------
        if show_gradcam:
            st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
            section_header(
                "Peta Fokus Model (Grad-CAM)",
                f"Bagian berwarna merah–kuning adalah area gambar yang paling berpengaruh ketika model "
                f"menetapkan hasil “{pretty_name(pred_slug)}”. Bagian berwarna biru berpengaruh kecil.",
                kicker="Explainable AI",
            )
            try:
                sub_last_conv, sub_classifier, conv_name = build_gradcam_submodels(model, base_model)
                heatmap, _ = make_gradcam_heatmap(img_array, sub_last_conv, sub_classifier, pred_index=pred_idx)
                base_img, overlayed = overlay_gradcam(img_array[0], heatmap, alpha=gradcam_alpha)

                g1, g2 = st.columns(2, gap="large")
                with g1:
                    show_image(base_img, caption=f"Gambar yang dilihat model ({IMG_SIZE}×{IMG_SIZE} piksel)")
                with g2:
                    show_image(overlayed, caption="Gambar dengan peta fokus Grad-CAM")
                    st.markdown(
                        '<div class="legend"></div><div class="legend-labels"><span>Pengaruh rendah</span>'
                        "<span>Pengaruh tinggi</span></div>",
                        unsafe_allow_html=True,
                    )
                st.caption(f"Layer konvolusi yang divisualisasikan: {conv_name}")
            except Exception as e:  # noqa: BLE001
                st.warning(f"Peta fokus Grad-CAM tidak dapat ditampilkan: {e}")

        # ---------------- Semua probabilitas ----------------
        st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
        with st.expander("Lihat probabilitas seluruh kelas"):
            order = np.argsort(pred_probs)[::-1]
            table = {
                "Peringkat": list(range(1, len(order) + 1)),
                "Motif": [pretty_name(class_names[i]) for i in order],
                "Probabilitas": [pct(float(pred_probs[i])) for i in order],
            }
            try:
                st.dataframe(table, width="stretch", hide_index=True)
            except TypeError:
                st.dataframe(table, use_container_width=True, hide_index=True)

        st.markdown(
            '<div class="disclaimer">Hasil klasifikasi merupakan prediksi model dan bukan pengganti penilaian '
            "ahli batik. Model hanya mengenali motif yang ada pada daftar 18 kelas; gambar di luar daftar tersebut "
            "tetap akan diberi prediksi terdekat.</div>",
            unsafe_allow_html=True,
        )

# ======================= TAB 2: TENTANG PENELITIAN =====================
with tab_about:
    section_header(THESIS_TITLE, f"{RESEARCHER} · NIM {NIM} · {PROGRAM} · {FACULTY}, {UNIVERSITY}", kicker="Tentang penelitian")

    st.markdown(
        '<div class="stat-grid">'
        f'<div class="stat"><div class="stat-num">{esc(ACC_BEFORE)}</div><div class="stat-lab">Akurasi sebelum fine-tuning</div>'
        f'<div class="stat-sub">Loss {esc(LOSS_BEFORE)}</div></div>'
        f'<div class="stat hi"><div class="stat-num">{esc(ACC_AFTER)}</div><div class="stat-lab">Akurasi setelah fine-tuning</div>'
        f'<div class="stat-sub">▲ +2,59 poin persentase · Loss {esc(LOSS_AFTER)}</div></div>'
        '<div class="stat"><div class="stat-num">18</div><div class="stat-lab">Kelas motif batik</div>'
        '<div class="stat-sub">Hasil kurasi dataset publik</div></div>'
        '<div class="stat"><div class="stat-num">12 / 18</div><div class="stat-lab">Kelas F1-score meningkat atau tetap</div>'
        '<div class="stat-sub">6 kelas menurun</div></div></div>',
        unsafe_allow_html=True,
    )

    subhead("Alur Penelitian")
    st.markdown(
        '<div class="pipe">'
        '<div class="pipe-item"><div class="pipe-n">1</div><div class="pipe-ico">🗂️</div><div class="pipe-t">Dataset</div>'
        '<div class="pipe-d">18 kelas motif, split 70 : 20 : 10</div></div>'
        '<div class="pipe-item"><div class="pipe-n">2</div><div class="pipe-ico">🧠</div><div class="pipe-t">MobileNetV2</div>'
        '<div class="pipe-d">Transfer learning dari ImageNet</div></div>'
        '<div class="pipe-item"><div class="pipe-n">3</div><div class="pipe-ico">🔒</div><div class="pipe-t">Feature Extraction</div>'
        '<div class="pipe-d">Backbone dibekukan</div></div>'
        '<div class="pipe-item"><div class="pipe-n">4</div><div class="pipe-ico">🔧</div><div class="pipe-t">Fine-Tuning</div>'
        '<div class="pipe-d">30 lapisan teratas dibuka</div></div>'
        '<div class="pipe-item"><div class="pipe-n">5</div><div class="pipe-ico">🔥</div><div class="pipe-t">Grad-CAM</div>'
        '<div class="pipe-d">Heatmap pada layer Conv_1</div></div></div>',
        unsafe_allow_html=True,
    )

    subhead("Abstrak")
    abs_id, abs_en = st.tabs(["Bahasa Indonesia", "English"])
    with abs_id:
        st.markdown(
            "Batik merupakan warisan budaya Indonesia yang memiliki keragaman motif, sehingga identifikasi motif "
            "secara manual membutuhkan keahlian khusus. Penelitian ini mengembangkan model klasifikasi motif batik "
            "Indonesia menggunakan *Convolutional Neural Network* (CNN) dengan pendekatan *transfer learning* berbasis "
            "backbone MobileNetV2 yang telah dilatih sebelumnya pada dataset ImageNet, dilengkapi metode *Explainable "
            "Artificial Intelligence* (XAI) Grad-CAM untuk menginterpretasikan dasar keputusan model. Dataset yang "
            "digunakan merupakan hasil kurasi dari dataset publik Indonesian Batik Motifs (Kaggle) menjadi 18 kelas "
            "motif batik, dengan pembagian data latih, validasi, dan uji sebesar 70%:20%:10%. Model dilatih melalui "
            "dua tahap, yaitu *feature extraction* (backbone dibekukan) dan *fine-tuning* (30 lapisan teratas "
            "backbone dibuka untuk proses *fine-tuning*). Hasil pengujian menunjukkan bahwa model sebelum "
            "*fine-tuning* memperoleh akurasi 80,74% dengan loss 0,8227, sedangkan setelah *fine-tuning* akurasi "
            "meningkat menjadi 83,33% dengan loss 0,7471, atau meningkat 2,59 poin persentase. Enam dari 18 kelas "
            "motif batik mengalami penurunan F1-score setelah *fine-tuning*, sedangkan 12 kelas lainnya meningkat "
            "atau tetap. Visualisasi Grad-CAM diterapkan pada layer convolutional terakhir backbone (Conv_1) untuk "
            "menghasilkan *heatmap* yang menunjukkan area citra yang berkontribusi terhadap keputusan klasifikasi. "
            "Hasil penelitian menunjukkan bahwa integrasi CNN berbasis *transfer learning* dengan Grad-CAM dapat "
            "mendukung klasifikasi motif batik dengan tingkat akurasi 83,33% serta memberikan interpretasi terhadap "
            "keputusan model."
        )
        st.markdown(
            "**Kata kunci:** Klasifikasi motif batik, Convolutional Neural Network, Transfer Learning, "
            "MobileNetV2, Explainable AI, Grad-CAM."
        )
    with abs_en:
        st.markdown(
            "Batik is an Indonesian cultural heritage that has diverse motifs, making manual motif identification "
            "require specialized expertise. This study develops an Indonesian batik motif classification model using "
            "a Convolutional Neural Network (CNN) with a transfer learning approach based on the MobileNetV2 "
            "backbone, which was previously trained on the ImageNet dataset, complemented by the Explainable "
            "Artificial Intelligence (XAI) Grad-CAM method to interpret the basis of the model's decisions. The "
            "dataset used was curated from the public Indonesian Batik Motifs dataset (Kaggle) into 18 batik motif "
            "classes, with training, validation, and testing data divided at 70%:20%:10%. The model was trained in "
            "two stages, namely feature extraction (with the backbone frozen) and fine-tuning (with the top 30 "
            "layers of the backbone unfrozen for the fine-tuning process). The test results show that the model "
            "before fine-tuning achieved an accuracy of 80.74% with a loss of 0.8227, while after fine-tuning, the "
            "accuracy increased to 83.33% with a loss of 0.7471, representing an increase of 2.59 percentage "
            "points. Six of the 18 batik motif classes experienced a decrease in F1-score after fine-tuning, while "
            "the other 12 classes improved or remained unchanged. Grad-CAM visualization was applied to the last "
            "convolutional layer of the backbone (Conv_1) to generate a heatmap showing the image areas that "
            "contributed to the classification decision. The results show that the integration of a CNN based on "
            "transfer learning with Grad-CAM can support batik motif classification with an accuracy of 83.33% "
            "while providing interpretation of the model's decisions."
        )
        st.markdown(
            "**Keywords:** Batik motif classification, Convolutional Neural Network, Transfer Learning, "
            "MobileNetV2, Explainable AI, Grad-CAM."
        )

    subhead("Hasil dan Visualisasi")
    st.caption(
        "Seluruh gambar berikut berasal dari hasil pengujian penelitian pada 270 citra uji (15 citra per kelas)."
    )

    def result_figure(filename: str, caption: str):
        path = os.path.join(RESULT_DIR, filename)
        if os.path.exists(path):
            show_image(path, caption=caption)
        else:
            st.info(f"Gambar {filename} belum tersedia di folder assets/hasil/.")

    r_train, r_test, r_cm, r_cam, r_data = st.tabs(
        ["Pelatihan", "Pengujian", "Confusion Matrix", "Grad-CAM", "Data"]
    )
    with r_train:
        result_figure(
            "kurva_pelatihan.png",
            "Kurva akurasi dan loss selama pelatihan. Garis putus-putus menandai awal tahap fine-tuning.",
        )
    with r_test:
        result_figure(
            "akurasi_loss_uji.png",
            "Akurasi dan loss data uji sebelum dan sesudah fine-tuning (akurasi 80,74% menjadi 83,33%; "
            "loss 0,823 menjadi 0,747).",
        )
        result_figure("f1_per_kelas.png", "Perbandingan F1-score tiap kelas sebelum dan sesudah fine-tuning.")
        result_figure("prf_per_kelas.png", "Precision, recall, dan F1-score tiap kelas pada model akhir.")
    with r_cm:
        result_figure("confusion_matrix_final.png", "Confusion matrix model akhir (setelah fine-tuning).")
        result_figure(
            "confusion_matrix_sebelum_sesudah.png",
            "Perbandingan confusion matrix sebelum (kiri) dan sesudah (kanan) fine-tuning.",
        )
    with r_cam:
        result_figure(
            "gradcam_contoh.jpg",
            "Contoh peta fokus Grad-CAM. Tanda centang menunjukkan prediksi benar, tanda silang menunjukkan salah.",
        )
        result_figure(
            "gradcam_salah_klasifikasi.jpg",
            "Lampiran: Grad-CAM pada sampel berkeyakinan tinggi, termasuk kasus salah klasifikasi.",
        )
    with r_data:
        result_figure("distribusi_data.png", "Jumlah citra latih, validasi, dan uji pada tiap kelas.")
        result_figure("augmentasi_srikaton.jpg", "Contoh hasil augmentasi citra pada kelas Batik Srikaton.")

# ======================= TAB 3: DAFTAR MOTIF ===========================
with tab_motif:
    section_header(
        "Daftar Motif yang Dikenali Model",
        f"Model ini dilatih untuk mengenali {len(class_names)} motif batik berikut."
        + (
            " Gambar pada kartu adalah contoh citra dari dataset."
            if photo_index()
            else " Pola pada kartu hanyalah ilustrasi bergaya batik, bukan foto dataset."
        ),
        kicker="Galeri motif",
    )
    query = st.text_input("Cari motif atau daerah asal", placeholder="Contoh: parang, Cirebon, Jawa Barat ...")
    q = query.strip().lower()

    sorted_classes = sorted(class_names, key=pretty_name)
    if q:
        sorted_classes = [
            s
            for s in sorted_classes
            if q in pretty_name(s).lower() or q in get_info(s).get("asal", "").lower()
            or q in get_info(s).get("deskripsi", "").lower()
        ]
    if not sorted_classes:
        st.info("Tidak ada motif yang cocok dengan pencarian tersebut.")

    ncols = 3
    for row_start in range(0, len(sorted_classes), ncols):
        cols = st.columns(ncols, gap="medium")
        for col, slug in zip(cols, sorted_classes[row_start:row_start + ncols]):
            info = get_info(slug)
            origin = f'<div class="motif-origin">📍 {esc(info["asal"])}</div>' if info.get("asal") else ""
            desc = esc(info["deskripsi"]) if info.get("deskripsi") else "Keterangan belum tersedia."
            with col:
                st.markdown(
                    f'<div class="mcard"><div class="mcard-banner" style="{motif_bg_css(slug)}"></div>'
                    f'<div class="mcard-body"><div class="motif-name">{esc(pretty_name(slug))}</div>{origin}'
                    f'<div class="motif-desc">{desc}</div></div></div>',
                    unsafe_allow_html=True,
                )

# ======================= TAB 4: PANDUAN ================================
with tab_guide:
    section_header("Panduan Penggunaan", "Ikuti langkah berikut agar hasil klasifikasi lebih akurat.", kicker="Bantuan")

    with st.expander("Cara menggunakan dashboard", expanded=True):
        st.markdown(
            "1. Buka tab **Klasifikasi**.\n"
            "2. Klik tombol **Upload** (atau seret gambar) pada kotak unggah, lalu pilih foto motif batik.\n"
            "3. Sistem akan otomatis menganalisis gambar. Hasilnya berupa nama motif, tingkat keyakinan, daftar "
            "kemungkinan motif lain, dan peta fokus Grad-CAM.\n"
            "4. Gunakan menu **Pengaturan Tampilan** di sebelah kiri untuk mengatur jumlah hasil alternatif dan "
            "peta fokus."
        )

    with st.expander("Tips agar hasil lebih baik"):
        st.markdown(
            "- Gunakan foto yang **terang, tajam, dan tidak buram**.\n"
            "- Usahakan **motif kain memenuhi sebagian besar gambar** dan tidak banyak latar lain.\n"
            "- Hindari bayangan, pantulan cahaya, atau tulisan yang menutupi motif.\n"
            "- Jika hasil berkeyakinan rendah, coba foto bagian kain yang lain."
        )

    with st.expander("Cara membaca tingkat keyakinan"):
        st.markdown(
            "- **Tinggi (80% ke atas):** model cukup yakin.\n"
            "- **Sedang (50%–79%):** model condong ke satu motif, tetapi periksa juga hasil alternatif.\n"
            "- **Rendah (di bawah 50%):** model kurang yakin; hasil sebaiknya dipakai dengan hati-hati."
        )

    with st.expander("Apa itu Grad-CAM?"):
        st.markdown(
            "Grad-CAM adalah teknik *Explainable AI* yang menampilkan **bagian gambar yang paling dipertimbangkan "
            "model** saat mengambil keputusan, dalam bentuk peta warna (heatmap). Warna **merah–kuning** berarti "
            "area tersebut sangat berpengaruh, sedangkan **biru** berarti kurang berpengaruh. Dengan begitu, "
            "pengguna dapat menilai apakah model memperhatikan motif kain atau justru bagian lain yang tidak relevan."
        )

    with st.expander("Keterbatasan sistem"):
        st.markdown(
            "- Model hanya mengenali **18 motif** pada tab *Daftar Motif*. Gambar di luar daftar tersebut "
            "(termasuk gambar non-batik) tetap akan diberi prediksi terdekat.\n"
            f"- Akurasi pada data uji adalah **{ACC_AFTER}**, sehingga sebagian gambar dapat salah diklasifikasikan.\n"
            "- Sistem ini adalah prototipe penelitian dan bukan pengganti penilaian ahli batik."
        )

st.markdown(
    f'<div class="app-footer"><div class="orn"></div>{undip_logo_html("footer-logo")}<div class="f1">{esc(THESIS_TITLE)}</div>'
    f'<div class="f2">{esc(RESEARCHER)} · {esc(PROGRAM)}<br>{esc(FACULTY)}, {esc(UNIVERSITY)} · © 2026</div></div>',
    unsafe_allow_html=True,
)
