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
import re
import math
import os
from functools import lru_cache
from urllib.parse import quote

import cv2
import numpy as np
import streamlit as st

try:
    from st_keyup import st_keyup  # paket: streamlit-keyup
except ImportError:
    st_keyup = None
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


# Logo Undip ditanam langsung (PNG base64) sehingga tidak perlu file terpisah.
UNDIP_LOGO_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAIEAAACWCAYAAAD5c+tzAACEBUlEQVR42uydd3hU5bb/P+/ee/qkQ0hC7713BOlNRYo0u2AXbIBY"
    "McSuoIIUey9IUFDpAtJ7b6H3klDS25S99/v7YwoJxePxcO4993fvPE8ekZDJzLzrXeW7vuu74H/hQ0optmx5yAJwaMU7bQ8sfX3o"
    "pe+lqv/bPg/tf8/BI2bNGqQM2ltPCiFMwL9x9nO19KKzUzSFxmnzxyTtKWw1VYjBvtC/HTx4lvG/4bMR//8ffrLCrDQhShzo7tkv"
    "VtdsxUMUxXxcVUjw+PwywmUTRcXmBlNYXq1/04QF4Z9PHaQyaJYpBPL/jOB/0CM5OVkZX7/0wS+fkxydYCvoAPogpLzZbtdidb+O"
    "pqmmUITi9fpNTVEUQwpMxFLD1N4f/2XLxbNmDTYuGUOqKYSQ/2cE/+G3ftasNBF248lS2dP6uXbC9PVXFeNmTRO1VUVgGBKLRTGK"
    "PIaybONpcehkLoN71KBiOadZ5NGF1aIKv24ihLpeN9SPstLLzmn/wLP5AKmpg9RBe+tJkZJi/p8R/Ac9UlMHqYNKuOy9c1+pKbWC"
    "gRbh62Po/tYuh13RDR1AappqXsz2KOt3ZYiFa45z4FguflOSEGenT8eqdG9XiYRYh+Hz64oqFGECpin2GVL5ssiwpza/5fUTIW9T"
    "v34Jg/s/I/jvO/zBg2eZEDj8rb+NaetQ9XuFkIMdNiVGmiamlGiaZhQW+8WhE7nKmh3prN+ZwZnzhaiaisOmIQT4/CYej05iGQed"
    "WpanS6sKVKsQYSpIDCkVVVHx+MxzEuVHv6590/jWCdtKJpz/k43hf6QRyORkhfEgRMAlpy0a210YvkelNPq4nJrm8+lYLarh9Utx"
    "/EyesmHPOTbtOsfh03kUew3sVg2rVQUJpgyEeCFAEQo+v47HoxPhttK8Xhl6tK1E0zpxpsOmSd1vqBarRmGRvxhFXWBK2/QGN7/9"
    "x/90YxD/E8u80AedtuD5jgqe5xUhe1osAr9uYLOoRlaeV9m057xYtuk0aUeyKSjyo2kqNquKKgQmEnmN9C5gDALdlBQX+9FUqFs1"
    "hh5tK9GuSaKMi7aZPp+hWiwKxV4DIcVcqajT6vZ+b/H/1DDxP8YIZOogNZTtb/tldD2nTb4opX67zaIIv9+QDrvFPHuxSFm64ZRY"
    "uuEkJzMKQSg4bBY0VWBKiWn+c4m9qgiEolJU7EPXdSoluunepiJdW1eUSWUdptdnqJqqoBsS0xTz/KZ4r+Et7y8Peyvgf0ICKf4n"
    "oHuMHy9ESoq5ePEEVyUynlGl8YRVU2I8Ph8Ou8U4l+lR568+zuK1J0nPLMJq0XDYLCiqgs/nxzAMrFYrpvnPn0dBQQEulxOb1UpR"
    "sQ+vz0+5OAfd21ak1w2VqVjOZXi9umKxaMLjNZBC+c0wLZMa3jJh+dWS1v8zgr+X+BkAO357to/d4k1x2JSmxcV+7DbNyCvS1YVr"
    "TvLLH0c4e7EIh82C1aIgg7E+Pz+fmJgYXC4XGenpWO12NFVFSvlXjA9N0+jatRur16wm4+xZomOiUVUFj8fA4/UTH2unR7uK3Ny+"
    "ChXKuYxir1+1WlS8PolE/SbXZ3u7Tb830y5/L/9nBH/l9oMgdZAiBs8ytvz8WqLTmf2aVTGGS0wEGEIoyuod58T38/Zz6GQudpsF"
    "q0XFlCYgME0T0zS55977GD78fux2Oz/+OIMpUz6Av2AAqqqSm5tL7969+fCjT8hIT2fq1CnMnjMbM+hVBBK/blLk0YmPsXPzjZW4"
    "uUMVysU4jEKPT3HYLcLnl5lSWt47a6/8QefOIwv+U72C+M/M/FOkEMjdC57rYVd9U60WauYXemWE0yKPnClQvv5tP6u3p6MJBbtd"
    "w5SXEj1FUSgoKGDcuJcZNvx+Vq5YQctWrdA0jQH9+3Lw4EFsNts/9AamYfJjaiqNGjVm9+7dNGzYkPXr1/PUk0+Ql5eLpmkoigJI"
    "fD6DYq+fCvFOBnSpTs8bKuJ2aEaxz1Cddgsen9zi8WujGveZsPo/0Suo/1nJX6oqRo40Ybn28fNlx1mE7yMwypqmNBShKj8tOyre"
    "/WY7B47n4XZYUTUFCSiKCgiEAL/fT9n4srz77vvsS0ujS5dOrFu7li+++JQDBw7idDoRQvypF8jLy6Nvv/7cc8+9pKWl0eeWmzl7"
    "9gzDh9+PqigsXboEp9NJXl4eQihomoLDppFXpLN+ZwZb084T4bYpVcpHStMwTVXICgrGXU/c3d7e4dYemwYPnu6VqYPUlFlp/xEe"
    "QflPMYDlyztqYvBgY9e85GpD2/w2x2mT43W/rtksqnn8bKH64pR1TJ+5F69PEumyYEoZPvScnBy8Xg+qqiKEQPf5ycnOplbt2kz+"
    "YCpJFcpTsWJlWrRoiRACn88XvMWXl4cCXdeJjo7moYceAuCTjz+iqKiQtL17MQyD8hUqoCgKhmHQs2cvoqKi0A0TU4LNohHhtnH0"
    "bCGvfrKFVz7cLI6cyVc1i2qY0rDYrPKFJpG5f+ye//wNYvAsIzkZRUop/s8IQCxf3lHr3HmlvnveuM4OS94fDiu3FBZ5DbvdwpwV"
    "x5Ux765m2/5Motw2VFVgmBJFUSgu9lC2TFlee/0NGjVqRGZmJg6HgwsXLzJ9+jQsFgv3338/X375Nd//MIPZc37h66+/JT4+Hp/P"
    "d4VHUBSF/Px8+vXrT+3addi8eTNLlvyO3WanZ89eqKrK7l27yc/Po2mz5nz08Se8+dY7mEbAs/v9foRQsFtVnA4ra3aeY/TE1Xw7"
    "74CqKpr0+XRDU2hp07xL9swfMyIlBVMIIUPl5P/KcBC4BSli2LATxt4Fo++3ad5vpamXlVLqfl1o73+3Q3w/7yCKqmG3aeHDV1WV"
    "4uJiateuzVdff0uHDh3o1r0H+/ftY9++vcTExLBt21ZWrljO3rQ0tmzezLFjR4mKiqJu3XooQrBkyRIcDkc4Nwh5iKioKN5+ZwLR"
    "0dG8+koKe/fuoVKlSrz2+usIIXjt9dfwFBXx/qQPSEhI4IvPP2P79u3Y7XYiIiK4ePEi9uDz2qwqpinYsDuDAydyRf0aZZXoCItR"
    "XOyzRri0mx6+/YbqQ4f2WVH54XHFqamD1Fn/TeFB+e9MAIUQMiUFM23RmNftFvMzn9/vtGiqefaiR3t28loWrj1FhNuGooBhSlRV"
    "paioiLy8PEzTDMT/smU4c+YMVquVL778igEDBpKZmYnL5WL37l18OH0qc2b/zMgRI7j3nnvw+Xw0bNQYzWIplRwqioLH42HYsOFU"
    "rlyZeXPn8tuvv6DrOvc/8CBly8bzy5zZbN68iXuHDadJkyasWbOaWbNS0Q2dfv0HMDP1J7p260Z2VjYymKwKAVFuB1v2XmD0xNWs"
    "23lRjXTbZX5hseG2ybvLaud/3TrvxcqDB88yZOog9X+NJ0hNHaQ2GDndXJL6cdSLD9T9xG1jZEGhx4xw2th24KKSPH0TJzIKiXTb"
    "MEyJEAJVVbl48SI9e/bkjjvuYtu2rZw5fZobbriBsvHxjHvpBTp17ETffv0oKipi/fp1WC02Ul55lYnvvY/VYqFJk6a0bduWH2f8"
    "wIb167Hb7WFDCOEC99x7H9WqVcPr85GRkUGvXjfx5JNPceHCBZ54/HHi4+N5f9IHCAHPPzeWw4cP06x5cyZMmEi5cuXo27cfLpeb"
    "tWvXhI3LlBK7XaXQo7Ni82ksVptoVideKSzyGA6rUkVF73N33zbLKgz+4tzy5I7a1ytPmP9fG0GoPNqS+lZUfOSZ1AiHHJCbV6xH"
    "uuzqgjUnxFufb6XIa+J0aOi6iaqqmKZJfn4+w4ffzzsTJpKQmMjcub+RmZlJdEwMN910M7Nnz+aTTz6iY8eO3HprX9wuF4sXLaRG"
    "jZp07daNG9q3p1WrVnzyyUdMmzYVu91+RVIohGDRooUcO3aU9h1uZNjw4dzYsSN5eXk8M2Y0Gzdu4I033qR5ixZ89923fPftt8TF"
    "xTF50gdUqVqVGT98z7JlSxkx8nHKlUtg6dIlaJoGQiANiaYqKEKwdscZsgtNWjdMUHRdNzRFxDltSt8H7uyxq82DXx9evryj9vXX"
    "/3WGIP47DGDf728nqWbG13Yr3QqKfLrDbtO+mbuPr+cexG6zoCoCQ0o0VaWwsBCbzUby+BQGDx7C4UOHGDx4IB6PB13XqVa9OvPn"
    "L2TZ0iWMT0nmm2++p0aNGgD8+sscnn/+WZq3aEnNGjXYuHETe/fuweVyoSjKVbACAZjk5+UTFR3NjR07Ur58eTas38D69Wvp0aMX"
    "X371NefPn2PQoIGcOHaMV19/g+HD72fjxg3cdcftFHu9rF69lqpVq9KrZ3eOHTuGy+XCMAwMw0AAiirIyfPQoWUVnh/WDKviMwSK"
    "KlQtv8C0D27S6/VFUqaqQgw2/r8imoYMYNe8N6sJeX6e1SLrFnkMQ9Ms2vvfbee3Fcdxu+yADHAAVBWPx0PNmjV5f9Jk6tSpi8/n"
    "I75cOVq2bMXixYuIjo7m2NGj7Nmzm06du7CqWzcy0jN49tmxPPDAg/Tt15/jx47z5ltvsHrVKiyaRmRkZDBeX0oILxmDBATRMTHo"
    "us68uXMxTQOr1UblylV4/oUXsVgsTJs2lQP79nHnnXdx9933AGCz2alYqRKdO3ehUqVKHD92nKzMLPx+PxcuXEBRFCIiIkAEmE3R"
    "kXbWbjnBi4V+Xn6opRrlNAxd90VEWJi5d2HybUIMXipTU1Ux+N9vCNp/rQEkV7NpFxZYVKO2z2cauinUdz7fzMotZ4mKcGAEGzxS"
    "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"
    "hfk47WCf1Os/wFJzegnJshUAAAAASUVORK5CYII="
)


def undip_logo_html(css_class: str) -> str:
    """Pakai assets/logo_undip.png jika ada; jika tidak, pakai logo yang tertanam."""
    data = UNDIP_LOGO_B64
    path = os.path.join("assets", "logo_undip.png")
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
    return (
        f'<div class="{css_class}"><img src="data:image/png;base64,{data}" '
        'alt="Logo Universitas Diponegoro"></div>'
    )


@lru_cache(maxsize=None)
def zoom_html(slug: str) -> str:
    """Isi pop-up: foto utuh (tidak terpotong), atau pola ilustrasi jika foto tidak ada."""
    path = photo_index().get(norm_key(slug))
    if path:
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((900, 900))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=82, optimize=True)
            data = base64.b64encode(buf.getvalue()).decode()
            return f'<img class="zoom-img" src="data:image/jpeg;base64,{data}" alt="Contoh motif">'
        except Exception:  # noqa: BLE001
            pass
    return f'<div class="zoom-img zoom-pattern" style="{motif_bg_css(slug)}"></div>'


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

/* ---------- header bawaan Streamlit: jangan menghalangi klik ---------- */
header[data-testid="stHeader"] {background: transparent; pointer-events: none !important;}
header[data-testid="stHeader"] * {pointer-events: none !important;}
header[data-testid="stHeader"] :is(button, a), header[data-testid="stHeader"] :is(button, a) * {pointer-events: auto !important;}
/* cadangan: tab diletakkan di lapisan di atas header; lebarnya sebatas tab agar tombol Fork tidak tertutup */
[data-testid="stTabs"] [role="tablist"] {position: relative; z-index: 999995; width: fit-content; max-width: 100%;}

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
.mcard-banner {height: 150px;}
.mgrid {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); grid-auto-rows: 1fr; gap: 1.2rem; margin-bottom: 1.2rem;}
@media (max-width: 1100px) {.mgrid {grid-template-columns: repeat(2, minmax(0, 1fr));}}
@media (max-width: 700px) {.mgrid {grid-template-columns: 1fr;}}
.mgrid .mcard {margin: 0; animation: none;}
.mgrid .mcard:hover {transform: none;}
.mgrid .mcard:has(details[open]) {overflow: visible;}
.zoom summary {list-style: none; cursor: zoom-in; display: block; position: relative;}
.zoom summary::-webkit-details-marker {display: none;}
.zoom .mcard-banner {border-radius: 17px 17px 0 0;}
.zoom-hint {position: absolute; right: .6rem; bottom: .6rem; background: rgba(10,30,56,.8); color: #fff; font-size: .78rem;
  font-weight: 600; padding: .2rem .65rem; border-radius: 999px;}
.zoom[open] summary {cursor: zoom-out;}
.zoom[open] summary::after {content: ""; position: fixed; inset: 0; background: rgba(8,18,34,.82); z-index: 1000000;}
.zoom-pop {position: fixed; left: 50%; top: 50%; transform: translate(-50%, -50%); z-index: 1000001; pointer-events: none;
  background: #fff; border-radius: 18px; padding: .9rem; width: min(92vw, 640px); text-align: center;
  box-shadow: 0 30px 70px rgba(0,0,0,.45);}
.zoom-img {display: block; width: 100%; height: min(66vh, 600px); object-fit: contain; border-radius: 12px; background-color: #F3EDDD;}
.zoom-pattern {background-size: auto;}
.zoom-title {font-family: 'Playfair Display', Georgia, serif !important; font-weight: 700; color: var(--navy); font-size: 1.3rem; margin-top: .7rem;}
.zoom-close {color: var(--muted); font-size: .88rem;}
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

    # Pencampuran proporsional: alpha 0 = gambar asli, alpha 1 = peta warna saja
    overlayed = (1.0 - alpha) * base + alpha * hm_color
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
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.05,
        help="0 = hanya gambar asli, 1 = hanya peta warna. Tidak mengubah hasil klasifikasi.",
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

def search_box() -> str:
    """Kotak cari yang bereaksi per huruf; kembali ke kotak biasa jika paket belum terpasang."""
    label = "Cari motif atau daerah asal"
    hint = "Contoh: parang, Cirebon, Jawa Barat ..."
    if st_keyup is None:
        return st.text_input(label, placeholder=hint)
    return st_keyup(label, placeholder=hint, debounce=250, key="cari_motif") or ""


def motif_matches(slug: str, q: str) -> bool:
    """Cocok jika ada kata pada nama motif atau daerah asal yang diawali huruf yang diketik."""
    text = f"{pretty_name(slug)} {get_info(slug).get('asal', '')}".lower()
    return re.search(r"\b" + re.escape(q), text) is not None


@getattr(st, "fragment", lambda f: f)  # hanya bagian galeri yang dimuat ulang saat mengetik
def motif_gallery():
    query = search_box()
    q = query.strip().lower()

    sorted_classes = sorted(class_names, key=pretty_name)
    if q:
        sorted_classes = [s for s in sorted_classes if motif_matches(s, q)]
    if not sorted_classes:
        st.info("Tidak ada motif yang cocok dengan pencarian tersebut.")

    cards = []
    for slug in sorted_classes:
        info = get_info(slug)
        name = esc(pretty_name(slug))
        origin = f'<div><div class="motif-origin">📍 {esc(info["asal"])}</div></div>' if info.get("asal") else ""
        desc = esc(info["deskripsi"]) if info.get("deskripsi") else "Keterangan belum tersedia."
        cards.append(
            f'<div class="mcard"><details class="zoom"><summary title="Klik untuk memperbesar">'
            f'<div class="mcard-banner" style="{motif_bg_css(slug)}"></div><span class="zoom-hint">🔍 Perbesar</span></summary>'
            f'<div class="zoom-pop">{zoom_html(slug)}<div class="zoom-title">{name}</div>'
            f'<div class="zoom-close">Klik di mana saja untuk menutup</div></div></details>'
            f'<div class="mcard-body"><div class="motif-name">{name}</div>{origin}'
            f'<div class="motif-desc">{desc}</div></div></div>'
        )
    if cards:
        st.markdown(f'<div class="mgrid">{"".join(cards)}</div>', unsafe_allow_html=True)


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
    motif_gallery()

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
