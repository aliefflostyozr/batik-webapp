"""
Dashboard Klasifikasi Motif Batik Indonesia
CNN (MobileNetV2, Transfer Learning) + Explainable AI (Grad-CAM)
==================================================================
Penelitian tesis Magister Sistem Informasi
Peneliti : Munasyifa Alfiah (NIM 30000325410018)

Cara menjalankan:
    streamlit run app.py

File yang dibutuhkan di folder models/:
    model_batik_final.weights.h5   -> bobot model 18 kelas (model.save_weights)
    class_names.json               -> daftar 18 nama kelas, urutan sama dengan saat training

File opsional:
    motif_info.json                -> keterangan singkat tiap motif (asal & deskripsi)
"""

import html
import json
import os

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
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
THESIS_TITLE = "Klasifikasi Motif Batik Indonesia Menggunakan Metode CNN dan Explainable AI"

# Hasil pengujian (sesuai abstrak tesis)
ACC_BEFORE, LOSS_BEFORE = "80,74%", "0,8227"
ACC_AFTER, LOSS_AFTER = "83,33%", "0,7471"

st.set_page_config(
    page_title="Klasifikasi Motif Batik | CNN + Grad-CAM",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------
# GAYA TAMPILAN (CSS)
# ----------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}
footer {visibility: hidden;}
.hero {background: linear-gradient(135deg, #1E3A5F 0%, #2F5D8A 100%); color: #fff;
       padding: 1.8rem 2.2rem; border-radius: 14px; margin-bottom: 1.4rem;}
.hero-kicker {font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; opacity: .8; margin-bottom: .4rem;}
.hero-title {font-size: 2rem; font-weight: 700; line-height: 1.25; margin: 0 0 .5rem 0; color: #fff;}
.hero-sub {font-size: 1rem; opacity: .92; margin-bottom: 1rem; max-width: 820px; line-height: 1.55;}
.hero-meta {font-size: .88rem; opacity: .85; border-top: 1px solid rgba(255,255,255,.25); padding-top: .8rem;}
.card {background: #fff; border: 1px solid #E5E7EB; border-radius: 12px; padding: 1.2rem 1.4rem; margin-bottom: 1rem;}
.card-title {font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; color: #6B7280; margin-bottom: .4rem;}
.result-name {font-size: 1.9rem; font-weight: 700; color: #1E3A5F; line-height: 1.2; margin-bottom: .2rem;}
.result-conf {font-size: 1rem; color: #374151; margin-bottom: .7rem;}
.conf-track {height: 12px; background: #E5E7EB; border-radius: 6px; overflow: hidden; margin-bottom: .8rem;}
.conf-fill {height: 100%; background: #1E3A5F; border-radius: 6px;}
.badge {display: inline-block; padding: .25rem .7rem; border-radius: 999px; font-size: .82rem; font-weight: 600;}
.badge-high {background: #E6F4EA; color: #1E6B3A;}
.badge-mid {background: #FEF3C7; color: #92400E;}
.badge-low {background: #FDE8E8; color: #9B1C1C;}
.hint {font-size: .9rem; color: #4B5563; margin-top: .7rem; line-height: 1.55;}
.bar-row {display: flex; align-items: center; gap: .7rem; margin: .45rem 0;}
.bar-label {flex: 0 0 38%; font-size: .9rem; color: #1F2937;}
.bar-track {flex: 1; height: 10px; background: #E5E7EB; border-radius: 5px; overflow: hidden;}
.bar-fill {height: 100%; background: #9CB3CF; border-radius: 5px;}
.bar-fill.top {background: #1E3A5F;}
.bar-val {flex: 0 0 62px; text-align: right; font-size: .88rem; color: #374151; font-variant-numeric: tabular-nums;}
.legend {height: 12px; border-radius: 6px; background: linear-gradient(90deg,#00007F,#0000FF,#00FFFF,#FFFF00,#FF0000,#7F0000); margin-top: .5rem;}
.legend-labels {display: flex; justify-content: space-between; font-size: .8rem; color: #6B7280; margin-top: .25rem;}
.step {display: flex; gap: .8rem; align-items: flex-start; margin-bottom: .6rem;}
.step-no {flex: 0 0 30px; height: 30px; border-radius: 50%; background: #1E3A5F; color: #fff; font-weight: 700;
          display: flex; align-items: center; justify-content: center; font-size: .9rem;}
.step-text {font-size: .95rem; color: #374151; line-height: 1.5; padding-top: .15rem;}
.motif-name {font-weight: 700; color: #1E3A5F; font-size: 1rem;}
.motif-origin {font-size: .8rem; color: #8A6D3B; margin-bottom: .3rem;}
.motif-desc {font-size: .88rem; color: #4B5563; line-height: 1.5;}
.disclaimer {font-size: .85rem; color: #6B7280; border-left: 3px solid #C9B27C; padding-left: .8rem; line-height: 1.55;}
.app-footer {text-align: center; color: #9CA3AF; font-size: .82rem; margin-top: 2.5rem;}
</style>
"""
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
    """'batik-megamendung' -> 'Batik Megamendung'."""
    base = slug[6:] if slug.lower().startswith("batik-") else slug
    return "Batik " + base.replace("-", " ").replace("_", " ").title()


def show_image(img, caption=None):
    """Kompatibel lintas versi Streamlit (width='stretch' vs use_container_width)."""
    try:
        st.image(img, width="stretch", caption=caption)
    except TypeError:
        st.image(img, use_container_width=True, caption=caption)


def confidence_level(conf: float):
    if conf >= 0.80:
        return "badge-high", "Keyakinan tinggi", (
            "Model cukup yakin dengan hasil ini. Tetap disarankan membandingkannya "
            "dengan peta fokus (Grad-CAM) di bawah."
        )
    if conf >= 0.50:
        return "badge-mid", "Keyakinan sedang", (
            "Model cukup condong ke motif ini, namun ada kemungkinan motif lain. "
            "Perhatikan juga hasil alternatif pada daftar di bawah."
        )
    return "badge-low", "Keyakinan rendah", (
        "Model kurang yakin. Coba unggah foto yang lebih jelas dan fokus pada motif, "
        "atau mungkin motif pada gambar tidak termasuk dalam daftar motif yang dikenali model."
    )


def render_bars(items):
    rows = []
    for i, (name, prob) in enumerate(items):
        fill_cls = "bar-fill top" if i == 0 else "bar-fill"
        rows.append(
            f'<div class="bar-row"><div class="bar-label">{esc(pretty_name(name))}</div>'
            f'<div class="bar-track"><div class="{fill_cls}" style="width:{prob * 100:.1f}%"></div></div>'
            f'<div class="bar-val">{pct(prob, 1)}</div></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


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


@st.cache_data(show_spinner=False)
def load_motif_info():
    if os.path.exists(MOTIF_INFO_PATH):
        with open(MOTIF_INFO_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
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
<div class="hero-kicker">Penelitian Tesis · {esc(PROGRAM)}</div>
<div class="hero-title">Klasifikasi Motif Batik Indonesia</div>
<div class="hero-sub">Sistem pengenalan motif batik berbasis kecerdasan buatan (Convolutional Neural Network, MobileNetV2)
yang dilengkapi Explainable AI (Grad-CAM) agar dasar keputusan model dapat dilihat dan dipahami.</div>
<div class="hero-meta">Peneliti: <b>{esc(RESEARCHER)}</b> &nbsp;·&nbsp; NIM {esc(NIM)}</div>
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
    st.subheader("Pengaturan Tampilan")
    top_k = st.slider(
        "Jumlah hasil alternatif",
        min_value=1,
        max_value=min(10, len(class_names)),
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
    st.divider()
    st.subheader("Informasi Model")
    st.caption(
        f"Arsitektur: MobileNetV2 (transfer learning)  \n"
        f"Jumlah kelas motif: {len(class_names)}  \n"
        f"Akurasi data uji: {ACC_AFTER}  \n"
        f"Ukuran input: {IMG_SIZE}×{IMG_SIZE} piksel"
    )
    st.divider()
    st.caption(f"{RESEARCHER}  \nNIM {NIM}  \n{PROGRAM}")

# ----------------------------------------------------------------------
# HALAMAN UTAMA (TAB)
# ----------------------------------------------------------------------
tab_cls, tab_about, tab_motif, tab_guide = st.tabs(
    ["Klasifikasi", "Tentang Penelitian", "Daftar Motif", "Panduan Penggunaan"]
)

# ======================= TAB 1: KLASIFIKASI ============================
with tab_cls:
    st.markdown("#### Identifikasi Motif Batik")
    st.markdown(
        '<div class="step"><div class="step-no">1</div><div class="step-text">Unggah foto atau gambar kain batik '
        "pada kotak di bawah.</div></div>"
        '<div class="step"><div class="step-no">2</div><div class="step-text">Tunggu beberapa detik sampai sistem '
        "selesai menganalisis.</div></div>"
        '<div class="step"><div class="step-no">3</div><div class="step-text">Baca hasil motif, tingkat keyakinan, '
        "dan peta fokus model.</div></div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Pilih gambar motif batik (format JPG, JPEG, PNG, BMP, atau JFIF)",
        type=["jpg", "jpeg", "png", "bmp", "jfif"],
        help="Gunakan foto yang jelas, terang, dan didominasi oleh kain batik.",
    )

    if uploaded_file is None:
        st.info("Belum ada gambar. Silakan unggah gambar motif batik untuk memulai klasifikasi.")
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
        badge_cls, badge_text, hint_text = confidence_level(pred_conf)
        info = motif_info.get(pred_slug, {})

        col_img, col_res = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown("##### Gambar yang Diunggah")
            show_image(pil_image)

        with col_res:
            st.markdown("##### Hasil Klasifikasi")
            origin_html = (
                f'<div class="hint" style="margin-top:0;margin-bottom:.6rem;"><b>Asal:</b> {esc(info["asal"])}</div>'
                if info.get("asal")
                else ""
            )
            desc_html = f'<div class="hint">{esc(info["deskripsi"])}</div>' if info.get("deskripsi") else ""
            st.markdown(
                f'<div class="card"><div class="card-title">Motif terdeteksi</div>'
                f'<div class="result-name">{esc(pretty_name(pred_slug))}</div>'
                f'<div class="result-conf">Tingkat keyakinan model: <b>{pct(pred_conf)}</b></div>'
                f'<div class="conf-track"><div class="conf-fill" style="width:{pred_conf * 100:.1f}%"></div></div>'
                f'<span class="badge {badge_cls}">{badge_text}</span>'
                f'<div class="hint">{esc(hint_text)}</div></div>'
                f'<div class="card"><div class="card-title">Tentang motif ini</div>{origin_html}{desc_html}'
                f'{"" if (origin_html or desc_html) else "<div class=hint>Keterangan motif belum tersedia.</div>"}</div>',
                unsafe_allow_html=True,
            )

            top_indices = np.argsort(pred_probs)[::-1][:top_k]
            st.markdown(f"**Kemungkinan motif (Top-{top_k})**")
            render_bars([(class_names[i], float(pred_probs[i])) for i in top_indices])

        # ---------------- Grad-CAM ----------------
        if show_gradcam:
            st.divider()
            st.markdown("#### Peta Fokus Model (Grad-CAM)")
            st.caption(
                f"Bagian berwarna merah–kuning adalah area gambar yang paling berpengaruh ketika model "
                f"menetapkan hasil “{pretty_name(pred_slug)}”. Bagian berwarna biru berpengaruh kecil."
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
    st.markdown(f"#### {esc(THESIS_TITLE)}")
    st.caption(f"{RESEARCHER} · NIM {NIM} · {PROGRAM}")

    st.markdown("##### Ringkasan Hasil Pengujian")
    m1, m2, m3 = st.columns(3)
    m1.metric("Akurasi sebelum fine-tuning", ACC_BEFORE, help=f"Loss: {LOSS_BEFORE}")
    m2.metric("Akurasi setelah fine-tuning", ACC_AFTER, delta="+2,59 poin persentase", help=f"Loss: {LOSS_AFTER}")
    m3.metric("Jumlah kelas motif", "18")
    st.caption(
        f"Loss data uji: {LOSS_BEFORE} (sebelum fine-tuning) menjadi {LOSS_AFTER} (setelah fine-tuning). "
        "Enam dari 18 kelas mengalami penurunan F1-score setelah fine-tuning, sedangkan 12 kelas lainnya "
        "meningkat atau tetap."
    )

    st.markdown("##### Abstrak")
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

    st.markdown("##### Metode Singkat")
    st.markdown(
        "- **Data:** hasil kurasi dataset publik *Indonesian Batik Motifs* (Kaggle) menjadi 18 kelas motif; "
        "pembagian data latih, validasi, dan uji 70% : 20% : 10%.\n"
        "- **Model:** CNN dengan *transfer learning* MobileNetV2 (pra-latih ImageNet).\n"
        "- **Pelatihan dua tahap:** (1) *feature extraction* dengan backbone dibekukan; "
        "(2) *fine-tuning* dengan 30 lapisan teratas backbone dibuka.\n"
        "- **Explainable AI:** Grad-CAM pada layer konvolusi terakhir backbone (Conv_1) untuk menampilkan area "
        "gambar yang berkontribusi pada keputusan model."
    )

# ======================= TAB 3: DAFTAR MOTIF ===========================
with tab_motif:
    st.markdown("#### Daftar Motif yang Dikenali Model")
    st.caption(f"Model ini dilatih untuk mengenali {len(class_names)} motif batik berikut.")
    ncols = 3
    sorted_classes = sorted(class_names, key=pretty_name)
    for row_start in range(0, len(sorted_classes), ncols):
        cols = st.columns(ncols, gap="medium")
        for col, slug in zip(cols, sorted_classes[row_start:row_start + ncols]):
            info = motif_info.get(slug, {})
            origin = f'<div class="motif-origin">{esc(info["asal"])}</div>' if info.get("asal") else ""
            desc = esc(info["deskripsi"]) if info.get("deskripsi") else "Keterangan belum tersedia."
            with col:
                st.markdown(
                    f'<div class="card"><div class="motif-name">{esc(pretty_name(slug))}</div>{origin}'
                    f'<div class="motif-desc">{desc}</div></div>',
                    unsafe_allow_html=True,
                )

# ======================= TAB 4: PANDUAN ================================
with tab_guide:
    st.markdown("#### Panduan Penggunaan")

    with st.expander("Cara menggunakan dashboard", expanded=True):
        st.markdown(
            "1. Buka tab **Klasifikasi**.\n"
            "2. Klik tombol **Browse files** (atau seret gambar) pada kotak unggah, lalu pilih foto motif batik.\n"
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
            f"(termasuk gambar non-batik) tetap akan diberi prediksi terdekat.\n"
            f"- Akurasi pada data uji adalah **{ACC_AFTER}**, sehingga sebagian gambar dapat salah diklasifikasikan.\n"
            "- Sistem ini adalah prototipe penelitian dan bukan pengganti penilaian ahli batik."
        )

st.markdown(
    f'<div class="app-footer">{esc(THESIS_TITLE)}<br>© 2026 {esc(RESEARCHER)} · {esc(PROGRAM)}</div>',
    unsafe_allow_html=True,
)
