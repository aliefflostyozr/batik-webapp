"""
Website Klasifikasi Motif Batik — CNN (MobileNetV2) + Grad-CAM (XAI)
======================================================================
Aplikasi ini adalah implementasi web (Streamlit) dari model yang dilatih
pada notebook `Klasifikasi_Batik_CNN_GradCAM.ipynb` (Model 1 - MobileNetV2).

Cara menjalankan:
    streamlit run app.py

Yang dibutuhkan sebelum menjalankan:
    models/model_batik_final.keras   -> hasil model.save() dari notebook
    models/class_names.json          -> daftar nama kelas hasil training

Lihat README.md untuk detail penempatan file & deployment.
"""

import json
import os

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ----------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------
IMG_SIZE = 224  # HARUS SAMA dengan IMG_SIZE saat training di notebook
WEIGHTS_PATH = os.path.join("models", "model_batik_final.weights.h5")
CLASS_NAMES_PATH = os.path.join("models", "class_names.json")

st.set_page_config(
    page_title="Klasifikasi Motif Batik | CNN + Grad-CAM",
    page_icon="🧵",
    layout="wide",
)


# ----------------------------------------------------------------------
# BANGUN ARSITEKTUR MODEL — HARUS PERSIS SAMA dengan sel pembuatan
# model di notebook (Model 1: MobileNetV2). Dengan membangun arsitektur
# langsung di kode (bukan mengandalkan keras.models.load_model() untuk
# membaca kembali seluruh graf + metadata), kita menghindari masalah
# ketidakcocokan versi Keras antara Colab (tempat training) dan lokal
# (tempat aplikasi ini jalan) — load_weights() hanya memuat angka-angka
# bobot, jauh lebih toleran terhadap perbedaan versi minor Keras
# dibanding deserialisasi model penuh.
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

    # weights=None: kita TIDAK mengunduh bobot ImageNet di sini karena
    # seluruh bobot (termasuk backbone) akan ditimpa oleh load_weights()
    # di bawah. Ini juga membuat aplikasi bisa jalan tanpa koneksi internet.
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


# ----------------------------------------------------------------------
# LOAD MODEL & CLASS NAMES (di-cache supaya tidak reload setiap interaksi)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def load_model_and_classes():
    if not os.path.exists(WEIGHTS_PATH):
        return None, None, None, (
            f"File weights tidak ditemukan di '{WEIGHTS_PATH}'. "
            "Pastikan sudah mengekspor model.save_weights(...) dari notebook "
            "dan menaruhnya di folder models/ (lihat README.md)."
        )
    if not os.path.exists(CLASS_NAMES_PATH):
        return None, None, None, f"File class_names.json tidak ditemukan di '{CLASS_NAMES_PATH}'."

    with open(CLASS_NAMES_PATH, "r") as f:
        class_names = json.load(f)

    model, base_model = build_model(num_classes=len(class_names), img_size=IMG_SIZE)
    model.load_weights(WEIGHTS_PATH)

    return model, base_model, class_names, None


@st.cache_resource(show_spinner=False)
def build_gradcam_submodels(_model, _base_model):
    """
    Karena base_model (backbone MobileNetV2) sudah kita bangun secara
    eksplisit di build_model(), di sini kita tidak perlu lagi mencarinya
    di dalam graf model — langsung pakai referensinya.
    """
    # Cari layer konvolusi terakhir di dalam backbone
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

    # Sub-model classifier: dari layer setelah base_model (GAP, Dropout, Dense, ...)
    base_model_index = _model.layers.index(_base_model)
    classifier_input = keras.Input(shape=_base_model.output.shape[1:])
    x = classifier_input
    for layer in _model.layers[base_model_index + 1:]:
        x = layer(x)
    classifier_model = keras.Model(classifier_input, x)

    return last_conv_layer_model, classifier_model, last_conv_layer_name


# ----------------------------------------------------------------------
# PREPROCESSING — HARUS SAMA PERSIS dengan fungsi `load_and_preprocess`
# pada notebook (resize_with_pad, tanpa normalisasi manual karena
# preprocess_input MobileNetV2 sudah termasuk di dalam graf model).
# ----------------------------------------------------------------------
def preprocess_for_model(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.convert("RGB")
    img_array = keras.utils.img_to_array(img)  # (H, W, 3), float32, 0-255
    img_array = tf.image.resize_with_pad(img_array, IMG_SIZE, IMG_SIZE)
    img_array = tf.cast(img_array, tf.float32)
    img_array = tf.expand_dims(img_array, axis=0)  # (1, IMG_SIZE, IMG_SIZE, 3)
    return img_array.numpy()


def make_gradcam_heatmap(img_array, last_conv_layer_model, classifier_model, pred_index=None):
    """
    Sama seperti fungsi pada notebook, tapi input di sini WAJIB berupa gambar
    yang sudah di-resize_with_pad ke (1, IMG_SIZE, IMG_SIZE, 3) dalam skala
    0-255 (belum di-preprocess_input), karena preprocess_input akan
    diterapkan manual di sini sebelum masuk ke last_conv_layer_model
    (last_conv_layer_model dimulai dari base_model.input, yaitu SETELAH
    preprocess_input pada graf model asli).
    """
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
    return heatmap.numpy(), int(pred_index), preds.numpy()[0]


def overlay_gradcam(original_pil_image: Image.Image, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    img = original_pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    img = keras.utils.img_to_array(img)

    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    jet_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    jet_heatmap = cv2.cvtColor(jet_heatmap, cv2.COLOR_BGR2RGB)

    overlayed = jet_heatmap * alpha + img
    overlayed = np.clip(overlayed, 0, 255).astype("uint8")
    return overlayed


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🧵 Klasifikasi Motif Batik dengan CNN + Grad-CAM")
st.caption(
    "Unggah gambar motif batik untuk diklasifikasikan oleh model CNN "
    "(Transfer Learning MobileNetV2), lengkap dengan visualisasi Grad-CAM "
    "yang menunjukkan area gambar yang paling menentukan keputusan model."
)

model, base_model, class_names, load_error = load_model_and_classes()

if load_error:
    st.error(load_error)
    st.info(
        "Letakkan file berikut di folder `models/` sebelum menjalankan aplikasi:\n\n"
        "- `model_batik_final.weights.h5` (hasil `model.save_weights(...)` dari notebook)\n"
        "- `class_names.json` (daftar nama kelas hasil training)\n\n"
        "Lihat README.md untuk detail lengkap."
    )
    st.stop()

with st.sidebar:
    st.header("⚙️ Pengaturan")
    top_k = st.slider("Jumlah prediksi teratas ditampilkan", min_value=1, max_value=min(10, len(class_names)), value=5)
    gradcam_alpha = st.slider("Intensitas overlay Grad-CAM", min_value=0.1, max_value=0.8, value=0.4, step=0.05)
    show_gradcam = st.checkbox("Tampilkan Grad-CAM", value=True)
    st.markdown("---")
    st.caption(f"Model dimuat dari: `{WEIGHTS_PATH}`")
    st.caption(f"Jumlah kelas: {len(class_names)}")

uploaded_file = st.file_uploader(
    "Unggah gambar motif batik (jpg / jpeg / png)",
    type=["jpg", "jpeg", "png", "bmp", "jfif"],
)

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Gambar Input")
        st.image(pil_image, use_container_width=True)

    # ---- Prediksi ----
    img_array = preprocess_for_model(pil_image)  # (1, IMG_SIZE, IMG_SIZE, 3), 0-255
    pred_probs = model.predict(img_array, verbose=0)[0]
    pred_idx = int(np.argmax(pred_probs))
    pred_label = class_names[pred_idx]
    pred_confidence = float(pred_probs[pred_idx])

    with col1:
        st.markdown(
            f"### Hasil Prediksi: **{pred_label}**\n"
            f"Kepercayaan model: **{pred_confidence * 100:.2f}%**"
        )

        # Top-k bar chart
        top_indices = np.argsort(pred_probs)[::-1][:top_k]
        top_scores = {class_names[i]: float(pred_probs[i]) for i in top_indices}
        st.markdown(f"**Top-{top_k} Prediksi:**")
        st.bar_chart(top_scores)

    # ---- Grad-CAM ----
    if show_gradcam:
        with col2:
            st.subheader("Grad-CAM — Area Fokus Model")
            try:
                last_conv_layer_model, classifier_model, conv_name = build_gradcam_submodels(model, base_model)
                heatmap, gc_pred_idx, gc_probs = make_gradcam_heatmap(
                    img_array, last_conv_layer_model, classifier_model
                )
                overlayed = overlay_gradcam(pil_image, heatmap, alpha=gradcam_alpha)
                st.image(overlayed, use_container_width=True)
                st.caption(f"Layer konvolusi yang divisualisasikan: `{conv_name}`")
            except Exception as e:
                st.warning(f"Grad-CAM tidak dapat ditampilkan: {e}")

    st.markdown("---")
    with st.expander("Lihat semua probabilitas kelas"):
        full_scores = {class_names[i]: float(pred_probs[i]) for i in range(len(class_names))}
        sorted_scores = dict(sorted(full_scores.items(), key=lambda x: x[1], reverse=True))
        st.dataframe(
            {"Kelas": list(sorted_scores.keys()), "Probabilitas": [f"{v*100:.2f}%" for v in sorted_scores.values()]},
            use_container_width=True,
        )
else:
    st.info("⬆️ Silakan unggah gambar motif batik untuk memulai klasifikasi.")
