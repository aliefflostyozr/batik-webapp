# Website Klasifikasi Motif Batik (CNN + Grad-CAM)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan motif batik menggunakan model
CNN (Transfer Learning **MobileNetV2** — Model 1 dari notebook) dan menampilkan visualisasi
**Grad-CAM** sebagai penjelasan (XAI) atas keputusan model.

## 1. Struktur Folder

```
batik-webapp/
├── app.py                    # aplikasi utama Streamlit
├── requirements.txt
├── README.md
└── models/
    ├── model_batik_final.weights.h5   # <-- WAJIB: hasil model.save_weights() dari notebook
    └── class_names.json               # <-- WAJIB: daftar nama kelas dari notebook
```

## 2. Menyiapkan File Model

**Aplikasi ini memuat model dengan cara membangun ulang arsitektur MobileNetV2 di
kode Python (fungsi `build_model()` di `app.py`, persis sama dengan notebook), lalu
memuat bobot (*weights*) hasil training.** Pendekatan ini sengaja dipilih (bukan
`keras.models.load_model()` atas file `.keras` utuh) karena jauh lebih tahan
terhadap perbedaan versi Keras antara Google Colab (tempat training) dan komputer
lokal (tempat aplikasi ini dijalankan) — memuat bobot saja tidak melalui proses
deserialisasi arsitektur yang rapuh terhadap penambahan parameter baru di rilis
Keras yang lebih baru.

Tambahkan sel berikut di notebook, **setelah training Model 1 (MobileNetV2) selesai**,
lalu jalankan di Colab:

```python
model.save_weights("/content/drive/MyDrive/hasil_model_batik/model_batik_final.weights.h5")

with open("/content/drive/MyDrive/hasil_model_batik/class_names.json", "w") as f:
    json.dump(list(class_names), f)
```

**Unduh kedua file tersebut dari Google Drive**, lalu salin ke folder `models/` pada
project ini:

```
models/model_batik_final.weights.h5
models/class_names.json
```

> Catatan: Karena arsitektur dibangun ulang dari kode (bukan dari file), pastikan
> `IMG_SIZE`, jumlah unit Dense, dan urutan layer di `build_model()` pada `app.py`
> **selalu sinkron** dengan arsitektur di notebook. Jika kamu mengubah arsitektur
> di notebook (menambah layer, mengganti jumlah unit Dense, dll.), ubah juga
> `build_model()` di `app.py` dengan cara yang sama, lalu training ulang & ekspor
> ulang weights-nya.

## 3. Instalasi & Menjalankan Secara Lokal

```bash
# (opsional) buat virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# install dependencies
pip install -r requirements.txt

# jalankan aplikasi
streamlit run app.py
```

Aplikasi akan terbuka otomatis di browser pada `http://localhost:8501`.

## 4. Cara Pakai

1. Unggah gambar motif batik (jpg/jpeg/png).
2. Aplikasi menampilkan:
   - Label prediksi + tingkat kepercayaan (confidence).
   - Grafik Top-K probabilitas kelas.
   - Visualisasi **Grad-CAM** (area gambar yang paling memengaruhi keputusan model).
   - Tabel lengkap probabilitas semua kelas (bisa dibuka via expander).
3. Pengaturan tambahan (jumlah top-K, intensitas overlay Grad-CAM, tampilkan/sembunyikan
   Grad-CAM) tersedia di sidebar kiri.

## 5. Deploy Online (Gratis)

### Opsi A — Streamlit Community Cloud (paling cepat)
1. Push folder ini ke repository GitHub (public atau private).
2. Buka [share.streamlit.io](https://share.streamlit.io), login dengan GitHub.
3. Pilih repo & branch, set **Main file path** ke `app.py`.
4. Karena file model biasanya besar, pertimbangkan **Git LFS** untuk file
   `models/model_batik_final.keras`, atau host file model di Google Drive/HuggingFace
   Hub dan modifikasi `app.py` agar mengunduhnya saat pertama kali dijalankan
   (fungsi `load_model_and_classes()` adalah tempat yang tepat untuk menambahkan logika
   ini, sebelum `keras.models.load_model(...)` dipanggil).

### Opsi B — Hugging Face Spaces
1. Buat Space baru dengan SDK **Streamlit**.
2. Upload seluruh folder ini (termasuk `models/`) ke Space tersebut.
3. HF Spaces akan otomatis membaca `requirements.txt` dan menjalankan `app.py`.

## 6. Catatan Penting

- `IMG_SIZE = 224` pada `app.py` **harus sama** dengan `IMG_SIZE` yang dipakai saat
  training di notebook. Jika kamu mengubahnya di notebook, ubah juga di sini.
- Arsitektur model dibangun ulang di fungsi `build_model()` pada `app.py` — pastikan
  ini **selalu identik** dengan sel pembuatan model di notebook (jumlah/urutan layer,
  jumlah unit Dense, dll.), karena `load_weights()` memuat bobot berdasarkan urutan
  layer, bukan berdasarkan nama arsitektur.
- Jika suatu saat kamu mengubah arsitektur di notebook, training ulang, lalu ekspor
  ulang `model_batik_final.weights.h5`, dan cocokkan juga `build_model()` di `app.py`
  dengan perubahan yang sama sebelum menjalankan ulang aplikasi.
- Pendekatan "bangun arsitektur di kode + load_weights" ini dipilih khusus supaya
  aplikasi tidak lagi bergantung pada versi Keras yang persis sama antara Colab dan
  komputer lokal — masalah seperti `TypeError: ... could not be deserialized properly`
  yang muncul saat memakai `keras.models.load_model()` atas file `.keras` utuh
  seharusnya tidak terjadi lagi dengan pendekatan ini.
