# Dashboard Klasifikasi Motif Batik Indonesia (CNN + Grad-CAM)

**Klasifikasi Motif Batik Indonesia Menggunakan Metode CNN dan Explainable AI**
Penelitian tesis Magister Sistem Informasi — Munasyifa Alfiah (NIM 30000325410018)
Fakultas Sekolah Pascasarjana, Universitas Diponegoro

Dashboard berbasis **Streamlit** untuk mengklasifikasikan 18 motif batik memakai CNN
(transfer learning **MobileNetV2**) dan menampilkan **Grad-CAM** sebagai penjelasan keputusan model.

## Struktur Folder

```
batik-webapp/
├── app.py                          # aplikasi utama
├── motif_info.json                 # keterangan singkat tiap motif (opsional, bisa disunting)
├── ambil_contoh_motif.py           # skrip sekali jalan: ambil foto contoh tiap kelas dari dataset
├── assets/
│   ├── hasil/                      # gambar hasil penelitian (kurva, confusion matrix, Grad-CAM, dll.)
│   └── motif/                      # (opsional) foto contoh per kelas untuk galeri motif
├── requirements.txt
├── .streamlit/config.toml          # tema tampilan
└── models/
    ├── model_batik_final.weights.h5   # WAJIB: bobot model 18 kelas
    └── class_names.json               # WAJIB: 18 nama kelas, urutan sama dengan saat training
```

## Menyiapkan File Model

Di notebook (Colab), setelah training selesai:

```python
model.save_weights("model_batik_final.weights.h5")
with open("class_names.json", "w") as f:
    json.dump(list(class_names), f)
```

Salin kedua file ke folder `models/`. Urutan isi `class_names.json` harus sama dengan urutan kelas saat training.
Arsitektur di fungsi `build_model()` pada `app.py` harus identik dengan arsitektur saat training.

## Foto Contoh Motif (Opsional)

Galeri motif memakai pola ilustrasi bila folder `assets/motif/` kosong. Untuk menampilkan foto asli dari dataset:

```bash
python ambil_contoh_motif.py "D:\\path\\ke\\folder\\dataset"
```

Skrip memilih satu gambar per kelas dan menyimpannya sebagai `assets/motif/batik_<nama_kelas>.jpg`.
Nama file mengikuti nama folder kelas pada dataset. Setelah itu `git add`, `commit`, dan `push`.

## Menjalankan Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`.

## Deploy

Push ke GitHub (branch `main`), lalu hubungkan repo di [share.streamlit.io](https://share.streamlit.io)
dengan *Main file path* `app.py`. Setiap `git push` akan memperbarui aplikasi secara otomatis.

## Catatan

- `IMG_SIZE = 224` harus sama dengan ukuran input saat training.
- `motif_info.json` berisi keterangan umum tiap motif; sesuaikan dengan referensi tesis bila perlu.
- Sistem ini adalah prototipe penelitian dan bukan pengganti penilaian ahli batik.
