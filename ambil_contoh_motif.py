"""
Membuat foto contoh motif untuk galeri dashboard (1 foto per kelas).

Cara pakai (jalankan SEKALI di komputer Anda, dari folder batik-webapp):
    python ambil_contoh_motif.py "D:\\path\\ke\\folder\\dataset"

Skrip mendukung dua susunan folder:
  1) folder per kelas (sub-folder train/val/test diabaikan): nama kelas = nama folder;
  2) satu folder berisi file gambar langsung: nama kelas = nama file (mis. batik_parang.jpg).
Skrip memilih satu gambar per kelas, lalu menyimpannya sebagai assets/motif/<nama_kelas>.jpg dengan
ukuran kecil (maks. 640 px). Setelah itu cukup git add, commit, dan push.

Opsi:
    --out assets/motif   folder keluaran
    --pick median|first  cara memilih gambar (median = ukuran file median)
"""
import argparse
import os
import sys

from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".jfif", ".webp"}
SPLIT_NAMES = {"train", "training", "val", "valid", "validation", "test", "testing"}


def class_of(path: str, root: str) -> str:
    """Nama kelas = nama folder kelas; jika file langsung di folder dataset, pakai nama file."""
    parts = os.path.relpath(os.path.dirname(path), root).split(os.sep)
    for name in reversed(parts):
        if name and name != "." and name.lower() not in SPLIT_NAMES:
            return name
    return os.path.splitext(os.path.basename(path))[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default=os.path.join("assets", "motif"))
    ap.add_argument("--pick", choices=["median", "first"], default="median")
    args = ap.parse_args()

    groups: dict[str, list[str]] = {}
    for dirpath, _, files in os.walk(args.dataset):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in EXTS:
                full = os.path.join(dirpath, fn)
                cls = class_of(full, args.dataset)
                if cls:
                    groups.setdefault(cls, []).append(full)

    if not groups:
        print("Tidak ada gambar ditemukan di:", args.dataset)
        return 1

    os.makedirs(args.out, exist_ok=True)
    for cls in sorted(groups):
        files = sorted(groups[cls])
        if args.pick == "median":
            files = sorted(files, key=os.path.getsize)
        chosen = files[len(files) // 2] if args.pick == "median" else files[0]
        name = cls.strip().lower().replace(" ", "_").replace("-", "_")
        dest = os.path.join(args.out, name + ".jpg")
        with Image.open(chosen) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((640, 640))
            im.save(dest, "JPEG", quality=85, optimize=True)
        print(f"{cls:28s} <- {os.path.basename(chosen)}  ({len(files)} gambar)")
    print(f"\nSelesai: {len(groups)} kelas disimpan di {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())