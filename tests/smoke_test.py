"""
Uji cepat: memastikan seluruh pipeline berjalan tanpa error.

Memakai sinyal ECG tiruan, jadi bisa dijalankan tanpa dataset MIT-BIH
dan tanpa koneksi internet. Berguna untuk memastikan environment sudah
benar sebelum demo.

Jalankan dari folder utama proyek:
    python tests/smoke_test.py

Catatan: hasil akurasi dari uji ini TIDAK berarti apa-apa secara ilmiah -
sinyal tiruan sengaja dibuat mudah dipisahkan. Yang diuji di sini hanya
apakah kodenya berjalan, bukan seberapa bagus modelnya.
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import features, load_data, models, preprocessing, segmentation  # noqa: E402


def check(name, condition, detail=""):
    status = "OK  " if condition else "GAGAL"
    print(f"[{status}] {name}" + (f"  -> {detail}" if detail else ""))
    if not condition:
        raise AssertionError(name)


def main():
    print("=" * 62)
    print("  SMOKE TEST - pipeline klasifikasi beat ECG")
    print("=" * 62)

    # 1. Pembuatan sinyal tiruan
    signal, fs, samples, symbols = load_data.make_synthetic_record(
        n_normal=300, n_pvc=150, seed=0)
    check("Sinyal tiruan dibuat", len(signal) > 0, f"{len(signal)} sampel, fs={fs}")
    check("Anotasi dibuat", len(samples) == len(symbols), f"{len(samples)} anotasi")

    # 2. Preprocessing
    clean = preprocessing.preprocess_signal(signal, fs=fs)
    check("Filter bandpass", len(clean) == len(signal) and np.all(np.isfinite(clean)))

    # 3. Segmentasi
    beats, labels, rr_df, positions = segmentation.extract_beat_segments(
        clean, samples, symbols, fs=fs)
    check("Segmentasi beat", beats.ndim == 2, f"matriks {beats.shape}")
    check("Jumlah label cocok", len(labels) == len(beats))
    check("Dua kelas tersedia", len(np.unique(labels)) == 2)
    check("Fitur RR lengkap", not rr_df.isna().any().any(), f"{rr_df.shape[1]} kolom")

    # 4. Penyeimbangan
    b, l, r = segmentation.balance_classes(beats, labels, rr_df)
    n0, n1 = int((l == 0).sum()), int((l == 1).sum())
    check("Kelas seimbang", n0 == n1, f"{n0} Normal : {n1} PVC")

    # 5. Ekstraksi fitur
    X = features.extract_features(b, rr_df=r, fs=fs)
    check("Matriks fitur terbentuk", X.shape[0] == len(l), f"{X.shape[1]} fitur")
    check("Tidak ada nilai tak hingga", np.all(np.isfinite(X.to_numpy())))
    groups = set(features.group_of(c) for c in X.columns)
    check("Semua grup fitur ada", groups >= {"stat", "morph", "rr", "wavelet", "stft"},
          ", ".join(sorted(groups)))

    # 6. Split dan training
    Xa = X.to_numpy()
    X_tr, X_te, y_tr, y_te = models.split_data(Xa, l)
    ratio = X_te.shape[0] / Xa.shape[0]
    check("Split 70/30", abs(ratio - 0.30) < 0.02, f"porsi uji {ratio:.2f}")

    model = models.get_models()["Random Forest"]
    model.fit(X_tr, y_tr)
    metrics, cm, _ = models.evaluate_model(model, X_te, y_te)
    check("Model bisa memprediksi", 0.0 <= metrics["accuracy"] <= 1.0,
          f"accuracy={metrics['accuracy']:.3f}, f1_pvc={metrics['f1_pvc']:.3f}")
    check("Confusion matrix 2x2", cm.shape == (2, 2))

    # 7. Cross-validation
    cv = models.cross_validate_models(X_tr, y_tr,
                                      models={"Decision Tree": models.get_models()["Decision Tree"]})
    check("Cross-validation jalan", "f1_mean" in cv.columns,
          f"f1={cv.iloc[0]['f1_mean']:.3f}")

    # 8. Feature importance
    imp = models.get_feature_importance(X, l, n_repeats=3)
    check("Feature importance terhitung", len(imp) == X.shape[1],
          f"teratas: {imp.iloc[0]['fitur']}")

    print("=" * 62)
    print("  SEMUA PEMERIKSAAN LOLOS - environment siap dipakai")
    print("=" * 62)
    return 0


if __name__ == "__main__":
    sys.exit(main())
