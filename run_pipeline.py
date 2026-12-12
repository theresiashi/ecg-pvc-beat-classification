"""
Pipeline lengkap klasifikasi beat ECG Normal vs PVC, sekali jalan.

Pakai:
    python run_pipeline.py                 # jalan penuh, semua gambar disimpan
    python run_pipeline.py --show          # sekaligus tampilkan gambar di layar
    python run_pipeline.py --synthetic     # uji pipeline tanpa dataset asli

Semua gambar masuk ke folder figures/, semua tabel hasil ke folder results/.
"""

import argparse
import sys
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd

from src import config, features, load_data, models, preprocessing, segmentation
from src import visualization as viz

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 50)


def header(n, text):
    print(f"\n{'=' * 74}\n  TAHAP {n}: {text}\n{'=' * 74}")


def prepare_record(record_name, synthetic=False, seed=0, balance=True, n_per_class=None):
    """
    Muat satu record lalu olah sampai jadi beat tersegmentasi.

    Returns
    -------
    dict berisi signal, beats, labels, rr_df, positions, dan ringkasan anotasi.
    """
    if synthetic:
        signal, fs, ann_samples, ann_symbols = load_data.make_synthetic_record(seed=seed)
    else:
        signal, fs, ann_samples, ann_symbols = load_data.load_record(record_name)

    ann_summary = load_data.summarize_annotations(ann_symbols)
    clean = preprocessing.preprocess_signal(signal, fs=fs)

    beats, labels, rr_df, positions = segmentation.extract_beat_segments(
        clean, ann_samples, ann_symbols, fs=fs
    )

    result = {
        "record": record_name,
        "fs": fs,
        "signal": clean,
        "ann_summary": ann_summary,
        "beats_raw": beats,
        "labels_raw": labels,
        "rr_raw": rr_df,
        "positions": positions,
    }

    if balance:
        b, l, r = segmentation.balance_classes(beats, labels, rr_df, n_per_class=n_per_class)
        result.update({"beats": b, "labels": l, "rr": r})
    else:
        result.update({"beats": beats, "labels": labels, "rr": rr_df})

    return result


def main(args):
    t0 = time.time()
    show = args.show
    if not show:
        matplotlib.use("Agg")  # mode headless: gambar langsung disimpan tanpa jendela

    # ======================================================================
    header(1, f"MUAT DATA & POSISI BEAT - record {config.TRAIN_RECORD}")
    # ======================================================================
    train = prepare_record(config.TRAIN_RECORD, synthetic=args.synthetic,
                           seed=0, balance=False)

    print(f"Sampling rate        : {train['fs']} Hz")
    print(f"Panjang sinyal       : {len(train['signal'])} sampel "
          f"({len(train['signal'])/train['fs']/60:.1f} menit)")
    print("\nDistribusi simbol anotasi (seluruh record):")
    for sym, count in list(train["ann_summary"].items())[:10]:
        tag = ""
        if sym == "N":
            tag = "  <- beat Normal"
        elif sym == "V":
            tag = "  <- beat PVC"
        print(f"   {sym!r:>5} : {count:>6}{tag}")

    print("\nBeat yang berhasil disegmentasi (sebelum penyeimbangan):")
    print(segmentation.beat_summary(train["labels_raw"]).to_string(index=False))

    print("\nContoh 10 posisi beat pertama (indeks sampel):")
    print("  ", train["positions"][:10].tolist())

    viz.plot_signal_with_beats(
        train["signal"], train["positions"], train["labels_raw"], fs=train["fs"],
        start_sec=0, duration_sec=10,
        title=f"Record {config.TRAIN_RECORD} - sinyal terfilter dan posisi beat",
        save_as="01_sinyal_dan_posisi_beat.png", show=show)

    viz.plot_beat_counts(
        segmentation.beat_summary(train["labels_raw"]),
        title=f"Record {config.TRAIN_RECORD} - sebelum penyeimbangan",
        save_as="02_distribusi_beat_sebelum_balance.png", show=show)

    # ======================================================================
    header(2, "PENYEIMBANGAN KELAS")
    # ======================================================================
    beats, labels, rr_df = segmentation.balance_classes(
        train["beats_raw"], train["labels_raw"], train["rr_raw"],
        n_per_class=config.N_PER_CLASS)

    summary = segmentation.beat_summary(labels)
    print(summary.to_string(index=False))
    print(f"\nUkuran matriks beat  : {beats.shape}  (n_beat x panjang_window)")

    viz.plot_beat_counts(summary, title="Setelah penyeimbangan (undersampling Normal)",
                         save_as="03_distribusi_beat_setelah_balance.png", show=show)

    # ======================================================================
    header(3, "VISUALISASI BENTUK BEAT")
    # ======================================================================
    viz.plot_beat_overlay(beats, labels, fs=train["fs"],
                          save_as="04_overlay_beat_per_kelas.png", show=show)
    viz.plot_mean_comparison(beats, labels, fs=train["fs"],
                             save_as="05_perbandingan_mean_beat.png", show=show)

    mean_n = beats[labels == 0].mean(axis=0)
    mean_v = beats[labels == 1].mean(axis=0)
    print(f"Mean amplitudo window - Normal : {mean_n.mean():+.4f}")
    print(f"Mean amplitudo window - PVC    : {mean_v.mean():+.4f}")
    print(f"Puncak rata-rata      - Normal : {np.abs(mean_n).max():.4f}")
    print(f"Puncak rata-rata      - PVC    : {np.abs(mean_v).max():.4f}")
    print("\nCatatan: kalau selisih mean saja sudah terlihat, berarti fitur mean")
    print("punya daya pisah. Tapi mean sendirian biasanya belum cukup - itu")
    print("sebabnya kita tambahkan std, skewness, morfologi, RR, dan wavelet.")

    viz.plot_wavelet_decomposition(beats, labels,
                                   save_as="06_dekomposisi_wavelet.png", show=show)
    viz.plot_stft_spectrogram(beats, labels, fs=train["fs"],
                              save_as="07_spektrogram_stft.png", show=show)

    # ======================================================================
    header(4, "EKSTRAKSI FITUR")
    # ======================================================================
    X_df = features.extract_features(beats, rr_df=rr_df, fs=train["fs"])
    X_df = X_df.replace([np.inf, -np.inf], np.nan).fillna(X_df.median(numeric_only=True))

    print(f"Matriks fitur : {X_df.shape[0]} beat x {X_df.shape[1]} fitur\n")
    print(features.feature_group_table(X_df).to_string(index=False))

    stat_cols = [c for c in X_df.columns if c.startswith("stat_")][:8]
    viz.plot_feature_distributions(X_df, labels, features=stat_cols,
                                   save_as="08_distribusi_fitur_statistik.png", show=show)
    viz.plot_correlation_heatmap(X_df, max_features=25,
                                 save_as="09_korelasi_antar_fitur.png", show=show)
    viz.plot_pca_scatter(X_df, labels, save_as="10_pca_ruang_fitur.png", show=show)

    # ======================================================================
    header(5, "SPLIT 70/30 DAN CROSS-VALIDATION")
    # ======================================================================
    X = X_df.to_numpy()
    X_train, X_test, y_train, y_test = models.split_data(X, labels)
    print(f"Data latih : {X_train.shape[0]} beat")
    print(f"Data uji   : {X_test.shape[0]} beat")
    print(f"Proporsi PVC di latih : {y_train.mean():.3f}  |  di uji : {y_test.mean():.3f}")

    print(f"\nStratified {config.CV_FOLDS}-fold cross-validation pada data latih:")
    cv_results = models.cross_validate_models(X_train, y_train)
    print(cv_results.round(4).to_string(index=False))
    cv_results.to_csv(config.RESULTS_DIR / "cv_perbandingan_model.csv", index=False)

    viz.plot_model_comparison(cv_results, title="Cross-validation pada data latih",
                              save_as="11_perbandingan_model_cv.png", show=show)

    best_name = cv_results.iloc[0]["model"]
    print(f"\nModel terbaik menurut cross-validation: {best_name}")

    # ======================================================================
    header(6, "EVALUASI PADA DATA UJI 30%")
    # ======================================================================
    best_model = models.get_models()[best_name]
    best_model.fit(X_train, y_train)
    metrics, cm, report = models.evaluate_model(best_model, X_test, y_test)

    for k, v in metrics.items():
        print(f"  {k:<16}: {v:.4f}")
    print("\n" + report)

    viz.plot_confusion_matrix(
        cm, title=f"{best_name} - data uji 30% (record {config.TRAIN_RECORD})",
        save_as="12_confusion_matrix_uji_internal.png", show=show)

    # ======================================================================
    header(7, "PERBANDINGAN KOMBINASI FITUR")
    # ======================================================================
    def cols_of(*groups):
        return [c for c in X_df.columns if features.group_of(c) in groups]

    feature_sets = {
        "stat saja": cols_of("stat"),
        "morph saja": cols_of("morph"),
        "RR saja": cols_of("rr"),
        "wavelet saja": cols_of("wavelet"),
        "STFT saja": cols_of("stft"),
        "stat + morph": cols_of("stat", "morph"),
        "stat + RR": cols_of("stat", "rr"),
        "morph + RR": cols_of("morph", "rr"),
        "stat + morph + RR": cols_of("stat", "morph", "rr"),
        "wavelet + RR": cols_of("wavelet", "rr"),
        "semua fitur": list(X_df.columns),
    }

    comparison = models.compare_feature_sets(X_df, labels, feature_sets)
    print(comparison.round(4).to_string(index=False))
    comparison.to_csv(config.RESULTS_DIR / "perbandingan_kombinasi_fitur.csv", index=False)

    viz.plot_feature_set_comparison(comparison,
                                    save_as="13_trade_off_jumlah_fitur.png", show=show)

    # ======================================================================
    header(8, "FITUR PALING BERPENGARUH & JUMLAH FITUR MINIMAL")
    # ======================================================================
    importance = models.get_feature_importance(X_df, labels)
    print("15 fitur teratas:")
    print(importance.head(15).round(5).to_string(index=False))
    importance.to_csv(config.RESULTS_DIR / "feature_importance.csv", index=False)

    viz.plot_feature_importance(importance, top_n=20,
                                save_as="14_feature_importance.png", show=show)

    minimal = models.minimal_feature_search(X_df, labels, importance, max_k=12)
    print("\nPerforma saat fitur ditambah satu per satu:")
    print(minimal.round(4).to_string(index=False))
    minimal.to_csv(config.RESULTS_DIR / "pencarian_fitur_minimal.csv", index=False)

    viz.plot_minimal_feature_curve(minimal, save_as="15_kurva_fitur_minimal.png", show=show)

    best_f1 = minimal["f1_mean"].max()
    cukup = minimal[minimal["f1_mean"] >= best_f1 - 0.01]
    k_min = int(cukup["k"].min())
    top_features = importance["fitur"].head(k_min).tolist()
    print(f"\nDengan {k_min} fitur saja, F1 sudah dalam 0.01 dari hasil terbaik.")
    print(f"Fitur tersebut: {top_features}")

    # ======================================================================
    header(9, f"UJI INDEPENDEN - record {config.TEST_RECORD} (pasien berbeda)")
    # ======================================================================
    print("Model dilatih ulang memakai SELURUH data record "
          f"{config.TRAIN_RECORD}, lalu diuji pada record {config.TEST_RECORD}")
    print("yang belum pernah dilihat sama sekali. Ini evaluasi inter-patient:")
    print("ukuran sejujurnya apakah model benar-benar bisa digeneralisasi.\n")

    ext = prepare_record(config.TEST_RECORD, synthetic=args.synthetic, seed=1,
                         balance=True, n_per_class=None)
    print(segmentation.beat_summary(ext["labels_raw"]).to_string(index=False))
    print(f"\nSetelah diseimbangkan: {len(ext['labels'])} beat "
          f"({int((ext['labels'] == 0).sum())} Normal, {int((ext['labels'] == 1).sum())} PVC)")

    X_ext_df = features.extract_features(ext["beats"], rr_df=ext["rr"], fs=ext["fs"])
    X_ext_df = X_ext_df.replace([np.inf, -np.inf], np.nan)
    X_ext_df = X_ext_df.reindex(columns=X_df.columns)  # samakan urutan & kelengkapan kolom
    X_ext_df = X_ext_df.fillna(X_df.median(numeric_only=True))

    final_model = models.get_models()[best_name]
    final_model.fit(X, labels)
    ext_metrics, ext_cm, ext_report = models.evaluate_model(
        final_model, X_ext_df.to_numpy(), ext["labels"])

    print(f"\nHasil pada record {config.TEST_RECORD}:")
    for k, v in ext_metrics.items():
        print(f"  {k:<16}: {v:.4f}")
    print("\n" + ext_report)

    viz.plot_confusion_matrix(
        ext_cm, title=f"{best_name} - uji independen record {config.TEST_RECORD}",
        save_as="16_confusion_matrix_uji_record208.png", show=show)

    # ======================================================================
    header(10, "RINGKASAN")
    # ======================================================================
    ringkasan = pd.DataFrame(
        [
            {"evaluasi": f"CV {config.CV_FOLDS}-fold (latih, record {config.TRAIN_RECORD})",
             "accuracy": np.nan, "f1_pvc": cv_results.iloc[0]["f1_mean"]},
            {"evaluasi": f"Uji 30% (record {config.TRAIN_RECORD})",
             "accuracy": metrics["accuracy"], "f1_pvc": metrics["f1_pvc"]},
            {"evaluasi": f"Uji independen (record {config.TEST_RECORD})",
             "accuracy": ext_metrics["accuracy"], "f1_pvc": ext_metrics["f1_pvc"]},
        ]
    )
    ringkasan.insert(0, "model", best_name)
    print(ringkasan.round(4).to_string(index=False))
    ringkasan.to_csv(config.RESULTS_DIR / "ringkasan_hasil.csv", index=False)

    drop = metrics["f1_pvc"] - ext_metrics["f1_pvc"]
    print(f"\nSelisih F1 antara uji internal dan uji independen: {drop:+.4f}")
    if drop > 0.05:
        print("Penurunan ini wajar dan memang yang diharapkan: morfologi PVC")
        print("berbeda antar pasien, jadi model yang dilatih pada satu pasien")
        print("tidak otomatis bekerja sama baiknya pada pasien lain.")
        print("Justru inilah temuan yang menarik untuk dibahas di laporan.")
    else:
        print("Penurunan kecil - model cukup bisa digeneralisasi antar pasien.")

    print(f"\nSelesai dalam {time.time() - t0:.1f} detik.")
    print(f"Gambar  -> {config.FIGURES_DIR}")
    print(f"Tabel   -> {config.RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true",
                        help="Tampilkan gambar di layar, bukan hanya menyimpannya")
    parser.add_argument("--synthetic", action="store_true",
                        help="Pakai sinyal tiruan untuk menguji pipeline tanpa dataset")
    sys.exit(main(parser.parse_args()))
