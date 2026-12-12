"""
Fungsi-fungsi plot untuk tiap tahap pipeline.

Semua fungsi menerima parameter `save_as`. Kalau diisi nama file, gambar
disimpan ke folder figures/. Kalau None, gambar hanya ditampilkan
(berguna saat dipakai di notebook).
"""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
from scipy.signal import stft as scipy_stft

from . import config

# Palet warna konsisten di seluruh proyek
COLOR_NORMAL = "#2A6FDB"
COLOR_PVC = "#E4572E"
COLORS = {0: COLOR_NORMAL, 1: COLOR_PVC}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _finish(fig, save_as, show=True):
    """Simpan dan/atau tampilkan figure."""
    if save_as:
        path = config.FIGURES_DIR / save_as
        fig.savefig(path)
        print(f"  gambar disimpan: {path.relative_to(config.ROOT_DIR)}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


# ==========================================================================
# 1. SINYAL MENTAH DAN POSISI BEAT
# ==========================================================================
def plot_signal_with_beats(signal, positions, labels, fs=None, start_sec=0,
                           duration_sec=10, title=None, save_as=None, show=True):
    """
    Tampilkan potongan sinyal ECG dengan penanda posisi tiap beat.

    Ini plot pertama yang harus dilihat: memastikan sinyal sudah bersih dan
    posisi anotasi memang jatuh tepat di puncak R.
    """
    fs = fs or config.FS
    a, b = int(start_sec * fs), int((start_sec + duration_sec) * fs)
    b = min(b, len(signal))
    t = np.arange(a, b) / fs

    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.plot(t, signal[a:b], color="#333333", linewidth=0.9, label="Sinyal ECG")

    mask = (positions >= a) & (positions < b)
    for value, name in config.LABEL_NAMES.items():
        sel = positions[mask & (labels == value)]
        if len(sel):
            ax.scatter(sel / fs, signal[sel], s=42, color=COLORS[value],
                       zorder=5, label=f"{name} (n={len(sel)})", edgecolor="white", linewidth=0.8)

    ax.set_xlabel("Waktu (detik)")
    ax.set_ylabel("Amplitudo (ternormalisasi)")
    ax.set_title(title or f"Sinyal ECG dan posisi beat ({start_sec}-{start_sec+duration_sec} detik)")
    ax.legend(loc="upper right", framealpha=0.9)
    return _finish(fig, save_as, show)


def plot_beat_counts(summary_df, title=None, save_as=None, show=True):
    """Diagram batang jumlah beat per kelas."""
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    colors = [COLORS[v] for v in summary_df["label"]]
    bars = ax.bar(summary_df["kelas"], summary_df["jumlah"], color=colors, width=0.55)
    for bar, n, p in zip(bars, summary_df["jumlah"], summary_df["persen"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{n}\n({p:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Jumlah beat")
    ax.set_ylim(0, summary_df["jumlah"].max() * 1.22)
    ax.set_title(title or "Distribusi jumlah beat per kelas")
    return _finish(fig, save_as, show)


# ==========================================================================
# 2. OVERLAY DAN PERBANDINGAN BEAT
# ==========================================================================
def plot_beat_overlay(beats, labels, fs=None, max_lines=200, save_as=None, show=True):
    """
    Plot semua beat Normal dalam satu panel dan semua beat PVC di panel lain.

    Garis tipis transparan = beat individual, garis tebal = rata-rata.
    Dari plot ini biasanya langsung terlihat bahwa PVC punya QRS yang
    lebih lebar dan amplitudo berbeda.
    """
    fs = fs or config.FS
    t = (np.arange(beats.shape[1]) - config.PRE_SAMPLES) / fs * 1000  # milidetik

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
    for ax, (value, name) in zip(axes, config.LABEL_NAMES.items()):
        sel = beats[labels == value]
        if len(sel) == 0:
            ax.set_title(f"{name} (tidak ada data)")
            continue
        step = max(1, len(sel) // max_lines)
        for beat in sel[::step]:
            ax.plot(t, beat, color=COLORS[value], alpha=0.06, linewidth=0.8)
        ax.plot(t, sel.mean(axis=0), color="black", linewidth=2.1, label="Rata-rata")
        ax.axvline(0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
        ax.set_title(f"Beat {name}  (n={len(sel)})")
        ax.set_xlabel("Waktu relatif terhadap R-peak (ms)")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Amplitudo")
    fig.suptitle("Overlay seluruh beat per kelas", y=1.01)
    return _finish(fig, save_as, show)


def plot_mean_comparison(beats, labels, fs=None, save_as=None, show=True):
    """
    Bandingkan rata-rata beat Normal dan PVC dalam satu sumbu,
    lengkap dengan pita standar deviasi.

    Pita std menunjukkan seberapa konsisten bentuk tiap kelas. Kalau dua pita
    hampir tidak bertumpang tindih di suatu rentang waktu, berarti rentang itu
    sangat informatif untuk membedakan kelas.
    """
    fs = fs or config.FS
    t = (np.arange(beats.shape[1]) - config.PRE_SAMPLES) / fs * 1000

    fig, ax = plt.subplots(figsize=(9, 4.4))
    for value, name in config.LABEL_NAMES.items():
        sel = beats[labels == value]
        if len(sel) == 0:
            continue
        mu, sd = sel.mean(axis=0), sel.std(axis=0)
        ax.plot(t, mu, color=COLORS[value], linewidth=2.1, label=f"Mean {name} (n={len(sel)})")
        ax.fill_between(t, mu - sd, mu + sd, color=COLORS[value], alpha=0.18,
                        label=f"± 1 SD {name}")
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_xlabel("Waktu relatif terhadap R-peak (ms)")
    ax.set_ylabel("Amplitudo")
    ax.set_title("Perbandingan rata-rata beat Normal vs PVC")
    ax.legend(loc="upper right", fontsize=8.5)
    return _finish(fig, save_as, show)


# ==========================================================================
# 3. EKSPLORASI FITUR
# ==========================================================================
def plot_feature_distributions(feature_df, labels, features=None, ncols=4,
                               save_as=None, show=True):
    """
    Histogram tiap fitur dipisah per kelas.

    Fitur yang bagus = dua histogram-nya terpisah jelas.
    Fitur yang jelek = dua histogram-nya saling menumpuk.
    """
    features = features or list(feature_df.columns[:12])
    nrows = int(np.ceil(len(features) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 2.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, features):
        for value, name in config.LABEL_NAMES.items():
            data = feature_df.loc[labels == value, col].to_numpy()
            data = data[np.isfinite(data)]
            if len(data):
                ax.hist(data, bins=30, alpha=0.55, color=COLORS[value], label=name)
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(features):]:
        ax.set_visible(False)
    axes[0].legend(fontsize=8)
    fig.suptitle("Distribusi fitur per kelas", y=1.003)
    fig.tight_layout()
    return _finish(fig, save_as, show)


def plot_correlation_heatmap(feature_df, max_features=25, save_as=None, show=True):
    """
    Heatmap korelasi antar fitur.

    Fitur yang saling berkorelasi sangat tinggi (>0.95) membawa informasi
    yang hampir sama - salah satunya bisa dibuang tanpa kehilangan performa.
    Ini argumen untuk "fitur seminimal mungkin".
    """
    cols = list(feature_df.columns[:max_features])
    corr = feature_df[cols].corr()

    fig, ax = plt.subplots(figsize=(0.42 * len(cols) + 2.5, 0.42 * len(cols) + 2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Koefisien korelasi")
    ax.set_title("Korelasi antar fitur")
    return _finish(fig, save_as, show)


def plot_pca_scatter(feature_df, labels, save_as=None, show=True):
    """
    Proyeksi semua fitur ke 2 dimensi dengan PCA.

    Kalau dua kelas sudah terpisah di ruang 2D ini, berarti fitur yang dipakai
    memang membawa informasi pembeda yang kuat dan klasifikasi akan mudah.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(np.nan_to_num(feature_df.to_numpy()))
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    Z = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(6.2, 5))
    for value, name in config.LABEL_NAMES.items():
        m = labels == value
        ax.scatter(Z[m, 0], Z[m, 1], s=14, alpha=0.6, color=COLORS[value],
                   label=f"{name} (n={m.sum()})", edgecolor="none")
    var = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% varians)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% varians)")
    ax.set_title("Proyeksi PCA 2D dari ruang fitur")
    ax.legend()
    return _finish(fig, save_as, show)


# ==========================================================================
# 4. WAVELET DAN STFT
# ==========================================================================
def plot_wavelet_decomposition(beats, labels, save_as=None, show=True):
    """
    Tampilkan dekomposisi wavelet satu contoh beat Normal dan satu PVC.

    Berguna saat demo untuk menjelaskan apa yang sebenarnya dilakukan DWT:
    memecah sinyal jadi beberapa sub-band frekuensi.
    """
    wavelet, level = config.WAVELET_NAME, config.WAVELET_LEVEL
    examples = {}
    for value, name in config.LABEL_NAMES.items():
        sel = beats[labels == value]
        if len(sel):
            examples[name] = sel[0]
    if not examples:
        return None

    n_rows = level + 2
    fig, axes = plt.subplots(n_rows, len(examples),
                             figsize=(5.6 * len(examples), 1.5 * n_rows), squeeze=False)

    for j, (name, beat) in enumerate(examples.items()):
        color = COLOR_NORMAL if name == "Normal" else COLOR_PVC
        coeffs = pywt.wavedec(beat, wavelet, level=level)
        names = [f"cA{level}"] + [f"cD{i}" for i in range(level, 0, -1)]

        axes[0][j].plot(beat, color=color, linewidth=1.2)
        axes[0][j].set_ylabel("asli", fontsize=8)
        axes[0][j].set_title(f"Beat {name}", fontsize=10)

        for i, (cname, c) in enumerate(zip(names, coeffs), start=1):
            axes[i][j].plot(c, color=color, linewidth=1.0)
            axes[i][j].set_ylabel(cname, fontsize=8)
        for ax in axes[:, j]:
            ax.tick_params(labelsize=7)

    fig.suptitle(f"Dekomposisi wavelet {wavelet} level {level}", y=1.002)
    fig.tight_layout()
    return _finish(fig, save_as, show)


def plot_stft_spectrogram(beats, labels, fs=None, save_as=None, show=True):
    """Spektrogram STFT satu contoh beat tiap kelas."""
    fs = fs or config.FS
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))

    for ax, (value, name) in zip(axes, config.LABEL_NAMES.items()):
        sel = beats[labels == value]
        if len(sel) == 0:
            ax.set_visible(False)
            continue
        beat = sel[0]
        nperseg = min(config.STFT_NPERSEG, len(beat))
        noverlap = min(config.STFT_NOVERLAP, nperseg - 1)
        f, t, Z = scipy_stft(beat, fs=fs, nperseg=nperseg, noverlap=noverlap)
        ax.pcolormesh(t * 1000, f, np.abs(Z), shading="gouraud", cmap="magma")
        ax.set_title(f"STFT beat {name}")
        ax.set_xlabel("Waktu (ms)")
        ax.set_ylim(0, 60)
        ax.grid(False)
    axes[0].set_ylabel("Frekuensi (Hz)")
    return _finish(fig, save_as, show)


# ==========================================================================
# 5. HASIL KLASIFIKASI
# ==========================================================================
def plot_model_comparison(cv_df, metric_col="f1_mean", std_col="f1_std",
                          title=None, save_as=None, show=True):
    """Diagram batang horizontal perbandingan skor cross-validation antar model."""
    df = cv_df.sort_values(metric_col)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(df) + 1.8))
    ax.barh(df["model"], df[metric_col],
            xerr=df[std_col] if std_col in df else None,
            color=COLOR_NORMAL, alpha=0.85, capsize=4)
    for y, v in zip(range(len(df)), df[metric_col]):
        ax.text(v + 0.005, y, f"{v:.4f}", va="center", fontsize=9)
    ax.set_xlim(0, min(1.06, df[metric_col].max() * 1.12))
    ax.set_xlabel("F1-score (rata-rata cross-validation)")
    ax.set_title(title or "Perbandingan model")
    return _finish(fig, save_as, show)


def plot_confusion_matrix(cm, title=None, save_as=None, show=True):
    """
    Confusion matrix dengan jumlah dan persentase.

    Baca arahnya: baris = label sebenarnya, kolom = prediksi model.
    Sel kiri-bawah = PVC yang terlewat (false negative), ini yang paling
    berbahaya secara klinis.
    """
    names = [config.LABEL_NAMES[0], config.LABEL_NAMES[1]]
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")

    total = cm.sum()
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / total * 100
            ax.text(j, i, f"{cm[i, j]}\n{pct:.1f}%", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)

    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("Prediksi model")
    ax.set_ylabel("Label sebenarnya")
    ax.set_title(title or "Confusion Matrix")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return _finish(fig, save_as, show)


def plot_feature_importance(importance_df, top_n=20, save_as=None, show=True):
    """Peringkat fitur paling berpengaruh, diwarnai per grup fitur."""
    df = importance_df.head(top_n).iloc[::-1]
    group_colors = {
        "stat": "#2A6FDB", "morph": "#E4572E", "rr": "#17A398",
        "wavelet": "#8E6FD8", "stft": "#D9A404", "lain": "#999999",
    }
    colors = [group_colors.get(g, "#999999") for g in df["grup"]]

    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(df) + 1.8))
    ax.barh(df["fitur"], df["importance_permutation"], color=colors)
    ax.set_xlabel("Permutation importance (penurunan F1 saat fitur diacak)")
    ax.set_title(f"{top_n} fitur paling berpengaruh")
    ax.tick_params(axis="y", labelsize=8)

    handles = [matplotlib.patches.Patch(color=c, label=g)
               for g, c in group_colors.items() if g in set(df["grup"])]
    ax.legend(handles=handles, fontsize=8, loc="lower right", title="grup fitur")
    return _finish(fig, save_as, show)


def plot_feature_set_comparison(comparison_df, save_as=None, show=True):
    """
    Perbandingan kombinasi fitur dalam dua panel.

    Kiri  : peringkat F1 tiap kombinasi (mudah dibaca, selalu rapi).
    Kanan : trade-off jumlah fitur vs performa - kombinasi yang berada di
            kiri-atas adalah yang paling efisien (sedikit fitur, hasil tinggi).

    Plot inilah yang menjawab pertanyaan "apa bisa pakai fitur seminimal
    mungkin tapi hasil tetap maksimal?"
    """
    df = comparison_df.sort_values("f1_mean")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14, max(4.2, 0.46 * len(df) + 1.6)),
        gridspec_kw={"width_ratios": [1.25, 1]})

    # --- panel kiri: peringkat ---
    labels = [f"{n}  ({k} fitur)" for n, k in zip(df["kombinasi_fitur"], df["jumlah_fitur"])]
    ax1.barh(labels, df["f1_mean"], xerr=df["f1_std"],
             color=COLOR_NORMAL, alpha=0.85, capsize=3)
    for y, v in enumerate(df["f1_mean"]):
        ax1.text(v + 0.002, y, f"{v:.4f}", va="center", fontsize=8.5)
    lo = max(0.0, df["f1_mean"].min() - 0.05)
    ax1.set_xlim(lo, min(1.04, df["f1_mean"].max() + 0.04))
    ax1.set_xlabel("F1-score (cross-validation)")
    ax1.set_title("Peringkat kombinasi fitur")
    ax1.tick_params(axis="y", labelsize=8.5)

    # --- panel kanan: trade-off, hanya titik efisien yang diberi label ---
    # Titik "efisien" (Pareto): tidak ada kombinasi lain yang sekaligus
    # memakai lebih sedikit fitur DAN memberi F1 lebih tinggi.
    byk = df.sort_values(["jumlah_fitur", "f1_mean"], ascending=[True, False])
    pareto, best_so_far = [], -np.inf
    for _, r in byk.iterrows():
        if r["f1_mean"] > best_so_far:
            pareto.append(r["kombinasi_fitur"])
            best_so_far = r["f1_mean"]

    is_pareto = df["kombinasi_fitur"].isin(pareto)
    ax2.scatter(df.loc[~is_pareto, "jumlah_fitur"], df.loc[~is_pareto, "f1_mean"],
                s=55, color="#B9C4D4", zorder=3, edgecolor="white", linewidth=1.0,
                label="kombinasi lain")
    ax2.scatter(df.loc[is_pareto, "jumlah_fitur"], df.loc[is_pareto, "f1_mean"],
                s=95, color=COLOR_PVC, zorder=5, edgecolor="white", linewidth=1.2,
                label="paling efisien")

    for i, (_, r) in enumerate(df[is_pareto].iterrows()):
        dy = 11 if i % 2 == 0 else -17
        ax2.annotate(r["kombinasi_fitur"], (r["jumlah_fitur"], r["f1_mean"]),
                     textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8, color=COLOR_PVC, weight="bold")

    ax2.set_xlabel("Jumlah fitur")
    ax2.set_ylabel("F1-score (cross-validation)")
    ax2.set_title("Trade-off jumlah fitur vs performa")
    ax2.margins(x=0.16, y=0.26)
    ax2.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    return _finish(fig, save_as, show)


def plot_minimal_feature_curve(minimal_df, save_as=None, show=True):
    """Kurva performa saat fitur ditambah satu per satu dari yang terpenting."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.errorbar(minimal_df["k"], minimal_df["f1_mean"], yerr=minimal_df["f1_std"],
                marker="o", color=COLOR_NORMAL, capsize=3, linewidth=1.8)
    best = minimal_df["f1_mean"].max()
    ax.axhline(best, color="gray", linestyle="--", linewidth=1,
               label=f"F1 tertinggi = {best:.4f}")
    ax.set_xlabel("Jumlah fitur teratas yang dipakai (k)")
    ax.set_ylabel("F1-score (cross-validation)")
    ax.set_xticks(minimal_df["k"])
    ax.set_title("Berapa fitur minimal yang sebenarnya dibutuhkan?")
    ax.legend()
    return _finish(fig, save_as, show)


# ==========================================================================
# 6. HASIL LINTAS-PASIEN
# ==========================================================================
def plot_cross_record_comparison(df, train_rec=None, test_rec=None,
                                 save_as=None, show=True):
    """
    Peringkat kombinasi fitur berdasarkan performa di record pasien lain.

    Berbeda dengan plot_feature_set_comparison yang memakai cross-validation
    dalam satu pasien (skornya sering mentok 1,0 sehingga tidak bisa
    dibedakan), plot ini memakai skor di record uji independen sehingga
    perbedaan antar kombinasi benar-benar terlihat.
    """
    train_rec = train_rec or config.TRAIN_RECORD
    test_rec = test_rec or config.TEST_RECORD
    d = df.sort_values("f1_pvc")

    labels = [f"{n}  ({k})" for n, k in zip(d["kombinasi_fitur"], d["jumlah_fitur"])]
    fig, ax = plt.subplots(figsize=(9.5, 0.46 * len(d) + 1.8))

    bars = ax.barh(labels, d["f1_pvc"], color=COLOR_PVC, alpha=0.85)
    best = d["f1_pvc"].max()
    for bar, v in zip(bars, d["f1_pvc"]):
        if v < best - 1e-9:
            bar.set_color("#B9C4D4")
        ax.text(v + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f}", va="center", fontsize=8.5)

    lo = max(0.0, d["f1_pvc"].min() - 0.05)
    ax.set_xlim(lo, min(1.04, best + 0.05))
    ax.set_xlabel(f"F1-score kelas PVC pada record {test_rec}")
    ax.set_ylabel("kombinasi fitur  (jumlah fitur)")
    ax.set_title(f"Kombinasi fitur diuji lintas-pasien: latih {train_rec} -> uji {test_rec}")
    ax.tick_params(axis="y", labelsize=8.5)
    return _finish(fig, save_as, show)


def plot_minimal_feature_curve_cross_record(df, test_rec=None, save_as=None, show=True):
    """Kurva jumlah fitur vs performa, diukur di record pasien lain."""
    test_rec = test_rec or config.TEST_RECORD
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(df["k"], df["f1_pvc"], marker="o", color=COLOR_PVC,
            linewidth=1.9, label="F1 PVC")
    ax.plot(df["k"], df["recall_pvc"], marker="s", color=COLOR_NORMAL,
            linewidth=1.5, linestyle="--", alpha=0.8, label="Recall PVC")

    best = df["f1_pvc"].max()
    ax.axhline(best, color="gray", linestyle=":", linewidth=1,
               label=f"F1 tertinggi = {best:.4f}")
    k_best = int(df.loc[df["f1_pvc"].idxmax(), "k"])
    ax.axvline(k_best, color="gray", linestyle=":", linewidth=1)

    ax.set_xlabel("Jumlah fitur teratas yang dipakai (k)")
    ax.set_ylabel("Skor pada record uji")
    ax.set_xticks(df["k"])
    ax.set_title(f"Berapa fitur minimal yang cukup? (diuji di record {test_rec})")
    ax.legend(fontsize=8.5)
    return _finish(fig, save_as, show)
