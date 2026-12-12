"""
Segmentasi beat: memotong sinyal panjang menjadi potongan-potongan per detak.

Alur:
  1. Ambil posisi beat dari anotasi (kolom 'sample')
  2. Hitung interval RR dari posisi beat berurutan
  3. Potong window di sekitar tiap R-peak
  4. Beri label 0 (Normal) atau 1 (PVC) dari simbol anotasi
"""

import numpy as np
import pandas as pd

from . import config


def filter_beat_annotations(ann_samples, ann_symbols):
    """
    Buang anotasi yang bukan detak jantung.

    MIT-BIH menyimpan anotasi non-beat seperti '+' (pergantian ritme),
    '~' (perubahan kualitas sinyal), '|' (artefak terisolasi). Kalau ini
    ikut terhitung, interval RR jadi salah.

    Returns
    -------
    samples, symbols : hanya anotasi berjenis beat.
    """
    mask = np.array([s in config.BEAT_SYMBOLS for s in ann_symbols])
    return ann_samples[mask], ann_symbols[mask]


def compute_rr_features(beat_samples, fs=None, local_window=10):
    """
    Hitung fitur berbasis interval RR untuk setiap beat.

    Kenapa penting: PVC secara definisi adalah detak PREMATUR - muncul lebih
    awal dari jadwal. Jadi interval RR sebelum PVC lebih pendek dari biasanya,
    lalu diikuti compensatory pause (jeda lebih panjang) sesudahnya.
    Pola "pendek lalu panjang" ini sangat khas dan biasanya jadi fitur
    paling diskriminatif.

    Parameters
    ----------
    beat_samples : ndarray
        Posisi R-peak semua beat, terurut.
    local_window : int
        Jumlah beat sebelumnya untuk menghitung rata-rata RR lokal.

    Returns
    -------
    DataFrame dengan kolom:
        pre_rr        : interval ke beat sebelumnya (detik)
        post_rr       : interval ke beat sesudahnya (detik)
        rr_ratio      : pre_rr / post_rr  (PVC cenderung < 1)
        local_rr_mean : rata-rata RR dari beberapa beat terakhir (detik)
        rr_local_ratio: pre_rr / local_rr_mean  (PVC cenderung < 1)
    """
    fs = fs or config.FS
    n = len(beat_samples)
    rr = np.diff(beat_samples) / fs  # panjang n-1

    pre_rr = np.empty(n)
    post_rr = np.empty(n)
    pre_rr[0] = rr[0] if n > 1 else np.nan
    pre_rr[1:] = rr
    post_rr[:-1] = rr
    post_rr[-1] = rr[-1] if n > 1 else np.nan

    local_rr_mean = np.empty(n)
    for i in range(n):
        start = max(0, i - local_window)
        window = pre_rr[start : i + 1]
        local_rr_mean[i] = np.nanmean(window) if len(window) else np.nan

    eps = 1e-8
    return pd.DataFrame(
        {
            "pre_rr": pre_rr,
            "post_rr": post_rr,
            "rr_ratio": pre_rr / (post_rr + eps),
            "local_rr_mean": local_rr_mean,
            "rr_local_ratio": pre_rr / (local_rr_mean + eps),
        }
    )


def extract_beat_segments(
    signal, ann_samples, ann_symbols, fs=None, pre=None, post=None, label_map=None
):
    """
    Potong sinyal menjadi window per beat dan beri label.

    Beat yang terlalu dekat dengan awal atau akhir rekaman dilewati, karena
    window-nya akan keluar dari batas sinyal.

    Returns
    -------
    beats : ndarray, shape (n_beats, window_size)
        Potongan sinyal untuk setiap beat.
    labels : ndarray, shape (n_beats,)
        0 = Normal, 1 = PVC.
    rr_df : DataFrame, shape (n_beats, 5)
        Fitur RR yang sudah diselaraskan dengan beats dan labels.
    positions : ndarray
        Posisi R-peak (indeks sampel) tiap beat yang berhasil diambil.
    """
    fs = fs or config.FS
    pre = config.PRE_SAMPLES if pre is None else pre
    post = config.POST_SAMPLES if post is None else post
    label_map = label_map or config.LABEL_MAP

    beat_samples, beat_symbols = filter_beat_annotations(ann_samples, ann_symbols)
    rr_all = compute_rr_features(beat_samples, fs=fs)

    beats, labels, positions, rr_rows = [], [], [], []
    n_signal = len(signal)

    for i, (pos, sym) in enumerate(zip(beat_samples, beat_symbols)):
        if sym not in label_map:
            continue  # hanya ambil kelas target (N dan V)

        start, end = pos - pre, pos + post
        if start < 0 or end > n_signal:
            continue  # window keluar batas sinyal

        beats.append(signal[start:end])
        labels.append(label_map[sym])
        positions.append(pos)
        rr_rows.append(rr_all.iloc[i])

    beats = np.asarray(beats, dtype=float)
    labels = np.asarray(labels, dtype=int)
    rr_df = pd.DataFrame(rr_rows).reset_index(drop=True)
    positions = np.asarray(positions, dtype=int)

    # Beat pertama/terakhir bisa punya RR NaN - diisi median agar tidak merusak model
    rr_df = rr_df.fillna(rr_df.median(numeric_only=True))

    return beats, labels, rr_df, positions


def balance_classes(beats, labels, rr_df, n_per_class=None, random_state=None):
    """
    Seimbangkan jumlah sampel tiap kelas dengan undersampling.

    Record 106 punya ~1507 beat Normal dan 520 PVC. Kalau dibiarkan timpang,
    model bisa mendapat akurasi tinggi hanya dengan selalu menebak "Normal".
    Di sini Normal diambil acak sebanyak 520 agar seimbang 520:520.

    Parameters
    ----------
    n_per_class : int or None
        Jumlah sampel per kelas. Kalau None, dipakai jumlah kelas minoritas.

    Returns
    -------
    beats_bal, labels_bal, rr_bal
    """
    random_state = config.RANDOM_STATE if random_state is None else random_state
    rng = np.random.default_rng(random_state)

    unique_labels = np.unique(labels)
    counts = {int(u): int(np.sum(labels == u)) for u in unique_labels}
    smallest = min(counts.values())
    target = smallest if n_per_class is None else min(n_per_class, smallest)

    selected = []
    for u in unique_labels:
        idx = np.where(labels == u)[0]
        chosen = rng.choice(idx, size=target, replace=False)
        selected.append(chosen)

    selected = np.sort(np.concatenate(selected))
    return beats[selected], labels[selected], rr_df.iloc[selected].reset_index(drop=True)


def beat_summary(labels):
    """Ringkasan jumlah beat per kelas, untuk ditampilkan atau dicetak."""
    rows = []
    for value, name in config.LABEL_NAMES.items():
        rows.append({"label": value, "kelas": name, "jumlah": int(np.sum(labels == value))})
    df = pd.DataFrame(rows)
    df["persen"] = (df["jumlah"] / df["jumlah"].sum() * 100).round(2)
    return df
