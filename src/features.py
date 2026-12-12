"""
Ekstraksi fitur dari window beat.

Fitur dikelompokkan jadi 5 grup supaya bisa dibandingkan kombinasinya:

    stat     - statistik time-domain (mean, std, varians, skewness, ...)
    morph    - morfologi bentuk gelombang (amplitudo R, lebar QRS, luas, ...)
    rr       - interval RR antar beat (prematuritas)
    wavelet  - koefisien Discrete Wavelet Transform (db4, 4 level)
    stft     - energi pita frekuensi dari Short-Time Fourier Transform

Tujuan pengelompokan: menjawab pertanyaan "fitur apa yang paling berpengaruh,
dan apakah bisa pakai fitur seminimal mungkin tapi hasil tetap maksimal?"
"""

import numpy as np
import pandas as pd
import pywt
from scipy.signal import stft
from scipy.stats import kurtosis, skew

from . import config


# numpy >= 2.0 memakai np.trapezoid, versi lama memakai np.trapz.
# Baris ini menjaga kode tetap jalan di kedua versi.
_trapz = getattr(np, "trapezoid", None) or np.trapz


# ==========================================================================
# GRUP 1 - STATISTIK TIME DOMAIN
# ==========================================================================
def stat_features(beat):
    """
    Statistik dasar dari amplitudo window beat.

    skewness : kemiringan distribusi amplitudo. PVC yang monofasik besar
               menghasilkan distribusi yang lebih miring.
    kurtosis : keruncingan. Beat normal dengan QRS sempit dan tajam punya
               kurtosis lebih tinggi daripada PVC yang melebar.
    """
    return {
        "stat_mean": np.mean(beat),
        "stat_std": np.std(beat),
        "stat_var": np.var(beat),
        "stat_skew": skew(beat),
        "stat_kurtosis": kurtosis(beat),
        "stat_rms": np.sqrt(np.mean(beat ** 2)),
        "stat_ptp": np.ptp(beat),                       # peak-to-peak
        "stat_energy": np.sum(beat ** 2),
        "stat_mad": np.mean(np.abs(beat - np.mean(beat))),  # mean absolute deviation
        "stat_zcr": np.mean(np.diff(np.signbit(beat)) != 0),  # zero crossing rate
    }


# ==========================================================================
# GRUP 2 - MORFOLOGI
# ==========================================================================
def morph_features(beat, fs=None, pre=None):
    """
    Fitur bentuk gelombang di sekitar kompleks QRS.

    qrs_width : diperkirakan dari lebar bagian sinyal yang melebihi 20% amplitudo
                puncak di sekitar R-peak. PVC punya QRS melebar (biasanya >120 ms)
                karena impuls menyebar lewat otot ventrikel, bukan lewat
                sistem konduksi His-Purkinje yang cepat.
    r_amplitude : tinggi puncak R.
    s_amplitude : kedalaman lembah setelah R.
    """
    fs = fs or config.FS
    pre = config.PRE_SAMPLES if pre is None else pre

    r_idx = int(np.argmax(np.abs(beat)))
    r_amp = beat[r_idx]
    peak = np.abs(r_amp)

    # Perkirakan lebar QRS: rentang kontinu di sekitar puncak yang > 20% amplitudo
    threshold = 0.2 * peak
    left = r_idx
    while left > 0 and np.abs(beat[left]) > threshold:
        left -= 1
    right = r_idx
    while right < len(beat) - 1 and np.abs(beat[right]) > threshold:
        right += 1
    qrs_width = (right - left) / fs  # dalam detik

    qrs_seg = beat[left : right + 1]
    half = len(beat) // 2

    return {
        "morph_r_amp": r_amp,
        "morph_r_pos": (r_idx - pre) / fs,          # pergeseran puncak dari titik acuan
        "morph_qrs_width": qrs_width,
        "morph_qrs_area": float(_trapz(np.abs(qrs_seg)) / fs) if len(qrs_seg) > 1 else 0.0,
        "morph_s_amp": float(np.min(beat[r_idx:])) if r_idx < len(beat) - 1 else 0.0,
        "morph_pre_mean": float(np.mean(beat[:half])),   # rata-rata paruh awal (area P)
        "morph_post_mean": float(np.mean(beat[half:])),  # rata-rata paruh akhir (area T)
        "morph_slope_max": float(np.max(np.abs(np.diff(beat))) * fs),  # kecuraman maksimum
    }


# ==========================================================================
# GRUP 3 - WAVELET
# ==========================================================================
def wavelet_features(beat, wavelet=None, level=None):
    """
    Fitur dari Discrete Wavelet Transform.

    DWT memecah sinyal jadi beberapa pita frekuensi (sub-band). Untuk tiap
    sub-band dihitung 4 statistik. Jadi dengan level 4 ada 5 sub-band
    (cA4, cD4, cD3, cD2, cD1) x 4 statistik = 20 fitur.

    Keunggulan dibanding Fourier: wavelet memberi informasi waktu DAN frekuensi
    sekaligus, cocok untuk sinyal non-stasioner seperti ECG di mana lokasi
    kejadian (kapan QRS muncul) sama pentingnya dengan frekuensinya.
    """
    wavelet = wavelet or config.WAVELET_NAME
    level = level or config.WAVELET_LEVEL

    max_level = pywt.dwt_max_level(len(beat), pywt.Wavelet(wavelet).dec_len)
    level = min(level, max_level)

    coeffs = pywt.wavedec(beat, wavelet, level=level)
    names = ["cA%d" % level] + ["cD%d" % i for i in range(level, 0, -1)]

    out = {}
    for name, c in zip(names, coeffs):
        c = np.asarray(c)
        energy = np.sum(c ** 2)
        # entropi Shannon dari distribusi energi koefisien
        p = (c ** 2) / (energy + 1e-12)
        p = p[p > 0]
        entropy = float(-np.sum(p * np.log2(p))) if len(p) else 0.0

        out[f"wav_{name}_mean"] = float(np.mean(c))
        out[f"wav_{name}_std"] = float(np.std(c))
        out[f"wav_{name}_energy"] = float(energy)
        out[f"wav_{name}_entropy"] = entropy
    return out


# ==========================================================================
# GRUP 4 - STFT
# ==========================================================================
def stft_features(beat, fs=None):
    """
    Energi tiap pita frekuensi dari spektrogram STFT.

    STFT membagi sinyal jadi potongan pendek lalu menghitung FFT tiap potongan,
    menghasilkan peta waktu-frekuensi. Energi dijumlahkan per pita frekuensi.

    Catatan: window beat cuma 200 sampel, jadi resolusi waktu STFT terbatas.
    Untuk sinyal sependek ini wavelet biasanya lebih informatif, tapi STFT
    tetap dipakai sebagai pembanding.
    """
    fs = fs or config.FS
    nperseg = min(config.STFT_NPERSEG, len(beat))
    noverlap = min(config.STFT_NOVERLAP, nperseg - 1)

    freqs, _, Zxx = stft(beat, fs=fs, nperseg=nperseg, noverlap=noverlap)
    power = np.abs(Zxx) ** 2
    total = np.sum(power) + 1e-12

    out = {}
    for low, high in config.STFT_BANDS:
        mask = (freqs >= low) & (freqs < high)
        band_energy = float(np.sum(power[mask]))
        out[f"stft_{low}_{high}hz"] = band_energy
        out[f"stft_{low}_{high}hz_rel"] = band_energy / total  # proporsi energi
    return out


# ==========================================================================
# PENYUSUN MATRIKS FITUR
# ==========================================================================
FEATURE_GROUPS = ["stat", "morph", "rr", "wavelet", "stft"]


def extract_features(beats, rr_df=None, fs=None, groups=None):
    """
    Hitung semua fitur untuk kumpulan beat.

    Parameters
    ----------
    beats : ndarray, shape (n_beats, window_size)
    rr_df : DataFrame or None
        Fitur RR dari segmentation.compute_rr_features. Wajib jika 'rr'
        termasuk dalam groups.
    groups : list of str or None
        Grup fitur yang dihitung. Default: semua.

    Returns
    -------
    DataFrame, shape (n_beats, n_features)
        Nama kolom diberi prefiks grup (stat_, morph_, rr_, wav_, stft_)
        supaya mudah dipilih ulang per grup.
    """
    fs = fs or config.FS
    groups = groups or FEATURE_GROUPS
    rows = []

    for beat in beats:
        row = {}
        if "stat" in groups:
            row.update(stat_features(beat))
        if "morph" in groups:
            row.update(morph_features(beat, fs=fs))
        if "wavelet" in groups:
            row.update(wavelet_features(beat))
        if "stft" in groups:
            row.update(stft_features(beat, fs=fs))
        rows.append(row)

    df = pd.DataFrame(rows)

    if "rr" in groups:
        if rr_df is None:
            raise ValueError("rr_df harus diberikan kalau grup 'rr' dipakai")
        rr_renamed = rr_df.reset_index(drop=True).add_prefix("rr_")
        df = pd.concat([df, rr_renamed], axis=1)

    return df


def group_of(column_name):
    """Kembalikan nama grup dari sebuah kolom fitur."""
    if column_name.startswith("stat_"):
        return "stat"
    if column_name.startswith("morph_"):
        return "morph"
    if column_name.startswith("rr_"):
        return "rr"
    if column_name.startswith("wav_"):
        return "wavelet"
    if column_name.startswith("stft_"):
        return "stft"
    return "lain"


def select_groups(feature_df, groups):
    """Ambil subset kolom yang termasuk grup tertentu."""
    cols = [c for c in feature_df.columns if group_of(c) in groups]
    return feature_df[cols]


def feature_group_table(feature_df):
    """Tabel jumlah fitur per grup - untuk ditampilkan di laporan."""
    counts = {}
    for c in feature_df.columns:
        g = group_of(c)
        counts[g] = counts.get(g, 0) + 1
    return pd.DataFrame(
        [{"grup": g, "jumlah_fitur": n} for g, n in counts.items()]
    ).sort_values("grup", ignore_index=True)
