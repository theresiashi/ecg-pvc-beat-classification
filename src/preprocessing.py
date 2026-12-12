"""
Preprocessing sinyal ECG: filtering dan normalisasi.

Tujuan utama tahap ini adalah membuang dua gangguan khas rekaman ECG:
  - baseline wander  : garis dasar naik-turun karena napas / gerakan elektroda
  - noise frekuensi tinggi : aktivitas otot (EMG) dan interferensi jala-jala listrik
"""

import numpy as np
from scipy.signal import butter, filtfilt

from . import config


def bandpass_filter(signal, fs=None, lowcut=None, highcut=None, order=None):
    """
    Bandpass Butterworth untuk membersihkan sinyal ECG.

    Memakai filtfilt (bukan lfilter) karena filtfilt memproses sinyal dua arah,
    sehingga tidak menggeser posisi puncak R. Pergeseran fase akan merusak
    segmentasi beat yang bergantung pada posisi R-peak.

    Parameters
    ----------
    signal : ndarray
        Sinyal ECG mentah.
    fs : int
        Sampling rate (Hz).

    Returns
    -------
    ndarray : sinyal terfilter, panjang sama dengan input.
    """
    fs = fs or config.FS
    lowcut = config.FILTER_LOWCUT if lowcut is None else lowcut
    highcut = config.FILTER_HIGHCUT if highcut is None else highcut
    order = config.FILTER_ORDER if order is None else order

    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = min(highcut / nyquist, 0.99)

    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, signal)


def zscore_normalize(signal):
    """Normalisasi z-score pada seluruh sinyal (bukan per beat)."""
    std = np.std(signal)
    if std == 0:
        return signal - np.mean(signal)
    return (signal - np.mean(signal)) / std


def preprocess_signal(signal, fs=None, normalize=True):
    """
    Pipeline preprocessing lengkap untuk satu record.

    Catatan penting:
    normalisasi dilakukan pada SELURUH sinyal, bukan per beat. Kalau tiap beat
    dinormalisasi sendiri-sendiri, perbedaan amplitudo antara beat Normal dan PVC
    ikut hilang - padahal amplitudo R yang lebih tinggi justru salah satu ciri PVC.
    """
    filtered = bandpass_filter(signal, fs=fs)
    if normalize:
        filtered = zscore_normalize(filtered)
    return filtered
