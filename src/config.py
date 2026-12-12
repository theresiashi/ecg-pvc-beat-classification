"""
Konfigurasi global proyek klasifikasi beat ECG Normal vs PVC.

Semua angka yang bisa diubah dikumpulkan di sini supaya tidak tersebar
di banyak file. Kalau dosen bertanya "kenapa window-nya 200 sampel?",
jawabannya ada di komentar di bawah.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# PATH
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_DIR = ROOT_DIR / "results"

for _d in (DATA_RAW, DATA_PROCESSED, FIGURES_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# DATASET
# --------------------------------------------------------------------------
# MIT-BIH Arrhythmia Database (PhysioNet), sampling rate 360 Hz.
FS = 360

# Record 106 dipakai untuk training+testing internal (banyak beat PVC: 520).
TRAIN_RECORD = "106"

# Record 208 dipakai sebagai data uji independen (pasien berbeda).
# Ini yang membuat evaluasi jadi "inter-patient": model tidak pernah
# melihat beat dari pasien ini saat training.
TEST_RECORD = "208"

# Channel 0 = lead MLII pada kedua record. MLII adalah lead standar
# untuk analisis morfologi QRS di MIT-BIH.
CHANNEL = 0

# --------------------------------------------------------------------------
# SEGMENTASI BEAT
# --------------------------------------------------------------------------
# Window diambil di sekitar R-peak:
#   90 sampel sebelum  = 90/360  = 250 ms  -> menangkap gelombang P dan onset QRS
#   110 sampel sesudah = 110/360 = 306 ms  -> menangkap offset QRS dan gelombang T
# Total 200 sampel = 556 ms, cukup untuk satu siklus beat tanpa tumpang tindih
# berlebihan dengan beat tetangga pada detak jantung normal (60-100 bpm).
PRE_SAMPLES = 90
POST_SAMPLES = 110
WINDOW_SIZE = PRE_SAMPLES + POST_SAMPLES  # 200

# --------------------------------------------------------------------------
# FILTER
# --------------------------------------------------------------------------
# Bandpass 0.5-40 Hz:
#   0.5 Hz batas bawah  -> membuang baseline wander (pergeseran garis dasar
#                          akibat napas dan gerakan elektroda)
#   40 Hz batas atas    -> membuang noise otot (EMG) dan interferensi listrik 50/60 Hz
# Energi kompleks QRS mayoritas berada di 5-15 Hz, jadi tidak ikut terbuang.
FILTER_LOWCUT = 0.5
FILTER_HIGHCUT = 40.0
FILTER_ORDER = 3

# --------------------------------------------------------------------------
# LABEL
# --------------------------------------------------------------------------
# Simbol anotasi MIT-BIH yang dipakai sebagai kelas target.
LABEL_MAP = {"N": 0, "V": 1}
LABEL_NAMES = {0: "Normal", 1: "PVC"}

# Semua simbol yang dianggap "beat" (dipakai untuk menghitung interval RR).
# Simbol selain ini (misal '+' pergantian ritme, '~' noise) bukan detak jantung.
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ?")

# --------------------------------------------------------------------------
# BALANCING & SPLIT
# --------------------------------------------------------------------------
# Record 106 punya 520 PVC dan ~1507 Normal. Normal di-undersample jadi 520
# supaya seimbang, sesuai instruksi (520 PVC : 520 Normal).
N_PER_CLASS = 520

TEST_SIZE = 0.30        # 70% train, 30% test
CV_FOLDS = 5            # stratified 5-fold cross-validation
RANDOM_STATE = 42       # seed tetap supaya hasil bisa direproduksi

# --------------------------------------------------------------------------
# WAVELET & STFT
# --------------------------------------------------------------------------
# db4 dipilih karena bentuknya menyerupai kompleks QRS, jadi efisien
# merepresentasikan beat dengan sedikit koefisien. Level 4 karena pada
# fs=360 Hz, level 4 sudah mencakup pita frekuensi QRS (sekitar 11-22 Hz).
WAVELET_NAME = "db4"
WAVELET_LEVEL = 4

STFT_NPERSEG = 64
STFT_NOVERLAP = 32
# Pita frekuensi (Hz) untuk menghitung energi dari spektrogram
STFT_BANDS = [(0, 5), (5, 15), (15, 25), (25, 40), (40, 180)]
