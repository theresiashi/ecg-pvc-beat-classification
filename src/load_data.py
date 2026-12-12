"""
Modul pemuatan data MIT-BIH Arrhythmia Database.

Dua cara pakai:
  1. Otomatis download dari PhysioNet (butuh internet)
  2. Baca file lokal di data/raw/ (file .dat .hea .atr)

Jalankan dari terminal untuk download dataset:
    python src/load_data.py --download
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import wfdb

from . import config


# Versi wfdb terbaru memunculkan DeprecationWarning untuk rdrecord/pn_dir.
# Fungsinya masih bekerja normal, jadi warning-nya kita diamkan agar output bersih.
warnings.filterwarnings("ignore", category=DeprecationWarning, module="wfdb")
warnings.filterwarnings("ignore", category=FutureWarning, module="wfdb")


def download_records(records=None, dest=None):
    """
    Download record MIT-BIH dari PhysioNet ke folder lokal.

    Parameters
    ----------
    records : list of str
        Nomor record, misal ['106', '208'].
    dest : Path
        Folder tujuan. Default: data/raw/
    """
    records = records or [config.TRAIN_RECORD, config.TEST_RECORD]
    dest = Path(dest or config.DATA_RAW)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Mengunduh record {records} ke {dest} ...")
    wfdb.dl_database("mitdb", dl_dir=str(dest), records=records)
    print("Selesai.")


def load_record(record_name, data_dir=None, channel=None):
    """
    Muat satu record ECG beserta anotasi beat-nya.

    Jika file tidak ditemukan secara lokal, otomatis diambil dari PhysioNet.

    Parameters
    ----------
    record_name : str
        Nomor record, misal '106'.
    data_dir : Path or None
        Folder berisi file .dat/.hea/.atr. Default: data/raw/
    channel : int or None
        Indeks lead yang dipakai. Default: config.CHANNEL (0 = MLII).

    Returns
    -------
    signal : ndarray, shape (n_samples,)
        Sinyal ECG satu lead dalam satuan mV.
    fs : int
        Sampling frequency (Hz).
    ann_samples : ndarray, shape (n_ann,)
        Posisi (indeks sampel) setiap anotasi.
    ann_symbols : ndarray of str, shape (n_ann,)
        Simbol anotasi, misal 'N', 'V', '+'.
    """
    data_dir = Path(data_dir or config.DATA_RAW)
    channel = config.CHANNEL if channel is None else channel
    local_path = data_dir / record_name

    if (data_dir / f"{record_name}.dat").exists():
        record = wfdb.rdrecord(str(local_path))
        annotation = wfdb.rdann(str(local_path), "atr")
    else:
        print(f"File lokal tidak ada, mengambil record {record_name} dari PhysioNet ...")
        record = wfdb.rdrecord(record_name, pn_dir="mitdb")
        annotation = wfdb.rdann(record_name, "atr", pn_dir="mitdb")

    signal = np.asarray(record.p_signal[:, channel], dtype=float)
    fs = int(record.fs)
    ann_samples = np.asarray(annotation.sample, dtype=int)
    ann_symbols = np.asarray(annotation.symbol)

    return signal, fs, ann_samples, ann_symbols


def summarize_annotations(ann_symbols):
    """
    Hitung jumlah tiap simbol anotasi.

    Berguna untuk menjawab pertanyaan "ada berapa beat normal di dataset ini?"

    Returns
    -------
    dict : {simbol: jumlah}, terurut dari yang terbanyak.
    """
    symbols, counts = np.unique(ann_symbols, return_counts=True)
    order = np.argsort(-counts)
    return {str(symbols[i]): int(counts[i]) for i in order}


def make_synthetic_record(n_normal=600, n_pvc=250, fs=None, seed=0):
    """
    Buat sinyal ECG tiruan untuk menguji pipeline tanpa perlu dataset asli.

    BUKAN data medis sungguhan - hanya untuk memastikan kode berjalan
    (smoke test). Jangan dipakai untuk melaporkan hasil.

    Returns
    -------
    signal, fs, ann_samples, ann_symbols  (format sama dengan load_record)
    """
    fs = fs or config.FS
    rng = np.random.default_rng(seed)

    def qrs_template(width, amplitude, t_amp):
        """Satu beat sederhana: gelombang P kecil, QRS, lalu gelombang T."""
        t = np.arange(-0.25, 0.31, 1 / fs)
        p = 0.10 * np.exp(-((t + 0.18) ** 2) / (2 * 0.020 ** 2))
        q = -0.12 * np.exp(-((t + 0.02) ** 2) / (2 * (width * 0.4) ** 2))
        r = amplitude * np.exp(-(t ** 2) / (2 * width ** 2))
        s = -0.20 * np.exp(-((t - 0.025) ** 2) / (2 * (width * 0.6) ** 2))
        tw = t_amp * np.exp(-((t - 0.20) ** 2) / (2 * 0.045 ** 2))
        return p + q + r + s + tw

    labels, rr_list = [], []
    for _ in range(n_normal):
        labels.append("N")
        rr_list.append(rng.normal(0.80, 0.05))
    for _ in range(n_pvc):
        labels.append("V")
        rr_list.append(rng.normal(0.55, 0.05))  # PVC datang lebih awal (prematur)

    idx = rng.permutation(len(labels))
    labels = [labels[i] for i in idx]
    rr_list = [rr_list[i] for i in idx]

    total_len = int(np.sum(rr_list) * fs) + 2 * fs
    signal = rng.normal(0, 0.02, total_len)  # noise dasar

    pos, samples = fs, []
    for lab, rr in zip(labels, rr_list):
        if lab == "N":
            beat = qrs_template(width=0.012, amplitude=1.0, t_amp=0.25)
        else:
            # PVC: QRS lebih lebar, amplitudo lebih besar, gelombang T terbalik
            beat = qrs_template(width=0.030, amplitude=1.5, t_amp=-0.35)
        beat = beat * rng.normal(1.0, 0.08)

        start = pos - int(0.25 * fs)
        end = start + len(beat)
        if end >= total_len:
            break
        signal[start:end] += beat
        samples.append(pos)
        pos += int(rr * fs)

    labels = labels[: len(samples)]
    return signal, fs, np.array(samples, dtype=int), np.array(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Utilitas dataset MIT-BIH")
    parser.add_argument("--download", action="store_true", help="Download record ke data/raw/")
    parser.add_argument("--records", nargs="+", default=None, help="Daftar record, misal 106 208")
    parser.add_argument("--info", type=str, default=None, help="Tampilkan ringkasan anotasi satu record")
    args = parser.parse_args()

    if args.download:
        download_records(args.records)

    if args.info:
        sig, fs, samp, sym = load_record(args.info)
        print(f"\nRecord {args.info}")
        print(f"  Panjang sinyal : {len(sig)} sampel ({len(sig)/fs/60:.1f} menit)")
        print(f"  Sampling rate  : {fs} Hz")
        print(f"  Total anotasi  : {len(samp)}")
        print("  Distribusi simbol:")
        for s, c in summarize_annotations(sym).items():
            print(f"    {s!r:>5} : {c}")
