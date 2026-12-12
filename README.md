# Klasifikasi Beat ECG: Normal vs PVC

Proyek UAS Pengolahan Sinyal Biomedis — klasifikasi detak jantung pada sinyal
elektrokardiogram menjadi **Normal (N)** dan **Premature Ventricular Contraction
(PVC / V)**, memakai ekstraksi fitur dan machine learning.

---

## Latar Belakang

PVC adalah detak ektopik yang berasal dari ventrikel. Impulsnya tidak lewat
sistem konduksi His–Purkinje yang cepat, melainkan merambat lewat otot ventrikel
biasa. Akibatnya dua hal terlihat jelas di rekaman ECG:

1. **Kompleks QRS melebar** (umumnya > 120 ms), karena perambatan lebih lambat
2. **Detak datang lebih awal** dari jadwal, diikuti *compensatory pause*

Dua ciri inilah yang jadi dasar perancangan fitur di proyek ini: ciri pertama
ditangkap oleh fitur morfologi dan wavelet, ciri kedua oleh fitur interval RR.

---

## Dataset

**MIT-BIH Arrhythmia Database** (PhysioNet) — sampling rate 360 Hz, lead MLII.

| Record | Peran | Alasan dipilih |
|---|---|---|
| `106` | Latih + uji internal | Punya 520 beat PVC, cukup untuk diseimbangkan 520 : 520 |
| `208` | Uji independen | Pasien berbeda, juga banyak PVC — untuk menguji generalisasi |

Data tidak disimpan di repo (ukurannya besar dan bukan milik kita). Unduh dengan:

```bash
python src/load_data.py --download
```

---

## Alur Pipeline

```
Sinyal ECG mentah (record 106)
          │
          ▼
[1] Bandpass 0.5–40 Hz ─────────── buang baseline wander & noise otot
          │
          ▼
[2] Baca anotasi ──────────────── posisi R-peak + simbol (N / V)
          │
          ▼
[3] Segmentasi ────────────────── window 200 sampel di sekitar tiap R-peak
          │                        + hitung interval RR antar beat
          ▼
[4] Penyeimbangan ─────────────── undersampling Normal → 520 : 520
          │
          ▼
[5] Ekstraksi fitur ───────────── statistik, morfologi, RR, wavelet, STFT
          │
          ▼
[6] Split 70 / 30 ─────────────── stratified, proporsi kelas terjaga
          │
          ▼
[7] Cross-validation ──────────── stratified 5-fold pada data latih
          │
          ▼
[8] Evaluasi ──────────────────── data uji 30% (pasien sama)
          │
          ▼
[9] Uji independen ────────────── record 208 (pasien berbeda)
```

---

## Penjelasan Tiap Tahap

### 1. Preprocessing

Bandpass Butterworth 0.5–40 Hz dengan `filtfilt`.

`filtfilt` memproses sinyal dua arah sehingga tidak ada pergeseran fase. Ini
penting: kalau puncak R bergeser beberapa sampel, seluruh segmentasi ikut
melenceng.

### 2. Posisi Beat

Anotasi MIT-BIH menyimpan posisi tiap detak dalam satuan indeks sampel.
Anotasi non-beat (`+` pergantian ritme, `~` perubahan kualitas sinyal) dibuang
dulu — kalau ikut terhitung, interval RR jadi salah.

### 3. Segmentasi

Window per beat: **90 sampel sebelum + 110 sampel sesudah R-peak = 200 sampel**
(setara 250 ms + 306 ms = 556 ms), cukup mencakup gelombang P, kompleks QRS,
dan gelombang T.

### 4. Penyeimbangan Kelas

Record 106 punya sekitar 1507 beat Normal dan 520 PVC. Tanpa penyeimbangan,
model bisa mencapai akurasi ~74% hanya dengan selalu menebak "Normal" — tinggi
tapi tidak berguna. Kelas Normal karena itu di-*undersample* menjadi 520.

### 5. Ekstraksi Fitur

| Grup | Fitur | Jumlah |
|---|---|---|
| `stat` | mean, std, varians, skewness, kurtosis, RMS, peak-to-peak, energi, MAD, zero-crossing rate | 10 |
| `morph` | amplitudo R, posisi R, lebar QRS, luas QRS, amplitudo S, rata-rata paruh awal/akhir, kecuraman maksimum | 8 |
| `rr` | pre-RR, post-RR, rasio RR, rata-rata RR lokal, rasio terhadap RR lokal | 5 |
| `wavelet` | mean, std, energi, entropi untuk tiap sub-band DWT `db4` level 4 | 20 |
| `stft` | energi absolut dan relatif pada 5 pita frekuensi | 10 |
| | **total** | **53** |

**Kenapa `db4` level 4?** Bentuk wavelet Daubechies-4 menyerupai kompleks QRS,
jadi efisien merepresentasikan beat dengan sedikit koefisien. Pada fs = 360 Hz,
dekomposisi 4 level sudah mencakup pita frekuensi utama QRS (sekitar 11–22 Hz).

### 6. Klasifikasi

Lima model dibandingkan: Decision Tree, Random Forest, Gradient Boosting,
SVM (RBF), dan KNN.

Semua dibungkus dalam `Pipeline` berisi `StandardScaler` + classifier. Scaler
diletakkan **di dalam** pipeline, bukan di-fit duluan ke seluruh data — kalau
di-fit duluan, informasi dari fold validasi bocor ke proses training
(*data leakage*) dan hasilnya jadi terlalu optimistis.

### 7. Evaluasi

Metrik: Accuracy, Precision, Recall, F1-score, ROC-AUC, dan Confusion Matrix.

**Akurasi bukan metrik utama.** Pada deteksi aritmia, melewatkan PVC
(*false negative*) jauh lebih berbahaya daripada salah menandai beat normal.
Karena itu **recall kelas PVC** adalah angka paling penting secara klinis, dan
**F1** dipakai sebagai ringkasan keseimbangan precision–recall.

### 8. Perbandingan Kombinasi Fitur

Sebelas kombinasi diuji dengan model yang sama, sehingga perbedaan hasil murni
berasal dari fiturnya. Kepentingan tiap fitur diukur dua cara:

- **Impurity-based** (bawaan Random Forest) — cepat, tapi bias terhadap fitur
  dengan banyak nilai unik
- **Permutation importance** — satu fitur diacak, lalu diukur penurunan skornya.
  Lebih dapat dipercaya

Lalu model dilatih memakai top-1, top-2, top-3, … fitur untuk mencari jumlah
fitur minimal yang performanya masih mendekati maksimal.

### 9. Uji Independen (Inter-Patient)

Sampai tahap 8, data latih dan uji berasal dari pasien yang sama. Beat dari satu
pasien saling mirip, jadi akurasi tinggi di sana belum membuktikan apa-apa soal
kemampuan generalisasi.

Record 208 adalah pasien berbeda. Model dilatih ulang pada seluruh data record
106, lalu diuji pada 208. **Penurunan performa di sini adalah hal yang wajar
dan justru menarik untuk dibahas** — morfologi PVC berbeda antar pasien karena
lokasi fokus ektopik di ventrikel berbeda-beda.

---

## Cara Menjalankan

```bash
# 1. Clone repository
git clone https://github.com/theresiashi/ecg-pvc-beat-classification.git
cd ecg-pvc-beat-classification

# 2. Virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Cek environment sudah benar (tanpa perlu dataset)
python tests/smoke_test.py

# 5. Download dataset MIT-BIH
python src/load_data.py --download

# 6a. Jalankan seluruh pipeline sekali jalan
python run_pipeline.py

# 6b. Atau buka notebook untuk demo bertahap
jupyter notebook notebooks/analisis_lengkap.ipynb
```

Setelah `run_pipeline.py` selesai, semua gambar ada di `figures/` dan semua
tabel hasil di `results/`.

Perintah tambahan yang berguna:

```bash
python src/load_data.py --info 106     # lihat distribusi anotasi satu record
python run_pipeline.py --show          # tampilkan gambar di layar
python run_pipeline.py --synthetic     # uji pipeline tanpa dataset asli
```

---

## Struktur Repository

```
ecg-pvc-beat-classification/
│
├── src/
│   ├── config.py           semua parameter (window, filter, split, seed)
│   ├── load_data.py        baca record MIT-BIH + generator sinyal tiruan
│   ├── preprocessing.py    bandpass filter dan normalisasi
│   ├── segmentation.py     potong beat, label, hitung interval RR
│   ├── features.py         5 grup fitur + penyusun matriks fitur
│   ├── models.py           model, cross-validation, evaluasi, importance
│   └── visualization.py    semua fungsi plot
│
├── notebooks/
│   └── analisis_lengkap.ipynb    demo bertahap dengan penjelasan
│
├── tests/
│   └── smoke_test.py       uji cepat tanpa dataset
│
├── run_pipeline.py         jalankan semua tahap sekali jalan
├── figures/                output gambar
├── results/                output tabel (.csv)
├── data/raw/               dataset (tidak di-commit)
├── requirements.txt
└── README.md
```

**Di mana letak kode untuk tiap tahap:**

| Yang ditanyakan | File |
|---|---|
| Posisi beat & jumlah beat normal | `src/load_data.py`, `src/segmentation.py` |
| Ekstrak segment & parsing window | `src/segmentation.py` → `extract_beat_segments` |
| Plot beat normal vs PVC | `src/visualization.py` → `plot_beat_overlay`, `plot_mean_comparison` |
| Ekstraksi fitur | `src/features.py` |
| STFT & Wavelet | `src/features.py` → `stft_features`, `wavelet_features` |
| Klasifikasi & cross-validation | `src/models.py` |
| Kombinasi fitur & fitur minimal | `src/models.py` → `compare_feature_sets`, `minimal_feature_search` |
| Perbandingan fitur lintas-pasien | `src/models.py` → `compare_feature_sets_cross_record` |
| Peringkat fitur tunggal di pasien lain | `src/models.py` → `rank_features_single_cross_record` |
| Pencarian fitur minimal lintas-pasien | `src/models.py` → `minimal_feature_search_cross_record` |
| Seleksi fitur serakah (greedy) | `src/models.py` → `greedy_forward_selection_cross_record` |

---

## Hasil

Semua angka di bawah dihasilkan oleh `notebooks/analisis_lengkap.ipynb` dan
tersimpan di folder `results/`. Model terbaik menurut cross-validation:
**Random Forest**.

### Ringkasan tiga evaluasi

| Evaluasi | Accuracy | F1 (PVC) |
|---|---|---|
| Cross-validation 5-fold (data latih, record 106) | — | 1,0000 |
| Uji 30% (record 106, pasien sama) | 1,0000 | 1,0000 |
| **Uji independen (record 208, pasien berbeda)** | **0,9864** | **0,9866** |

Dua angka pertama sempurna, dan itu **bukan prestasi**: data latih dan uji
berasal dari pasien yang sama, sedangkan beat dari satu pasien bentuknya
nyaris identik. Angka yang bermakna adalah yang ketiga.

### Perbandingan model (cross-validation pada data latih)

| Model | F1 rata-rata | Std |
|---|---|---|
| Random Forest | 1,0000 | 0,0000 |
| SVM (RBF) | 0,9986 | 0,0027 |
| KNN (k=5) | 0,9986 | 0,0028 |
| Decision Tree | 0,9972 | 0,0034 |
| Gradient Boosting | 0,9972 | 0,0034 |

Kelima model praktis seri. Ini gejala bahwa soalnya terlalu mudah pada skema
intra-patient, bukan bahwa kelimanya sama bagusnya.

### Perbandingan kombinasi fitur (latih 106 → uji 208)

Karena cross-validation dalam satu pasien menghasilkan 1,0000 untuk hampir
semua kombinasi, perbandingan fitur diulang pada skema lintas-pasien, di mana
perbedaannya baru terlihat.

| Kombinasi fitur | Jumlah fitur | Accuracy | Recall PVC | Precision PVC | F1 PVC |
|---|---|---|---|---|---|
| **morph saja** | **8** | **0,9950** | 1,0000 | 0,9900 | **0,9950** |
| stat + morph | 18 | 0,9945 | 1,0000 | 0,9890 | 0,9945 |
| STFT saja | 10 | 0,9940 | 1,0000 | 0,9880 | 0,9940 |
| stat saja | 10 | 0,9914 | 1,0000 | 0,9832 | 0,9915 |
| wavelet saja | 20 | 0,9904 | 0,9929 | 0,9880 | 0,9904 |
| stat + morph + RR | 23 | 0,9874 | 0,9990 | 0,9764 | 0,9875 |
| morph + RR | 13 | 0,9874 | 0,9990 | 0,9764 | 0,9875 |
| semua fitur | 53 | 0,9864 | 1,0000 | 0,9735 | 0,9866 |
| stat + RR | 15 | 0,9768 | 0,9990 | 0,9566 | 0,9773 |
| wavelet + RR | 25 | 0,9672 | 0,9526 | 0,9813 | 0,9668 |
| RR saja | 5 | 0,7752 | 0,9909 | 0,6923 | 0,8151 |

### Peringkat fitur tunggal (masing-masing diuji sendirian di record 208)

| Peringkat | Fitur | Grup | Accuracy | Recall PVC | F1 PVC |
|---|---|---|---|---|---|
| 1 | `morph_qrs_width` | morph | 0,9955 | 1,0000 | 0,9955 |
| 2 | `stft_0_5hz` | stft | 0,9945 | 0,9960 | 0,9945 |
| 3 | `stft_25_40hz_rel` | stft | 0,9940 | 0,9990 | 0,9940 |
| 4 | `stat_kurtosis` | stat | 0,9909 | 0,9980 | 0,9910 |
| 5 | `stft_15_25hz_rel` | stft | 0,9904 | 1,0000 | 0,9905 |
| 6 | `stat_skew` | stat | 0,9778 | 0,9839 | 0,9780 |
| 7 | `stft_0_5hz_rel` | stft | 0,9688 | 1,0000 | 0,9697 |
| 8 | `stat_mad` | stat | 0,9466 | 0,9214 | 0,9452 |
| 9 | `morph_qrs_area` | morph | 0,9093 | 0,9960 | 0,9165 |
| 10 | `wav_cD4_mean` | wavelet | 0,9108 | 0,9556 | 0,9146 |
| … | … | … | … | … | … |
| 15 | `rr_pre_rr` | rr | 0,7535 | 0,9990 | 0,8021 |

### Berapa fitur minimal yang cukup?

Fitur ditambahkan satu per satu mengikuti peringkat di atas, performa diukur
di record 208.

| k | Fitur yang ditambahkan | Accuracy | Recall PVC | F1 PVC |
|---|---|---|---|---|
| 1 | `morph_qrs_width` | 0,9955 | 1,0000 | 0,9955 |
| **2** | **`stft_0_5hz`** | **0,9965** | **1,0000** | **0,9965** |
| 3 | `stft_25_40hz_rel` | 0,9950 | 1,0000 | 0,9950 |
| 4 | `stat_kurtosis` | 0,9950 | 1,0000 | 0,9950 |
| 5 | `stft_15_25hz_rel` | 0,9950 | 1,0000 | 0,9950 |
| 6 | `stat_skew` | 0,9924 | 1,0000 | 0,9925 |
| 8 | `stat_mad` | 0,9934 | 1,0000 | 0,9935 |
| 12 | `stft_5_15hz_rel` | 0,9929 | 1,0000 | 0,9930 |

**Dua fitur sudah optimal.** Menambah fitur setelah itu justru menurunkan
performa sedikit demi sedikit.

---

## Pembahasan

### 1. Satu fitur mengalahkan lima puluh tiga

`morph_qrs_width` sendirian mencapai F1 **0,9955** pada pasien yang belum
pernah dilihat model, sementara seluruh 53 fitur hanya mencapai **0,9866**.
Kombinasi terbaik hanya butuh **dua** fitur (F1 0,9965).

Ini masuk akal secara medis, bukan kebetulan statistik. Lebar QRS di atas
120 ms adalah **kriteria diagnostik PVC yang dipakai kardiolog**. Impuls PVC
berasal dari ventrikel dan merambat lewat otot jantung biasa, bukan lewat
sistem konduksi His–Purkinje yang cepat, sehingga depolarisasi berlangsung
lebih lama dan QRS melebar. Model menemukan kembali penanda yang memang
dipakai dalam praktik klinis.

### 2. Fitur frekuensi mengukur hal yang sama dari sudut lain

Tiga dari lima fitur terbaik berasal dari STFT: `stft_0_5hz` (energi pita
0–5 Hz), `stft_25_40hz_rel` (proporsi energi 25–40 Hz), dan `stft_15_25hz_rel`.

Ini konsisten dengan temuan pertama. QRS yang melebar berarti perubahan
amplitudo berlangsung lebih lambat, sehingga energi sinyal bergeser ke
frekuensi rendah dan proporsi energi frekuensi tinggi berkurang. Jadi fitur
STFT pada dasarnya mengukur pelebaran QRS juga, hanya dinyatakan dalam
domain frekuensi. Dua jalur pengukuran yang berbeda sampai pada kesimpulan
yang sama — itu menguatkan temuannya.

### 3. Interval RR: menangkap semua PVC, tapi banyak salah tuduh

`RR saja` adalah kombinasi terburuk (F1 0,8151), dan polanya yang menarik:

- Recall PVC **0,9909** — hampir semua PVC tertangkap
- Precision PVC **0,6923** — tapi banyak beat normal ikut dituduh PVC

Artinya prematuritas memang ciri PVC yang kuat, tapi **tidak spesifik**. Beat
prematur lain yang bukan PVC — misalnya APC yang berasal dari atrium, atau
fusion beat yang banyak terdapat di record 208 — juga punya interval RR yang
memendek. Yang membedakan PVC dari keduanya adalah morfologi: QRS PVC melebar,
QRS APC tetap sempit.

Konsekuensi praktisnya terlihat jelas: menambahkan RR ke kombinasi mana pun
justru **menurunkan** performa lintas-pasien. `stat + morph` turun dari 0,9945
menjadi 0,9875 ketika RR ditambahkan; `wavelet saja` turun dari 0,9904 menjadi
0,9668. Penyebabnya, interval RR absolut bergantung pada detak dasar pasien,
dan detak dasar record 208 berbeda dari record 106.

### 4. Kenapa hasil intra-patient tidak boleh dipercaya

Cross-validation di dalam record 106 memberi F1 **1,0000 untuk sepuluh dari
sebelas kombinasi fitur** — termasuk `RR saja` yang hanya memakai 5 fitur.
Kelima model juga praktis seri di angka yang sama.

Kalau laporan berhenti di sini, kesimpulannya akan salah: seolah semua fitur
sama bagusnya dan pemilihan fitur tidak penting. Padahal begitu diuji pada
pasien lain, selisihnya mencapai 18 poin F1 (0,9950 vs 0,8151).

Penyebabnya, beat dari satu pasien bentuknya nyaris identik, sehingga model
cukup menghafal bentuk beat pasien itu. Dalam literatur ECG, fenomena ini
dikenal sebagai inflasi hasil *intra-patient*, dan merupakan alasan de Chazal
dkk. memperkenalkan skema evaluasi *inter-patient*.

### 5. Tidak ada PVC yang terlewat

Pada seluruh percobaan fitur minimal, recall PVC bernilai **1,0000**. Semua
992 beat PVC di record 208 terdeteksi; kesalahan yang terjadi seluruhnya
berupa beat normal yang salah ditandai sebagai PVC (*false alarm*).

Arah kesalahan ini yang diinginkan secara klinis. PVC yang terlewat berarti
aritmia tidak terdeteksi; false alarm hanya berarti beat perlu diperiksa
ulang oleh tenaga medis.

### 6. Keterbatasan

- **Hanya dua record** yang dipakai. Kesimpulan tentang generalisasi antar
  pasien akan jauh lebih kuat bila diuji pada lebih banyak pasien.
- **Undersampling membuang data.** Sekitar 985 beat Normal di record 106 tidak
  dipakai. Alternatifnya `class_weight="balanced"` yang memakai seluruh data.
- **R-peak diambil dari anotasi ahli**, bukan dari algoritma deteksi otomatis
  seperti Pan–Tompkins. Dalam sistem nyata, kesalahan deteksi R-peak akan
  menambah sumber galat.
- **Pemilihan fitur minimal diukur pada record 208**, yang juga dipakai sebagai
  data uji. Angka 0,9965 karena itu bersifat optimistis — ia batas atas, bukan
  perkiraan performa pada pasien ketiga yang benar-benar baru.
- **Lebar QRS dihitung secara sederhana**, yaitu rentang di sekitar puncak R
  yang amplitudonya melebihi 20% puncak. Ini perkiraan, bukan pengukuran
  onset–offset QRS yang baku secara klinis.

---

## Daftar Gambar

| Berkas | Isi |
|---|---|
| `01_sinyal_dan_posisi_beat.png` | Sinyal terfilter dengan penanda posisi beat |
| `02`, `03_distribusi_beat_*.png` | Jumlah beat sebelum dan sesudah diseimbangkan |
| `04_overlay_beat_per_kelas.png` | Semua beat Normal dan PVC ditumpuk |
| `05_perbandingan_mean_beat.png` | Rata-rata kedua kelas dengan pita ±1 SD |
| `06_dekomposisi_wavelet.png` | Sub-band DWT satu contoh beat tiap kelas |
| `07_spektrogram_stft.png` | Peta waktu–frekuensi tiap kelas |
| `08_distribusi_fitur_statistik.png` | Histogram tiap fitur per kelas |
| `09_korelasi_antar_fitur.png` | Heatmap korelasi |
| `10_pca_ruang_fitur.png` | Proyeksi PCA 2 dimensi |
| `11_perbandingan_model_cv.png` | Skor cross-validation antar model |
| `12_confusion_matrix_uji_internal.png` | Confusion matrix data uji 30% |
| `13_trade_off_jumlah_fitur.png` | Peringkat kombinasi fitur + trade-off |
| `14_feature_importance.png` | 20 fitur paling berpengaruh |
| `15_kurva_fitur_minimal.png` | Performa vs jumlah fitur teratas |
| `16_confusion_matrix_uji_record208.png` | Confusion matrix uji independen |
| `17_kombinasi_fitur_lintas_pasien.png` | Peringkat kombinasi fitur, diuji di record 208 |
| `18_fitur_minimal_lintas_pasien.png` | Kurva jumlah fitur vs performa lintas-pasien |
| `19_peringkat_fitur_lintas_pasien.png` | Peringkat fitur tunggal, diuji di record 208 |

---

## Dependencies

Lihat `requirements.txt`. Library utama: `wfdb`, `numpy`, `scipy`, `PyWavelets`,
`scikit-learn`, `matplotlib`, `pandas`.

---

## Referensi

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.*
  IEEE Engineering in Medicine and Biology Magazine, 2001.
- Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.*
  Circulation, 2000.
- MIT-BIH Arrhythmia Database: https://physionet.org/content/mitdb/

---

## Penulis

Nama — NIM
Mata Kuliah Pengolahan Sinyal Biomedis
