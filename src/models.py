"""
Model klasifikasi, cross-validation, dan evaluasi.

Semua model dibungkus dalam Pipeline berisi StandardScaler + classifier.
Alasannya: SVM dan KNN bekerja berdasarkan jarak antar titik, jadi fitur
dengan skala besar (misal energi) akan mendominasi fitur berskala kecil
(misal skewness) kalau tidak distandarisasi. Model berbasis pohon tidak
terpengaruh scaling, tapi tetap dibungkus agar kodenya seragam.

Scaler ditaruh DI DALAM pipeline, bukan di-fit duluan ke seluruh data.
Kalau scaler di-fit ke seluruh data sebelum split, informasi dari data test
bocor ke proses training (data leakage) dan hasilnya jadi terlalu optimistis.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config


def get_models(random_state=None):
    """
    Kumpulan model yang dibandingkan.

    Returns
    -------
    dict : {nama_model: Pipeline}
    """
    rs = config.RANDOM_STATE if random_state is None else random_state
    return {
        "Decision Tree": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", DecisionTreeClassifier(max_depth=6, random_state=rs)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200, max_depth=None, n_jobs=-1, random_state=rs
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GradientBoostingClassifier(random_state=rs)),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("scaler", StandardScaler()),
                # probability=False: lebih cepat. Untuk ROC-AUC dipakai
                # decision_function, yang sama-sama memberi skor kontinu.
                ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=rs)),
            ]
        ),
        "KNN (k=5)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
            ]
        ),
    }


def split_data(X, y, test_size=None, random_state=None):
    """
    Bagi data jadi train dan test, 70% : 30%.

    stratify=y memastikan proporsi kelas Normal dan PVC sama di train dan test.
    Tanpa ini, pembagian acak bisa menghasilkan test set yang timpang.
    """
    test_size = config.TEST_SIZE if test_size is None else test_size
    rs = config.RANDOM_STATE if random_state is None else random_state
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=rs)


def cross_validate_models(X, y, models=None, cv_folds=None, scoring="f1", random_state=None):
    """
    Jalankan stratified k-fold cross-validation untuk tiap model.

    StratifiedKFold dipakai (bukan KFold biasa) agar tiap lipatan punya
    proporsi kelas yang sama dengan data penuh.

    Returns
    -------
    DataFrame : kolom model, mean, std, dan skor tiap fold.
    """
    cv_folds = config.CV_FOLDS if cv_folds is None else cv_folds
    rs = config.RANDOM_STATE if random_state is None else random_state
    models = models or get_models(rs)

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)
    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=skf, scoring=scoring, n_jobs=1)
        row = {
            "model": name,
            f"{scoring}_mean": float(np.mean(scores)),
            f"{scoring}_std": float(np.std(scores)),
        }
        for i, s in enumerate(scores, start=1):
            row[f"fold{i}"] = float(s)
        rows.append(row)

    return pd.DataFrame(rows).sort_values(f"{scoring}_mean", ascending=False, ignore_index=True)


def evaluate_model(model, X_test, y_test, label_names=None):
    """
    Hitung metrik evaluasi pada data uji.

    Kenapa tidak cuma accuracy: pada deteksi aritmia, kesalahan melewatkan PVC
    (false negative) jauh lebih berbahaya daripada salah menandai beat normal.
    Jadi recall kelas PVC adalah metrik yang paling penting secara klinis,
    dan F1 dipakai sebagai ringkasan keseimbangan precision-recall.

    Returns
    -------
    dict metrik, confusion matrix (ndarray), dan laporan teks.
    """
    label_names = label_names or config.LABEL_NAMES
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_pvc": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall_pvc": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1_pvc": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

    # ROC-AUC butuh skor kontinu, bukan sekadar label prediksi.
    # Model berbasis pohon menyediakan predict_proba; SVM menyediakan
    # decision_function. Keduanya sama-sama bisa dipakai.
    try:
        if hasattr(model, "predict_proba"):
            score = model.predict_proba(X_test)[:, 1]
        else:
            score = model.decision_function(X_test)
        metrics["roc_auc"] = roc_auc_score(y_test, score)
    except Exception:
        metrics["roc_auc"] = np.nan

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=[label_names[0], label_names[1]], zero_division=0
    )
    return metrics, cm, report


def compare_feature_sets(feature_df, y, feature_sets, model_name="Random Forest",
                         cv_folds=None, random_state=None):
    """
    Bandingkan performa beberapa kombinasi fitur memakai satu model yang sama.

    Ini inti dari pertanyaan "fitur apa yang paling berpengaruh, dan apakah
    bisa pakai fitur seminimal mungkin tapi hasil tetap maksimal?"

    Parameters
    ----------
    feature_sets : dict
        {nama_kombinasi: list_nama_kolom}

    Returns
    -------
    DataFrame : nama kombinasi, jumlah fitur, F1 mean dan std dari CV.
    """
    cv_folds = config.CV_FOLDS if cv_folds is None else cv_folds
    rs = config.RANDOM_STATE if random_state is None else random_state
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)

    rows = []
    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in feature_df.columns]
        if not cols:
            continue
        model = get_models(rs)[model_name]
        X = feature_df[cols].to_numpy()
        f1 = cross_val_score(model, X, y, cv=skf, scoring="f1", n_jobs=1)
        acc = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=1)
        rows.append(
            {
                "kombinasi_fitur": name,
                "jumlah_fitur": len(cols),
                "f1_mean": float(np.mean(f1)),
                "f1_std": float(np.std(f1)),
                "acc_mean": float(np.mean(acc)),
            }
        )

    return pd.DataFrame(rows).sort_values("f1_mean", ascending=False, ignore_index=True)


def get_feature_importance(feature_df, y, random_state=None, n_repeats=10):
    """
    Peringkat kepentingan fitur dengan dua cara.

    1. Impurity-based (bawaan Random Forest): cepat, tapi bias terhadap fitur
       dengan banyak nilai unik.
    2. Permutation importance: mengacak satu fitur lalu mengukur penurunan skor.
       Lebih dapat dipercaya, tapi lebih lambat.

    Keduanya ditampilkan supaya bisa saling mengoreksi.

    Returns
    -------
    DataFrame : fitur, grup, importance_impurity, importance_permutation.
    """
    from .features import group_of

    rs = config.RANDOM_STATE if random_state is None else random_state
    X = feature_df.to_numpy()

    model = get_models(rs)["Random Forest"]
    X_tr, X_te, y_tr, y_te = split_data(X, y, random_state=rs)
    model.fit(X_tr, y_tr)

    impurity = model.named_steps["clf"].feature_importances_
    perm = permutation_importance(
        model, X_te, y_te, n_repeats=n_repeats, random_state=rs, scoring="f1", n_jobs=1
    )

    df = pd.DataFrame(
        {
            "fitur": feature_df.columns,
            "grup": [group_of(c) for c in feature_df.columns],
            "importance_impurity": impurity,
            "importance_permutation": perm.importances_mean,
        }
    )
    return df.sort_values("importance_permutation", ascending=False, ignore_index=True)


def minimal_feature_search(feature_df, y, importance_df, max_k=12,
                           model_name="Random Forest", cv_folds=None, random_state=None):
    """
    Cari jumlah fitur paling sedikit yang performanya masih mendekati maksimal.

    Caranya: urutkan fitur dari paling penting, lalu latih model memakai
    top-1, top-2, top-3, ... fitur. Plot hasilnya akan memperlihatkan titik
    di mana penambahan fitur sudah tidak memberi perbaikan berarti.

    Returns
    -------
    DataFrame : k, daftar fitur, f1_mean, f1_std.
    """
    cv_folds = config.CV_FOLDS if cv_folds is None else cv_folds
    rs = config.RANDOM_STATE if random_state is None else random_state
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=rs)

    ranked = importance_df["fitur"].tolist()
    rows = []
    for k in range(1, min(max_k, len(ranked)) + 1):
        cols = ranked[:k]
        model = get_models(rs)[model_name]
        X = feature_df[cols].to_numpy()
        scores = cross_val_score(model, X, y, cv=skf, scoring="f1", n_jobs=1)
        rows.append(
            {
                "k": k,
                "fitur_terakhir_ditambah": cols[-1],
                "f1_mean": float(np.mean(scores)),
                "f1_std": float(np.std(scores)),
            }
        )
    return pd.DataFrame(rows)


# ==========================================================================
# EVALUASI LINTAS-PASIEN (INTER-PATIENT)
# ==========================================================================
# Cross-validation di dalam satu record sering menghasilkan skor sempurna
# (F1 = 1,0) karena beat dari pasien yang sama bentuknya nyaris identik.
# Akibatnya perbandingan antar kombinasi fitur jadi tidak informatif -
# semuanya sama-sama 1,0. Fungsi di bawah mengukur hal yang sama, tetapi
# dengan melatih di satu record dan menguji di record pasien lain, sehingga
# perbedaan antar fitur baru benar-benar terlihat.

def compare_feature_sets_cross_record(
    X_train_df, y_train, X_test_df, y_test, feature_sets,
    model_name="Random Forest", random_state=None
):
    """
    Bandingkan kombinasi fitur pada skema lintas-pasien.

    Model dilatih memakai SELURUH data record latih, lalu diuji pada record
    pasien lain. Karena soalnya jauh lebih sulit daripada cross-validation
    dalam satu pasien, skornya menyebar dan kombinasi fitur bisa diperingkat.

    Parameters
    ----------
    X_train_df, X_test_df : DataFrame
        Matriks fitur record latih dan record uji, kolomnya harus sama.
    feature_sets : dict
        {nama_kombinasi: daftar_nama_kolom}

    Returns
    -------
    DataFrame : nama kombinasi, jumlah fitur, accuracy, recall, F1 di record uji.
    """
    rs = config.RANDOM_STATE if random_state is None else random_state
    rows = []

    for name, cols in feature_sets.items():
        cols = [c for c in cols if c in X_train_df.columns and c in X_test_df.columns]
        if not cols:
            continue
        model = get_models(rs)[model_name]
        model.fit(X_train_df[cols].to_numpy(), y_train)
        metrics, _, _ = evaluate_model(model, X_test_df[cols].to_numpy(), y_test)
        rows.append(
            {
                "kombinasi_fitur": name,
                "jumlah_fitur": len(cols),
                "accuracy": metrics["accuracy"],
                "recall_pvc": metrics["recall_pvc"],
                "precision_pvc": metrics["precision_pvc"],
                "f1_pvc": metrics["f1_pvc"],
            }
        )

    return pd.DataFrame(rows).sort_values("f1_pvc", ascending=False, ignore_index=True)


def minimal_feature_search_cross_record(
    X_train_df, y_train, X_test_df, y_test, importance_df,
    max_k=12, model_name="Random Forest", random_state=None
):
    """
    Cari jumlah fitur minimal, diukur pada record pasien lain.

    Sama idenya dengan minimal_feature_search, tetapi skornya diambil dari
    record uji independen. Kurvanya lebih jujur: menambah fitur tidak selalu
    menaikkan performa lintas-pasien, kadang justru menurunkan karena model
    makin menyesuaikan diri pada ciri khas pasien latih.

    Returns
    -------
    DataFrame : k, fitur yang baru ditambahkan, accuracy, recall, F1 di record uji.
    """
    rs = config.RANDOM_STATE if random_state is None else random_state
    ranked = [f for f in importance_df["fitur"].tolist() if f in X_train_df.columns]

    rows = []
    for k in range(1, min(max_k, len(ranked)) + 1):
        cols = ranked[:k]
        model = get_models(rs)[model_name]
        model.fit(X_train_df[cols].to_numpy(), y_train)
        metrics, _, _ = evaluate_model(model, X_test_df[cols].to_numpy(), y_test)
        rows.append(
            {
                "k": k,
                "fitur_terakhir_ditambah": cols[-1],
                "accuracy": metrics["accuracy"],
                "recall_pvc": metrics["recall_pvc"],
                "f1_pvc": metrics["f1_pvc"],
            }
        )
    return pd.DataFrame(rows)


def get_feature_importance_cross_record(
    X_train_df, y_train, X_test_df, y_test,
    model_name="Random Forest", n_repeats=10, random_state=None
):
    """
    Peringkat kepentingan fitur, diukur pada record pasien lain.

    Kenapa perlu versi ini: kalau permutation importance dihitung di dalam
    satu pasien yang skornya sudah 1,0, mengacak satu fitur tidak menurunkan
    skor sama sekali - fitur lain yang berkorelasi langsung menggantikan
    perannya. Akibatnya semua fitur dapat nilai 0 dan peringkatnya jadi acak.

    Dengan mengukur di record pasien lain, pertanyaannya berubah menjadi
    "fitur mana yang benar-benar dibutuhkan agar model tetap bekerja pada
    pasien yang belum pernah dilihat" - dan itulah yang ingin kita ketahui.

    Returns
    -------
    DataFrame : fitur, grup, importance_impurity, importance_permutation,
                diurutkan dari yang paling berpengaruh.
    """
    from .features import group_of

    rs = config.RANDOM_STATE if random_state is None else random_state
    model = get_models(rs)[model_name]
    model.fit(X_train_df.to_numpy(), y_train)

    perm = permutation_importance(
        model, X_test_df.to_numpy(), y_test,
        n_repeats=n_repeats, random_state=rs, scoring="f1", n_jobs=1,
    )

    clf = model.named_steps["clf"]
    impurity = (
        clf.feature_importances_
        if hasattr(clf, "feature_importances_")
        else np.full(X_train_df.shape[1], np.nan)
    )

    df = pd.DataFrame(
        {
            "fitur": X_train_df.columns,
            "grup": [group_of(c) for c in X_train_df.columns],
            "importance_impurity": impurity,
            "importance_permutation": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    )
    return df.sort_values("importance_permutation", ascending=False, ignore_index=True)


def rank_features_single_cross_record(
    X_train_df, y_train, X_test_df, y_test,
    model_name="Random Forest", random_state=None
):
    """
    Peringkat fitur berdasarkan performa masing-masing fitur SENDIRIAN.

    Untuk setiap fitur, model dilatih hanya memakai satu kolom itu, lalu
    diuji di record pasien lain. Hasilnya menjawab pertanyaan sederhana:
    "kalau cuma boleh pakai satu fitur ini, seberapa jauh modelnya bisa
    bekerja pada pasien baru?"

    Keunggulan dibanding permutation importance: tidak pernah jatuh ke nol
    untuk semua fitur, karena tiap fitur diukur terpisah tanpa ditutupi
    fitur lain yang berkorelasi. Kelemahannya: tidak memperhitungkan
    kerja sama antar fitur - dua fitur yang lemah sendirian bisa saja kuat
    kalau dipakai bersama.

    Returns
    -------
    DataFrame : fitur, grup, accuracy, recall_pvc, f1_pvc - diurutkan dari
                F1 tertinggi. Kolom 'fitur' bisa langsung dipakai oleh
                minimal_feature_search_cross_record.
    """
    from .features import group_of

    rs = config.RANDOM_STATE if random_state is None else random_state
    rows = []
    for col in X_train_df.columns:
        model = get_models(rs)[model_name]
        model.fit(X_train_df[[col]].to_numpy(), y_train)
        m, _, _ = evaluate_model(model, X_test_df[[col]].to_numpy(), y_test)
        rows.append(
            {
                "fitur": col,
                "grup": group_of(col),
                "accuracy": m["accuracy"],
                "recall_pvc": m["recall_pvc"],
                "f1_pvc": m["f1_pvc"],
            }
        )
    df = pd.DataFrame(rows).sort_values("f1_pvc", ascending=False, ignore_index=True)
    # kolom bernama importance_* supaya bisa dipakai fungsi plot yang sama
    df["importance_permutation"] = df["f1_pvc"]
    return df


def greedy_forward_selection_cross_record(
    X_train_df, y_train, X_test_df, y_test, max_k=8,
    model_name="Random Forest", random_state=None, verbose=True
):
    """
    Pilih fitur satu per satu secara serakah, diukur di record pasien lain.

    Mulai dari nol fitur. Pada tiap langkah, dicoba semua fitur yang belum
    terpakai, dan yang paling menaikkan F1 di record uji dipilih. Diulang
    sampai max_k fitur.

    Ini jawaban paling langsung untuk "berapa fitur paling sedikit yang
    hasilnya tetap maksimal", karena yang dicari bukan fitur yang bagus
    sendirian, melainkan kombinasi kecil yang bagus bersama-sama.

    Catatan: memilih fitur berdasarkan skor di record uji berarti record uji
    ikut memengaruhi pemilihan. Jadi angka akhirnya adalah batas atas yang
    optimistis, bukan estimasi performa pada pasien ketiga yang benar-benar
    baru. Sebutkan hal ini kalau hasilnya dilaporkan.

    Perkiraan waktu: sekitar max_k x jumlah_fitur kali pelatihan model.

    Returns
    -------
    DataFrame : k, fitur yang dipilih di langkah itu, daftar fitur sejauh ini,
                accuracy, recall_pvc, f1_pvc.
    """
    rs = config.RANDOM_STATE if random_state is None else random_state
    remaining = list(X_train_df.columns)
    selected, rows = [], []

    for k in range(1, min(max_k, len(X_train_df.columns)) + 1):
        best_col, best_metrics, best_f1 = None, None, -np.inf
        for col in remaining:
            cols = selected + [col]
            model = get_models(rs)[model_name]
            model.fit(X_train_df[cols].to_numpy(), y_train)
            m, _, _ = evaluate_model(model, X_test_df[cols].to_numpy(), y_test)
            if m["f1_pvc"] > best_f1:
                best_f1, best_col, best_metrics = m["f1_pvc"], col, m

        selected.append(best_col)
        remaining.remove(best_col)
        rows.append(
            {
                "k": k,
                "fitur_dipilih": best_col,
                "kombinasi": ", ".join(selected),
                "accuracy": best_metrics["accuracy"],
                "recall_pvc": best_metrics["recall_pvc"],
                "f1_pvc": best_metrics["f1_pvc"],
            }
        )
        if verbose:
            print(f"  k={k}: + {best_col:<24} F1={best_f1:.4f}  acc={best_metrics['accuracy']:.4f}")

    return pd.DataFrame(rows)
