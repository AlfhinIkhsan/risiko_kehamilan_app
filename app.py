import textwrap

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from collections import Counter

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# ----------------------------------------------------------------------------
# PENTING: fungsi ini WAJIB ada persis sama seperti di notebook (cell 33),
# karena trained_models.pkl menyimpan pipeline SMOTE yang sampling_strategy-nya
# berupa functools.partial(partial_smote_strategy, ratio=0.5). joblib/pickle
# hanya menyimpan REFERENSI nama fungsi tsb (bukan isi kodenya), jadi saat
# di-load di app.py, Python mencari fungsi bernama sama ini di modul __main__
# (app.py) -- kalau tidak ada di sini, akan muncul:
#   AttributeError: Can't get attribute 'partial_smote_strategy' on <module '__main__' ...>
def partial_smote_strategy(y, ratio=0.5):
    """Sintesis tiap kelas minoritas hanya sampai `ratio` x jumlah kelas mayoritas
    (bukan diseimbangkan penuh ke 1:1:1). Tidak pernah mengurangi kelas (target
    minimal = jumlah sampel asli kelas tsb)."""
    counts = Counter(y)
    majority_count = max(counts.values())
    strategy = {}
    for cls, count in counts.items():
        target = int(round(majority_count * ratio))
        if target > count:
            strategy[cls] = target
    return strategy

# ----------------------------------------------------------------------------
# Konfigurasi halaman
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Klasifikasi Risiko Kehamilan",
    page_icon="\U0001FA7A",
    layout="wide",
)

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; }

    .result-box {
        border-radius: 12px;
        border: 1px solid #2a2f3a;
        background-color: #151a22;
        padding: 24px 28px;
        margin-top: 8px;
        margin-bottom: 16px;
    }
    .result-title { margin-bottom: 4px; }
    .result-sub { color: #9aa0a8; font-size: 0.9rem; margin-bottom: 18px; }

    .warning-box {
        background-color: #3a3116;
        border: 1px solid #f5a623;
        color: #f5c26b;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 12px;
        font-size: 0.95rem;
    }
    .ok-box {
        background-color: #10241a;
        border: 1px solid #21c95e;
        color: #7fe3a3;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 12px;
        font-size: 0.95rem;
    }
    .section-header {
        margin-top: 28px;
        margin-bottom: 4px;
    }

    .model-card {
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        height: 100%;
    }
    .model-card-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .model-card-sub {
        color: #9aa0a8;
        font-size: 0.85rem;
        margin-bottom: 14px;
    }
    .prob-row { margin-bottom: 10px; }
    .prob-label { font-size: 0.9rem; margin-bottom: 3px; }
    .prob-track {
        background-color: #2a2f3a;
        border-radius: 4px;
        height: 9px;
        width: 100%;
    }
    .prob-fill {
        height: 9px;
        border-radius: 4px;
    }
    .contrib-divider {
        border-top: 1px solid #2a2f3a;
        margin: 14px 0 12px 0;
    }
    .contrib-heading {
        font-weight: 600;
        margin-bottom: 8px;
        font-size: 0.95rem;
    }
    .contrib-line {
        font-size: 0.85rem;
        margin-bottom: 6px;
        line-height: 1.4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

RISK_STYLE = {
    "Low Risk":  {"label": "Risiko Rendah", "color": "#21c95e"},
    "Mid Risk":  {"label": "Risiko Sedang", "color": "#f5a623"},
    "High Risk": {"label": "Risiko Tinggi", "color": "#ef4444"},
}

MODEL_ORDER = ["Logistic Regression", "Random Forest", "SVM"]

FALLBACK_CLASS_ORDER = ["High Risk", "Low Risk", "Mid Risk"]
FALLBACK_CONFUSION_MATRICES = {
    "Logistic Regression": np.array([
        [3, 0, 1],
        [1, 44, 17],
        [7, 11, 21],
    ]),
    "Random Forest": np.array([
        [4, 0, 0],
        [0, 60, 2],
        [2, 6, 31],
    ]),
    "SVM": np.array([
        [3, 0, 1],
        [0, 50, 12],
        [1, 8, 30],
    ]),
}

FALLBACK_TEST_METRICS = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "SVM"],
        "Accuracy": [0.648, 0.905, 0.790],
        "Precision": [0.537, 0.838, 0.770],
        "Recall": [0.666, 0.921, 0.775],
        "F1-Score": [0.564, 0.866, 0.772],
    }
)

@st.cache_resource
def load_artifacts():
    base = Path(__file__).parent
    models = joblib.load(base / "trained_models.pkl")
    label_encoder = joblib.load(base / "label_encoder.pkl")
    feature_columns = joblib.load(base / "feature_columns.pkl")
    return models, label_encoder, feature_columns


try:
    models, label_encoder, feature_columns = load_artifacts()
    artifacts_ok = True
except FileNotFoundError:
    artifacts_ok = False

if not artifacts_ok:
    st.error(
        "File model (trained_models.pkl, label_encoder.pkl, feature_columns.pkl) belum ditemukan. "
        "Jalankan notebook sampai cell export di bagian akhir, lalu taruh ketiga file itu satu folder dengan app.py ini."
    )
    st.stop()


BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_optional_pkl(filename):
    try:
        return joblib.load(BASE_DIR / filename)
    except FileNotFoundError:
        return None


@st.cache_resource
def load_optional_csv(filename, index_col=None):
    try:
        return pd.read_csv(BASE_DIR / filename, index_col=index_col)
    except FileNotFoundError:
        return None


_cm_dict = load_optional_pkl("confusion_matrices.pkl")
_cm_class_order = load_optional_pkl("class_names.pkl")
if _cm_dict is not None and _cm_class_order is not None:
    CONFUSION_MATRICES = _cm_dict
    CLASS_ORDER = list(_cm_class_order)
    CM_IS_REAL_DATA = True
else:
    CONFUSION_MATRICES = FALLBACK_CONFUSION_MATRICES
    CLASS_ORDER = FALLBACK_CLASS_ORDER
    CM_IS_REAL_DATA = False

CLASS_LABELS = [RISK_STYLE[c]["label"] for c in CLASS_ORDER]

classification_reports = load_optional_pkl("classification_reports.pkl")
train_test_summary_df = load_optional_csv("train_test_summary.csv")
results_df_real = load_optional_csv("results_df.csv")
feature_importance_df = load_optional_csv("feature_importance.csv", index_col=0)
class_distribution_df = load_optional_csv("class_distribution.csv", index_col=0)
feature_correlation_df = load_optional_csv("feature_correlation.csv", index_col=0)


# ----- Artifact tambahan: Learning Curve (train vs validation F1-macro per model) -----
learning_curve_data = load_optional_pkl("learning_curve_data.pkl")

# ----- Artifact tambahan: SHAP background sample (untuk penjelasan per-prediksi) -----
shap_background_df = load_optional_pkl("shap_background.pkl")
SHAP_READY = SHAP_AVAILABLE and shap_background_df is not None

if SHAP_READY:
    # Pastikan urutan kolom background persis sama dengan feature_columns saat training
    shap_background_df = shap_background_df.reindex(columns=feature_columns, fill_value=0).astype(float)


@st.cache_resource
def get_shap_explainer(model_name):
    """Bangun SHAP explainer generik (black-box) untuk satu model.
    Memakai fungsi predict_proba pipeline lengkap (scaler+SMOTE-skip-saat-predict+clf),
    jadi berlaku seragam untuk Logistic Regression, Random Forest, maupun SVM,
    tanpa perlu membongkar isi pipeline masing-masing."""
    model = models[model_name]

    def predict_fn(data):
        df = pd.DataFrame(data, columns=feature_columns)
        return model.predict_proba(df)

    explainer = shap.Explainer(predict_fn, shap_background_df, algorithm="auto")
    return explainer

TEST_METRICS = FALLBACK_TEST_METRICS.copy()
if results_df_real is not None:
    rename_map = {c: c.replace("-Score", "").replace(" (macro)", "") for c in results_df_real.columns}
    tmp = results_df_real.rename(columns=rename_map)
    keep_cols = [c for c in ["Model", "Accuracy", "Precision", "Recall", "F1"] if c in tmp.columns]
    tmp = tmp[keep_cols].rename(columns={"F1": "F1-Score"})
    TEST_METRICS = tmp

# ----------------------------------------------------------------------------
# Fungsi bantu: gambar heatmap confusion matrix
# ----------------------------------------------------------------------------
def plot_confusion_matrix(cm: np.ndarray, model_name: str, class_labels=None, title_suffix=""):
    labels = class_labels if class_labels is not None else CLASS_LABELS
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    fig.patch.set_facecolor("#151a22")
    ax.set_facecolor("#151a22")

    ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, color="#e6e6e6", fontsize=9, rotation=20, ha="right")
    ax.set_yticklabels(labels, color="#e6e6e6", fontsize=9)
    ax.set_xlabel("Prediksi Model", color="#e6e6e6", fontsize=9)
    ax.set_ylabel("Label Sebenarnya", color="#e6e6e6", fontsize=9)
    ax.set_title(f"Confusion Matrix \u2014 {model_name}{title_suffix}", color="#e6e6e6", fontsize=11, pad=10)

    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "#1f2430"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    return fig


def plot_bar_dark(categories, values, title, xlabel, color="#4c8bf5", horizontal=True, xerr=None):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    fig.patch.set_facecolor("#151a22")
    ax.set_facecolor("#151a22")
    if horizontal:
        ax.barh(categories, values, color=color, xerr=xerr)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, color="#e6e6e6", fontsize=9)
    else:
        ax.bar(categories, values, color=color)
        ax.set_ylabel(xlabel, color="#e6e6e6", fontsize=9)
    ax.set_title(title, color="#e6e6e6", fontsize=11, pad=10)
    ax.tick_params(colors="#e6e6e6", labelsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2a2f3a")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(corr_df):
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("#151a22")
    ax.set_facecolor("#151a22")
    im = ax.imshow(corr_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_df.columns)))
    ax.set_yticks(range(len(corr_df.index)))
    ax.set_xticklabels(corr_df.columns, color="#e6e6e6", fontsize=8, rotation=45, ha="right")
    ax.set_yticklabels(corr_df.index, color="#e6e6e6", fontsize=8)
    for i in range(corr_df.shape[0]):
        for j in range(corr_df.shape[1]):
            val = corr_df.values[i, j]
            color = "white" if abs(val) > 0.5 else "#1f2430"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Korelasi Antar Fitur Numerik", color="#e6e6e6", fontsize=11, pad=10)
    fig.tight_layout()
    return fig


def plot_learning_curve(lc: dict, model_name: str):
    """Gambar ulang learning curve (train vs validation F1-macro) satu model,
    dari data mentah yang disimpan notebook (learning_curve_data.pkl)."""
    train_sizes = lc["train_sizes"]
    train_mean, train_std = lc["train_mean"], lc["train_std"]
    val_mean, val_std = lc["val_mean"], lc["val_std"]

    fig, ax = plt.subplots(figsize=(6, 4.2))
    fig.patch.set_facecolor("#151a22")
    ax.set_facecolor("#151a22")

    ax.plot(train_sizes, train_mean, "o-", label="Training score", color="#4c8bf5")
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color="#4c8bf5")
    ax.plot(train_sizes, val_mean, "o-", label="Validation score", color="#21c95e")
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.15, color="#21c95e")

    ax.set_title(f"Learning Curve \u2014 {model_name}", color="#e6e6e6", fontsize=11, pad=10)
    ax.set_xlabel("Jumlah Sampel Training", color="#e6e6e6", fontsize=9)
    ax.set_ylabel("F1-macro", color="#e6e6e6", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors="#e6e6e6", labelsize=9)
    ax.legend(facecolor="#151a22", edgecolor="#2a2f3a", labelcolor="#e6e6e6", fontsize=8, loc="best")
    for spine in ax.spines.values():
        spine.set_color("#2a2f3a")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# TAMBAHAN: Tampilan Manusiawi untuk Kontribusi Fitur SHAP
# ----------------------------------------------------------------------------
# Kolom "Jarak Kehamilan" di-encode jadi dummy/one-hot (pd.get_dummies,
# drop_first=True) saat training, sehingga muncul sebagai 2 kolom terpisah
# di feature_columns (mis. "Jarak_Kehamilan_Kategori_Hamil Pertama" dan
# "Jarak_Kehamilan_Kategori_>2 Tahun"), dengan satu kategori (alfabetis
# pertama) dijadikan baseline yang tidak dapat kolom sendiri.
JARAK_KEHAMILAN_OPTIONS = ["Hamil Pertama", "<2 Tahun", ">2 Tahun"]
JARAK_KEHAMILAN_PREFIX = "Jarak_Kehamilan_Kategori_"
JARAK_KEHAMILAN_BASELINE = sorted(JARAK_KEHAMILAN_OPTIONS)[0]  # "<2 Tahun"


def build_display_contrib_df(feature_columns, feature_shap_values, input_row: pd.Series):
    """
    Menggabungkan kolom dummy/one-hot kategorikal (mis. hasil pd.get_dummies
    pada Jarak_Kehamilan_Kategori) menjadi satu baris per variabel asli, agar
    tidak muncul dobel dan nilainya ditampilkan sebagai kategori aslinya
    (mis. "<2 Tahun"), bukan angka 0/1 mentah yang membingungkan.
    """
    raw_df = pd.DataFrame({"Fitur": feature_columns, "Kontribusi": feature_shap_values})

    def group_key(fitur):
        if fitur.startswith(JARAK_KEHAMILAN_PREFIX):
            return "Jarak_Kehamilan_Kategori"
        return fitur

    raw_df["_group"] = raw_df["Fitur"].apply(group_key)
    grouped = raw_df.groupby("_group", as_index=False)["Kontribusi"].sum()

    rows = []
    for _, g in grouped.iterrows():
        group_key_val = g["_group"]
        kontribusi = g["Kontribusi"]
        if group_key_val == "Jarak_Kehamilan_Kategori":
            nama_tampilan = "Jarak Kehamilan"
            dummy_cols = [c for c in feature_columns if c.startswith(JARAK_KEHAMILAN_PREFIX)]
            aktif = [
                c[len(JARAK_KEHAMILAN_PREFIX):]
                for c in dummy_cols
                if input_row.get(c, 0) == 1
            ]
            kategori_aktual = aktif[0] if aktif else JARAK_KEHAMILAN_BASELINE
            nilai_tampilan = f'"{kategori_aktual}"'
        else:
            nama_tampilan = group_key_val
            val = input_row.get(group_key_val)
            nilai_tampilan = f"{val:.2f}" if isinstance(val, (int, float, np.floating)) else str(val)
        rows.append({"Fitur": nama_tampilan, "Nilai": nilai_tampilan, "Kontribusi": kontribusi})

    display_df = pd.DataFrame(rows)
    display_df["_abs"] = display_df["Kontribusi"].abs()
    return display_df.sort_values("_abs", ascending=False)


def render_classification_report_table(rep: dict, class_order):
    """Ubah dict classification_report (output_dict=True) jadi dataframe rapi."""
    rep_rows = []
    for cls in class_order:
        if cls in rep:
            r = rep[cls]
            rep_rows.append({
                "Kelas": RISK_STYLE.get(cls, {}).get("label", cls),
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-Score": r["f1-score"],
                "Support": int(r["support"]),
            })
    for avg_key, avg_label in [("macro avg", "Macro Avg"), ("weighted avg", "Weighted Avg")]:
        if avg_key in rep:
            r = rep[avg_key]
            rep_rows.append({
                "Kelas": avg_label,
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-Score": r["f1-score"],
                "Support": int(r["support"]),
            })
    return pd.DataFrame(rep_rows).set_index("Kelas")


# ----------------------------------------------------------------------------
# TAMBAHAN: Penjelasan Medis Berbasis Kriteria KSPR
# ----------------------------------------------------------------------------
def kategori_bmi(bmi: float) -> str:
    """Sama persis dengan fungsi kategori_bmi() di notebook (Bagian 3.
    Feature Engineering), supaya konsisten dengan cara BMI dikategorikan
    saat rule-based labeling data training."""
    if bmi < 18.5:
        return "Kurus"
    elif bmi <= 25.0:
        return "Normal"
    elif bmi <= 27.0:
        return "Gemuk"
    else:
        return "Obesitas"


RISK_CATEGORY_EXPLANATION = {
    "Low Risk": {
        "kode": "KRR \u2014 Kehamilan Risiko Rendah",
        "penjelasan": (
            "Tidak ditemukan faktor risiko signifikan dari kriteria KSPR pada "
            "pemeriksaan ini. Disarankan tetap melakukan pemeriksaan ANC rutin "
            "sesuai jadwal (minimal 6x selama kehamilan) untuk memantau "
            "perkembangan kehamilan secara berkala."
        ),
    },
    "Mid Risk": {
        "kode": "KRT \u2014 Kehamilan Risiko Tinggi",
        "penjelasan": (
            "Terdapat satu atau lebih faktor risiko yang perlu diwaspadai. "
            "Disarankan pemeriksaan ANC lebih sering dan pemantauan lebih ketat "
            "terhadap faktor risiko yang terdeteksi. Pertimbangkan konsultasi "
            "dengan dokter atau fasilitas kesehatan dengan kemampuan PONED "
            "(Pelayanan Obstetri Neonatal Emergensi Dasar) untuk pemantauan lanjutan."
        ),
    },
    "High Risk": {
        "kode": "KRST \u2014 Kehamilan Risiko Sangat Tinggi",
        "penjelasan": (
            "Ditemukan kombinasi beberapa faktor risiko yang bermakna. Sangat "
            "disarankan segera dirujuk ke fasilitas kesehatan dengan dokter "
            "spesialis kebidanan (Sp.OG) untuk evaluasi dan penanganan lebih "
            "lanjut. Persalinan sebaiknya direncanakan di fasilitas kesehatan "
            "yang memiliki kemampuan penanganan komplikasi kehamilan/persalinan."
        ),
    },
}


def generate_medical_explanation(row: dict, kategori_bmi_pasien: str):
    """
    Mengecek nilai input pasien terhadap 8 kriteria risiko KSPR yang sama
    persis dipakai saat rule-based labeling di notebook (Tabel 3.3 skripsi),
    lalu mengembalikan list penjelasan singkat untuk tiap faktor yang terpicu.
    """
    penjelasan = []

    umur = row["Umur Ibu"]
    if umur <= 16:
        penjelasan.append({
            "faktor": "Usia Ibu (\u2264 16 tahun)",
            "penjelasan": (
                "Usia terlalu muda meningkatkan risiko komplikasi kehamilan "
                "karena organ reproduksi belum sepenuhnya matang secara fisiologis."
            ),
        })
    if umur >= 35:
        penjelasan.append({
            "faktor": "Usia Ibu (\u2265 35 tahun)",
            "penjelasan": (
                "Usia \u226535 tahun berkaitan dengan peningkatan risiko preeklampsia, "
                "diabetes gestasional, dan komplikasi persalinan."
            ),
        })

    if row.get("Jarak_Kehamilan_Kategori") == "<2 Tahun":
        penjelasan.append({
            "faktor": "Jarak Kehamilan (< 2 tahun)",
            "penjelasan": (
                "Jarak kehamilan yang terlalu dekat dapat mengurangi waktu pemulihan "
                "tubuh ibu, meningkatkan risiko anemia dan kelahiran prematur."
            ),
        })

    if row["Hamil ke"] >= 4:
        penjelasan.append({
            "faktor": "Hamil ke-\u22654 (Grande Multipara)",
            "penjelasan": (
                "Kehamilan ke-4 atau lebih berisiko lebih tinggi mengalami perdarahan "
                "pasca-persalinan dan kelainan letak janin."
            ),
        })

    if row["TB"] <= 145:
        penjelasan.append({
            "faktor": "Tinggi Badan \u2264 145 cm",
            "penjelasan": (
                "Tinggi badan ibu yang pendek berkaitan dengan risiko panggul sempit, "
                "yang dapat menyulitkan proses persalinan normal."
            ),
        })

    if row["HB"] < 11:
        penjelasan.append({
            "faktor": "HB < 11 g/dL (Anemia)",
            "penjelasan": (
                "Kadar hemoglobin rendah menandakan anemia, yang dapat menyebabkan "
                "kelelahan, risiko perdarahan, dan gangguan pertumbuhan janin."
            ),
        })

    if row["Sistolik"] >= 140 or row["Diastolik"] >= 90:
        penjelasan.append({
            "faktor": "Tekanan Darah Tinggi (Sistolik \u2265140 / Diastolik \u226590)",
            "penjelasan": (
                "Tekanan darah tinggi pada kehamilan merupakan tanda awal potensi "
                "preeklampsia, kondisi yang perlu dipantau ketat oleh tenaga kesehatan."
            ),
        })

    if kategori_bmi_pasien in ["Gemuk", "Obesitas"]:
        penjelasan.append({
            "faktor": f"BMI \u2014 Kategori {kategori_bmi_pasien}",
            "penjelasan": (
                "Status gizi lebih (BMI tinggi) berhubungan dengan peningkatan risiko "
                "preeklampsia, diabetes gestasional, dan persalinan dengan tindakan."
            ),
        })

    return penjelasan


def render_medical_explanation_html(penjelasan: list, kategori_risiko: str) -> str:
    """Ubah hasil generate_medical_explanation() + kategori risiko keseluruhan
    jadi HTML untuk st.markdown(). kategori_risiko diambil dari label mayoritas
    hasil voting ketiga model (lihat pemanggilan di bagian predict_clicked)."""
    cat_info = RISK_CATEGORY_EXPLANATION.get(kategori_risiko)
    cat_color = RISK_STYLE.get(kategori_risiko, {}).get("color", "#4c8bf5")
    cat_label = RISK_STYLE.get(kategori_risiko, {}).get("label", kategori_risiko)

    summary_html = ""
    if cat_info is not None:
        summary_html = (
            f'<div style="margin-bottom:14px;">'
            f'<div style="color:{cat_color}; font-weight:700; font-size:1.05rem; margin-bottom:2px;">'
            f'{cat_label} ({cat_info["kode"]})</div>'
            f'<div style="font-size:0.9rem; line-height:1.5;">{cat_info["penjelasan"]}</div>'
            f'</div>'
            f'<div class="contrib-divider"></div>'
        )

    if not penjelasan:
        items_html = (
            '<div class="contrib-line">\u2705 Tidak ada faktor risiko spesifik yang '
            "terdeteksi dari kriteria KSPR pada data yang diinput.</div>"
        )
    else:
        items_html = "".join(
            f'<div class="contrib-line">\u2022 <b>{p["faktor"]}</b>: {p["penjelasan"]}</div>'
            for p in penjelasan
        )

    disclaimer = (
        '<div style="margin-top:12px; font-size:0.8rem; color:#9aa0a8;">'
        "\u26A0\uFE0F Penjelasan ini bersifat edukatif berdasarkan kriteria skrining KSPR "
        "(Kartu Skor Poedji Rochjati), <b>bukan diagnosis medis</b>. Untuk penanganan "
        "lebih lanjut, silakan konsultasikan dengan bidan atau dokter kandungan."
        "</div>"
    )

    return (
        '<div class="result-box">'
        '<div class="contrib-heading">\U0001FA7A Ringkasan & Faktor Risiko Klinis</div>'
        f"{summary_html}"
        f"{items_html}"
        f"{disclaimer}"
        "</div>"
    )


# ----------------------------------------------------------------------------
# Sidebar — navigasi antar halaman
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### \U0001F4C1 Pilih Halaman")
    page = st.selectbox(
        "Halaman",
        ["\U0001F50D Klasifikasi", "\u2139\uFE0F Tentang Aplikasi"],
        label_visibility="collapsed",
    )

# ----------------------------------------------------------------------------
# Halaman "Tentang Aplikasi"
# ----------------------------------------------------------------------------
if page == "\u2139\uFE0F Tentang Aplikasi":
    st.markdown("## \u2139\uFE0F Tentang Aplikasi")

    left_ab, mid_ab, right_ab = st.columns([1, 3, 1])
    with mid_ab:
        with st.container(border=True):
            st.markdown("#### \U0001F9E0 Model yang Digunakan")
            st.markdown(
                """
                - **Logistic Regression, Random Forest, dan SVM** (3 model dibandingkan sekaligus)
                - Dilatih menggunakan data pemeriksaan ANC (*Antenatal Care*) ibu hamil
                  dari TPMB Daratullailah
                - Label risiko pada data training dihitung dengan **skor risiko
                  berbasis aturan (rule-based)**, lalu dipelajari oleh model machine
                  learning agar bisa mengklasifikasikan data baru
                """
            )

            st.markdown("#### \U0001F4DD Input yang Dibutuhkan")
            st.markdown(
                """
                - **Umur Ibu** (tahun)
                - **Usia Kehamilan** (minggu)
                - **Hamil ke-** (jumlah kehamilan)
                - **Jarak Kehamilan** (Hamil Pertama / <2 Tahun / >2 Tahun)
                - **Berat Badan** & **Tinggi Badan** (dipakai menghitung BMI)
                - **HB** / Hemoglobin (g/dL)
                - **Tekanan Darah Sistolik & Diastolik**
                """
            )

            st.markdown("#### \U0001F4CA Output")
            st.markdown(
                """
                - Klasifikasi **kategori risiko kehamilan**: Risiko Rendah / Sedang / Tinggi
                - Perbandingan hasil klasifikasi dari **3 model** sekaligus dalam satu tabel,
                  lengkap dengan probabilitas tiap kategori
                - Peringatan otomatis bila ketiga model **tidak sepakat** pada satu kasus
                - Penjelasan medis singkat berbasis kriteria KSPR untuk tiap faktor
                  risiko yang terdeteksi pada data pasien
                - Evaluasi tiap model: Training/Test/CV Accuracy, Selisih Train-Test,
                  Confusion Matrix, Classification Report, Feature Importance, dan Learning Curve
                - EDA singkat: distribusi kelas target & korelasi antar fitur numerik
                """
            )

            

            st.markdown("---")
            st.markdown(
                """
                **Developed by** Muhamad Ikhsan Alfhidiansyah
                Fakultas Teknologi Industri, Jurusan Informatika
                Universitas Gunadarma

                \U0001F4E7 [alfhinikhsan21@gmail.com]

                
                """
            )

    st.stop()

# ----------------------------------------------------------------------------
# Judul & deskripsi
# ----------------------------------------------------------------------------
st.markdown("## \U0001FA7A Klasifikasi Risiko Kehamilan")
st.markdown(
    "Bandingkan performa **Logistic Regression, Random Forest, dan SVM** dalam "
    "mengklasifikasikan tingkat risiko kehamilan berdasarkan data pemeriksaan ANC."
)

# ----------------------------------------------------------------------------
# 1. Input Data Pasien
# ----------------------------------------------------------------------------
st.markdown('<h3 class="section-header">\U0001F4C4 1. Input Data Pasien</h3>', unsafe_allow_html=True)

left_in, mid_in, right_in = st.columns([1, 3, 1])
with mid_in:
    st.info("Masukkan data kesehatan ibu hamil untuk mendapatkan klasifikasi tingkat risiko.")

    with st.container(border=True):
        with st.form("form_input_pasien"):
            c1, c2 = st.columns(2)
            with c1:
                umur_ibu = st.number_input("Umur Ibu (tahun)", min_value=10, max_value=60, value=28)
                hamil_ke = st.number_input("Hamil ke-", min_value=1, max_value=15, value=1)
                bb = st.number_input("Berat Badan (kg)", min_value=30.0, max_value=150.0, value=60.0, step=0.5)
                hb = st.number_input("Hemoglobin / HB (g/dL)", min_value=5.0, max_value=18.0, value=12.0, step=0.1)
                sistolik = st.number_input("Tekanan Darah Sistolik", min_value=70, max_value=220, value=110)
            with c2:
                usia_kehamilan = st.number_input("Usia Kehamilan (minggu)", min_value=1, max_value=42, value=20)
                jarak_kehamilan = st.selectbox(
                    "Jarak Kehamilan", ["Hamil Pertama", "<2 Tahun", ">2 Tahun"]
                )
                tb = st.number_input("Tinggi Badan (cm)", min_value=120.0, max_value=200.0, value=158.0, step=0.5)
                diastolik = st.number_input("Tekanan Darah Diastolik", min_value=40, max_value=140, value=70)

            predict_clicked = st.form_submit_button(
                "\U0001F50D Klasifikasi Sekarang", type="primary", use_container_width=True
            )

# ----------------------------------------------------------------------------
# 2. Hasil Klasifikasi
# ----------------------------------------------------------------------------
if predict_clicked:
    bmi = bb / ((tb / 100) ** 2)

    row = {
        "Umur Ibu": umur_ibu,
        "Usia_Kehamilan_Minggu": usia_kehamilan,
        "Hamil ke": hamil_ke,
        "HB": hb,
        "Sistolik": sistolik,
        "Diastolik": diastolik,
        "BMI": bmi,
        "Jarak_Kehamilan_Kategori": jarak_kehamilan,
        # kolom di bawah ini tidak dipakai model (sudah diringkas jadi BMI),
        # tapi tetap disimpan di row supaya bisa dipakai penjelasan medis
        "TB": tb,
        "BB": bb,
    }
    input_df = pd.DataFrame([row])
    input_df = pd.get_dummies(input_df, columns=["Jarak_Kehamilan_Kategori"])
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    predictions = {}
    for name in MODEL_ORDER:
        if name not in models:
            continue
        model = models[name]
        proba = model.predict_proba(input_df)[0]
        pred_idx = proba.argmax()
        pred_label = label_encoder.classes_[pred_idx]
        class_proba = dict(zip(label_encoder.classes_, proba))
        predictions[name] = {"label": pred_label, "proba": class_proba}

    st.markdown('<h3 class="section-header">\U0001F4A1 2. Hasil Klasifikasi & Penjelasan Model</h3>', unsafe_allow_html=True)
    st.caption("Perbandingan hasil klasifikasi dari 3 model, lengkap dengan kontribusi fitur di balik tiap keputusan.")

    result_cols = st.columns(len(MODEL_ORDER))
    for col, name in zip(result_cols, MODEL_ORDER):
        if name not in predictions:
            continue
        with col:
            pred_label = predictions[name]["label"]
            color = RISK_STYLE[pred_label]["color"]
            label_text = RISK_STYLE[pred_label]["label"]

            # Urutkan probabilitas dari terbesar ke terkecil (spt screenshot referensi)
            proba_sorted = sorted(
                predictions[name]["proba"].items(), key=lambda kv: kv[1], reverse=True
            )
            prob_rows_html = ""
            for cls, p in proba_sorted:
                c = RISK_STYLE[cls]["color"]
                lbl = RISK_STYLE[cls]["label"]
                prob_rows_html += (
                    f'<div class="prob-row">'
                    f'<div class="prob-label"><span style="color:{c};">\u25CF</span> '
                    f'<b style="color:{c};">{lbl}</b>: {p*100:.2f}%</div>'
                    f'<div class="prob-track"><div class="prob-fill" '
                    f'style="width:{p*100:.2f}%; background-color:{c};"></div></div>'
                    f'</div>'
                )

            # ----- Kontribusi fitur (SHAP), dihitung dulu sebelum dirender jadi HTML -----
            contrib_html = ""
            if not SHAP_AVAILABLE:
                contrib_html = (
                    '<div class="contrib-line">\u26A0\uFE0F Library <code>shap</code> belum '
                    "terinstall \u2014 kontribusi fitur tidak bisa ditampilkan.</div>"
                )
            elif shap_background_df is None:
                contrib_html = (
                    '<div class="contrib-line">\u26A0\uFE0F <code>shap_background.pkl</code> belum '
                    "ditemukan \u2014 kontribusi fitur tidak bisa ditampilkan.</div>"
                )
            else:
                try:
                    with st.spinner(f"Menghitung kontribusi fitur ({name})..."):
                        explainer = get_shap_explainer(name)
                        explanation = explainer(input_df[feature_columns].astype(float))
                        class_idx = list(label_encoder.classes_).index(pred_label)
                        values = explanation.values[0]
                        feature_shap = values[:, class_idx] if values.ndim == 2 else values

                    contrib_df = build_display_contrib_df(
                        feature_columns, feature_shap, input_df[feature_columns].iloc[0]
                    )
                    contrib_df = contrib_df.head(6)

                    for _, r in contrib_df.iterrows():
                        arah = "mendukung" if r["Kontribusi"] > 0 else "menekan dari"
                        contrib_html += (
                            f'<div class="contrib-line">\u2022 <b>{r["Fitur"]}</b> = {r["Nilai"]} '
                            f'\u2192 {arah} <b style="color:{color};">{label_text}</b> '
                            f'(kekuatan: {r["_abs"]:.3f})</div>'
                        )
                except Exception as e:
                    contrib_html = f'<div class="contrib-line">\u26A0\uFE0F Gagal menghitung SHAP: {e}</div>'

            card_html = (
                f'<div class="model-card" style="border:2px solid {color}; background-color:{color}18;">'
                f'<div class="model-card-title" style="color:{color};">\U0001FA7A {label_text}</div>'
                f'<div class="model-card-sub">Model: {name}</div>'
                f'<div style="font-weight:600; margin-bottom:8px; font-size:0.9rem;">Probabilitas Prediksi:</div>'
                f'{prob_rows_html}'
                f'<div class="contrib-divider"></div>'
                f'<div class="contrib-heading">\U0001F50D Kontribusi Fitur (terkuat \u2192 terlemah)</div>'
                f'{contrib_html}'
                f'</div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

    unique_labels = {r["label"] for r in predictions.values()}
    if len(unique_labels) > 1:
        detail = ", ".join(f"{name}: <b>{RISK_STYLE[r['label']]['label']}</b>" for name, r in predictions.items())
        box_html = textwrap.dedent(f"""\
            <div class="warning-box">\u26A0\uFE0F Model tidak sepakat &mdash; {detail}.
            Pertimbangkan konsultasi lebih lanjut.</div>
        """).strip()
    else:
        box_html = textwrap.dedent("""\
            <div class="ok-box">\u2705 Semua model sepakat pada hasil klasifikasi yang sama.</div>
        """).strip()
    st.markdown(box_html, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # TAMBAHAN: Penjelasan Medis (berdasarkan kriteria KSPR)
    # ------------------------------------------------------------------
    st.markdown(
        '<h3 class="section-header">\U0001FA7A Penjelasan Medis</h3>',
        unsafe_allow_html=True,
    )
    kategori_bmi_pasien = kategori_bmi(bmi)
    penjelasan_medis = generate_medical_explanation(row, kategori_bmi_pasien)

    # Kategori risiko yang ditampilkan di ringkasan = label mayoritas (voting)
    # dari ketiga model. Kalau seri (masing-masing model beda label), ambil
    # label dengan tingkat risiko tertinggi demi prinsip kehati-hatian medis.
    RISK_SEVERITY = {"Low Risk": 0, "Mid Risk": 1, "High Risk": 2}
    label_counts = Counter(r["label"] for r in predictions.values())
    max_count = max(label_counts.values())
    tied_labels = [lbl for lbl, cnt in label_counts.items() if cnt == max_count]
    kategori_risiko_final = max(tied_labels, key=lambda lbl: RISK_SEVERITY[lbl])

    st.markdown(
        render_medical_explanation_html(penjelasan_medis, kategori_risiko_final),
        unsafe_allow_html=True,
    )

else:
    st.info("Isi data pemeriksaan ibu di form di atas, lalu klik **Klasifikasi Sekarang**.")


# ----------------------------------------------------------------------------
# 4. Evaluasi Model — tab per model + Perbandingan + Feature Importance + Learning Curve
# ----------------------------------------------------------------------------
st.markdown('<h3 class="section-header">\u2699\uFE0F 3. Evaluasi Model</h3>', unsafe_allow_html=True)


tab_names = MODEL_ORDER + [
    "Perbandingan",
    "Feature Importance",
    "Learning Curve",
]
tabs = st.tabs(tab_names)

for tab, name in zip(tabs[:len(MODEL_ORDER)], MODEL_ORDER):
    with tab:
        col_perf, col_gap = st.columns([2, 3])

        with col_perf:
            st.markdown("**\U0001F4CB Performa Model**")
            if train_test_summary_df is not None and name in train_test_summary_df["Model"].values:
                row = train_test_summary_df.set_index("Model").loc[name]
                train_acc = row.get("Train Accuracy")
                test_acc = row.get("Test Accuracy")
                cv_mean = row.get("CV Mean Accuracy")
                selisih_train_test = (
                    abs(train_acc - test_acc) if pd.notna(train_acc) and pd.notna(test_acc) else None
                )
                
                selisih_test_cv = (
                    abs(test_acc - cv_mean) if pd.notna(test_acc) and pd.notna(cv_mean) else None
                )
                perf_df = pd.DataFrame(
                    {
                        "Split": ["Training", "Test", "CV Mean (5-Fold \u00D7 3 Repeat)", "Selisih Train-Test"],
                        f"{name} (%)": [
                            f"{train_acc * 100:.2f}" if pd.notna(train_acc) else "-",
                            f"{test_acc * 100:.2f}" if pd.notna(test_acc) else "-",
                            f"{cv_mean * 100:.2f}" if pd.notna(cv_mean) else "-",
                            f"{selisih_train_test * 100:.2f}" if pd.notna(selisih_train_test) else "-",
                        ],
                    }
                ).set_index("Split")
                st.dataframe(perf_df, use_container_width=True)

                if pd.notna(selisih_test_cv):
                    if selisih_test_cv < 0.10:
                        st.markdown(
                            f'<div class="ok-box">\u2705 Generalisasi wajar &mdash; selisih Test vs CV Mean '
                            f'{selisih_test_cv*100:.2f}% (< 10%), performa test set konsisten dengan estimasi CV.</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="warning-box">\u26A0\uFE0F Selisih Test vs CV Mean {selisih_test_cv*100:.2f}% '
                            f'(\u2265 10%) &mdash; performa di test set cukup jauh dari estimasi CV. Bisa jadi test set '
                            f'ini kebetulan "mudah/sulit", terutama karena kelas High Risk sampelnya sangat sedikit '
                            f'(\u22484 di test set). Jadikan CV Mean sebagai acuan utama, bukan angka test-set tunggal.</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info(
                    "train_test_summary.csv belum ditemukan. Jalankan ulang cell export terbaru di notebook "
                    "Bab 9 untuk menghasilkan rincian Training/Test/CV Accuracy per model."
                )
                test_row = TEST_METRICS.set_index("Model").loc[name] if name in TEST_METRICS["Model"].values else None
                if test_row is not None:
                    st.metric("Test Accuracy (dari results_df)", f"{test_row['Accuracy']*100:.2f}%")

        with col_gap:
            st.markdown("**\U0001F9EE Confusion Matrix & Classification Report**")
            cm_col, report_col = st.columns([1, 1])
            with cm_col:
                if name in CONFUSION_MATRICES:
                    fig = plot_confusion_matrix(CONFUSION_MATRICES[name], name)
                    st.pyplot(fig, use_container_width=True)
                if not CM_IS_REAL_DATA:
                    st.caption("\u26A0\uFE0F Angka perkiraan (confusion_matrices.pkl belum ditemukan).")
            with report_col:
                if classification_reports is not None and name in classification_reports:
                    rep = classification_reports[name]
                    rep_df = render_classification_report_table(rep, CLASS_ORDER)
                    st.dataframe(
                        rep_df.style.format({"Precision": "{:.4f}", "Recall": "{:.4f}", "F1-Score": "{:.4f}"}),
                        use_container_width=True,
                    )
                    acc_col1, acc_col2 = st.columns(2)
                    with acc_col1:
                        st.metric("Accuracy (Test)", f"{rep.get('accuracy', 0)*100:.2f}%")
                    with acc_col2:
                        st.metric("F1-Score (Weighted)", f"{rep.get('weighted avg', {}).get('f1-score', 0)*100:.2f}%")
                else:
                    st.info(
                        "classification_reports.pkl belum ditemukan. Jalankan ulang cell export terbaru "
                        "di notebook agar rincian precision/recall/f1 per kelas bisa ditampilkan."
                    )
                    if name in TEST_METRICS["Model"].values:
                        test_row = TEST_METRICS.set_index("Model").loc[name]
                        st.metric("Accuracy (Test, macro)", f"{test_row['Accuracy']*100:.2f}%")
                        st.metric("F1-Score (Test, macro)", f"{test_row['F1-Score']*100:.2f}%")

with tabs[len(MODEL_ORDER)]:
    st.markdown("**\U0001F4CA Perbandingan Performa 3 Model (Test Set)**")
    metrics_display = TEST_METRICS.set_index("Model")
    st.dataframe(metrics_display.style.format("{:.2%}"), use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    fig.patch.set_facecolor("#151a22")
    ax.set_facecolor("#151a22")
    metric_cols = [c for c in metrics_display.columns]
    x = np.arange(len(metric_cols))
    width = 0.25
    colors = ["#4c8bf5", "#21c95e", "#f5a623"]
    for i, name in enumerate(MODEL_ORDER):
        if name not in metrics_display.index:
            continue
        vals = metrics_display.loc[name, metric_cols].values.astype(float)
        ax.bar(x + (i - 1) * width, vals, width, label=name, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(metric_cols, color="#e6e6e6", fontsize=9)
    ax.set_ylim(0, 1)
    ax.tick_params(colors="#e6e6e6", labelsize=9)
    ax.legend(facecolor="#151a22", edgecolor="#2a2f3a", labelcolor="#e6e6e6", fontsize=8)
    ax.set_title("Perbandingan Performa 3 Model", color="#e6e6e6", fontsize=11, pad=10)
    for spine in ax.spines.values():
        spine.set_color("#2a2f3a")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

    if results_df_real is None:
        st.caption("\u26A0\uFE0F Menampilkan angka dari data internal (results_df.csv belum ditemukan di folder aplikasi).")

with tabs[len(MODEL_ORDER) + 1]:
    st.markdown("**\u2728 Feature Importance (Random Forest)**")
    if feature_importance_df is not None:
        fi_series = feature_importance_df.iloc[:, 0].sort_values(ascending=False)
        fig = plot_bar_dark(
            fi_series.index.tolist(),
            fi_series.values.tolist(),
            "Feature Importance \u2014 Random Forest",
            "Importance Score",
            color="#8b5cf6",
        )
        st.pyplot(fig, use_container_width=True)
        st.dataframe(fi_series.to_frame("Importance"), use_container_width=True)
    else:
        st.info("feature_importance.csv belum ditemukan di folder aplikasi.")

# ----- Tab tambahan: Learning Curve -----
with tabs[len(MODEL_ORDER) + 2]:
    st.markdown("**\U0001F4C8 Learning Curve (Training vs Validation F1-macro)**")
    if learning_curve_data is not None:
        lc_tabs = st.tabs(MODEL_ORDER)
        for lc_tab, name in zip(lc_tabs, MODEL_ORDER):
            with lc_tab:
                if name in learning_curve_data:
                    fig = plot_learning_curve(learning_curve_data[name], name)
                    st.pyplot(fig, use_container_width=True)
                else:
                    st.info(f"Data learning curve untuk {name} belum ditemukan.")
    else:
        st.info(
            "learning_curve_data.pkl belum ditemukan. Jalankan ulang cell Learning Curve (Bagian 8) "
            "di notebook, lalu jalankan cell export terbaru (Bagian 9) agar file ini ikut ke-zip, "
            "lalu taruh satu folder dengan app.py ini."
        )

# ----------------------------------------------------------------------------
# EDA singkat: Distribusi Kelas Target & Korelasi Antar Fitur Numerik
# ----------------------------------------------------------------------------
with st.expander("\U0001F4CA Lihat Distribusi Kelas Target"):
    if class_distribution_df is not None:
        dist_series = class_distribution_df.iloc[:, 0]
        order = [c for c in ["Low Risk", "Mid Risk", "High Risk"] if c in dist_series.index]
        dist_series = dist_series.reindex(order)
        fig = plot_bar_dark(
            dist_series.index.tolist(),
            dist_series.values.tolist(),
            "Distribusi Kategori Risiko (Rule-Based Labeling)",
            "Jumlah Data",
            color="#21c95e",
            horizontal=False,
        )
        st.pyplot(fig, use_container_width=True)
        st.dataframe(dist_series.to_frame("Jumlah"), use_container_width=True)
    else:
        st.info(
            "class_distribution.csv belum ditemukan. Jalankan ulang cell export terbaru di notebook "
            "Bab 9 agar distribusi kelas target bisa ditampilkan dari data asli."
        )

with st.expander("\U0001F517 Lihat Korelasi Antar Fitur Numerik"):
    if feature_correlation_df is not None:
        fig = plot_correlation_heatmap(feature_correlation_df)
        st.pyplot(fig, use_container_width=True)
    else:
        st.info(
            "feature_correlation.csv belum ditemukan. Jalankan ulang cell export terbaru di notebook "
            "Bab 9 agar korelasi antar fitur numerik bisa ditampilkan dari data asli."
        )
