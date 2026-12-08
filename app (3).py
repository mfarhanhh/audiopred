"""
Dashboard Streamlit - Perbandingan Kinerja Algoritma Machine Learning dalam
Klasifikasi Suara Lingkungan Menggunakan Ekstraksi Fitur MFCC dan Fitur Spektral
(UrbanSound8K, 8.732 audio, 10 kelas, 10 fold resmi).

Dashboard hanya MEMBACA file hasil yang dihasilkan notebook
(Kelompok14_TugasWeek13.ipynb, folder `hasil`). Tidak ada proses training ulang
dan tidak ada data buatan.

Cara menjalankan:
    streamlit run app.py

Lokasi file hasil (dicari berurutan):
    1. Path yang diisi pada sidebar -> "Sumber data"
    2. Variabel lingkungan DASHBOARD_DATA_DIR
    3. ./hasil   4. ./data   5. folder yang sama dengan app.py
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
# 1. KONSTANTA PENELITIAN (sama dengan konfigurasi di notebook)
# =============================================================================
KODE_SKENARIO = ["E1", "E2", "E3", "E4"]
KODE_MODEL = ["KNN", "SVM", "RF"]
KONDISI_URUT = [f"{s}-{m}" for s in KODE_SKENARIO for m in KODE_MODEL]

MODEL_LABEL = {"KNN": "K-Nearest Neighbor", "SVM": "Support Vector Machine", "RF": "Random Forest"}
SKENARIO_LABEL = {
    "E1": "E1: MFCC",
    "E2": "E2: MFCC + ZCR",
    "E3": "E3: MFCC + ZCR + RMS",
    "E4": "E4: MFCC + ZCR + RMS + Spectral (Centroid, Bandwidth, Rolloff)",
}
SKENARIO_PENDEK = {"E1": "E1: MFCC", "E2": "E2: +ZCR", "E3": "E3: +ZCR+RMS", "E4": "E4: +ZCR+RMS+Spektral"}
JUMLAH_FITUR = {"E1": 80, "E2": 82, "E3": 84, "E4": 90}

CLASS_NAMES = {
    0: "Air Conditioner", 1: "Car Horn", 2: "Children Playing", 3: "Dog Bark", 4: "Drilling",
    5: "Engine Idling", 6: "Gun Shot", 7: "Jackhammer", 8: "Siren", 9: "Street Music",
}
CLASS_IDS = list(CLASS_NAMES.keys())
CLASS_LABELS = [CLASS_NAMES[i] for i in CLASS_IDS]

METRIK = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
METRIK_LABEL = {
    "accuracy": "Accuracy", "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)",
    "f1_macro": "Macro F1", "f1_weighted": "Weighted F1",
}
KOND_NOISE = ["Asli", "20 dB", "10 dB", "0 dB"]

# Konfigurasi model: nilai literal MODEL_CONFIG di Cell 1.3 notebook
# (dipakai hanya jika bagian8_konfigurasi_model.json tidak tersedia).
MODEL_CONFIG_NOTEBOOK = {
    "KNN": {"n_neighbors": 5, "weights": "distance", "metric": "minkowski", "p": 2},
    "SVM": {"kernel": "rbf", "C": 10, "gamma": "scale", "class_weight": "balanced"},
    "RF": {"n_estimators": 300, "max_features": "sqrt", "random_state": 42, "n_jobs": -1,
           "class_weight": "balanced_subsample"},
}
PIPELINE_TEXT = {
    "KNN": "StandardScaler → KNeighborsClassifier",
    "SVM": "StandardScaler → SVC",
    "RF": "RandomForestClassifier",
}

APP_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(tempfile.gettempdir()) / "dashboard_hasil_upload"  # tujuan file yang diunggah lewat aplikasi
ALLOWED_EXT = {".csv", ".json", ".npz", ".joblib"}

# Nama file hasil notebook
F_RINGKAS = "bagian9_hasil_12_eksperimen.csv"
F_FOLD = "bagian9_metrik_per_fold.csv"
F_EFEK = "bagian9_pengaruh_fitur.csv"
F_TERBAIK = "bagian9_model_terbaik.json"
F_CM_NPZ = "bagian9_confusion_matrix_oof.npz"
F_OOF = "bagian8_prediksi_oof.csv"
F_KONFIG = "bagian8_konfigurasi_model.json"
F_DIST_KELAS = "distribusi_kelas.csv"
F_DIST_FOLD = "distribusi_fold.csv"
F_DIST_SAL = "distribusi_salience.csv"
F_FITUR = "fitur_urbansound8k.csv"
F_KEL_FITUR = "bagian5_kelompok_fitur.json"
F_RATA_FITUR = "bagian5_rata_fitur_per_kelas.csv"
F_SAL_KONDISI = "bagian11A_salience_12_kondisi.csv"
F_SAL_KELAS = "bagian11A_salience_per_kategori.csv"
F_PASANGAN = "bagian11C_pasangan_kelas.csv"
F_SENS = "bagian11D_sensitivitas_fsid.csv"
F_FSID = "bagian7_fsid_lintas_fold.csv"
F_FOLD_SPLIT = "bagian7_ringkasan_fold.csv"
F_NOISE_FOLD = "bagian11B_metrik_per_fold.csv"
F_NOISE_DROP = "bagian11B_penurunan_vs_asli.csv"
F_NOISE_RECALL = "bagian11B_recall_per_kelas.csv"
F_NOISE_DIST = "bagian11B_distribusi_prediksi.csv"

# Palet warna: navy, soft blue, teal + aksen amber/coral
NAVY, DEEP, SOFT = "#0B2545", "#13315C", "#8DA9C4"
TEAL, AMBER, CORAL = "#1B998B", "#E9A23B", "#D9534F"
BG, BORDER, MUTED = "#F4F7FA", "#DCE4EC", "#5C6B7A"
MODEL_COLOR = {"KNN": "#7FA6D9", "SVM": TEAL, "RF": NAVY}
SKENARIO_COLOR = {"E1": "#9DB4CE", "E2": "#5B8DB8", "E3": TEAL, "E4": NAVY}
NOISE_COLOR = {"Asli": NAVY, "20 dB": "#5B8DB8", "10 dB": TEAL, "0 dB": AMBER}
HEAT_SCALE = [[0, "#F4F8FB"], [0.5, "#A9CCE3"], [1, "#2E9C8F"]]
DIV_SCALE = [[0, CORAL], [0.5, "#F4F8FB"], [1, TEAL]]


# =============================================================================
# 2. PEMUATAN DATA (hanya membaca file hasil notebook)
# =============================================================================
class DataError(Exception):
    """File hasil belum tersedia atau struktur kolom tidak sesuai notebook."""


def find_data_dir(user_path: str) -> Path:
    if user_path.strip():  # path yang diisi pengguna dipakai apa adanya (tanpa fallback diam-diam)
        return Path(user_path.strip()).expanduser()
    kandidat = []
    if os.environ.get("DASHBOARD_DATA_DIR"):
        kandidat.append(Path(os.environ["DASHBOARD_DATA_DIR"]).expanduser())
    app_dir = Path(__file__).resolve().parent
    kandidat += [app_dir / "hasil", app_dir / "data", app_dir, Path.cwd() / "hasil", Path.cwd(), UPLOAD_DIR]
    for k in kandidat:
        if (k / F_RINGKAS).exists():
            return k
    return kandidat[0]


@st.cache_data(show_spinner=False)
def _read_csv(path: str, mtime: float, **kw) -> pd.DataFrame:
    return pd.read_csv(path, **kw)


@st.cache_data(show_spinner=False)
def _read_json(path: str, mtime: float) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _read_npz(path: str, mtime: float) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in d.files}


def simpan_unggahan(files) -> tuple[list, list]:
    """Simpan file unggahan (ZIP diekstrak, folder diratakan) ke UPLOAD_DIR. Hanya .csv/.json/.npz/.joblib."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    tersimpan, dilewati = [], []

    def tulis(nama: str, data: bytes):
        nama = Path(nama.replace("\\", "/")).name  # buang path folder (mencegah zip-slip)
        if not nama or nama.startswith(".") or Path(nama).suffix.lower() not in ALLOWED_EXT:
            dilewati.append(nama or "(tanpa nama)")
            return
        (UPLOAD_DIR / nama).write_bytes(data)
        tersimpan.append(nama)

    for f in files:
        if f.name.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                    total = 0
                    for info in z.infolist():
                        if info.is_dir():
                            continue
                        total += info.file_size
                        if info.file_size > 300 * 1024 ** 2 or total > 800 * 1024 ** 2:
                            raise ValueError("isi ZIP terlalu besar")
                        tulis(info.filename, z.read(info))
            except Exception as e:
                dilewati.append(f"{f.name} (ZIP tidak valid: {e})")
        else:
            tulis(f.name, f.getvalue())
    return tersimpan, dilewati


def upload_widget(key: str):
    files = st.file_uploader("Unggah hasil notebook (satu ZIP, atau pilih banyak file sekaligus)",
                             type=["zip", "csv", "json", "npz", "joblib"], accept_multiple_files=True, key=key,
                             help="Isi folder `hasil` dari Kaggle: CSV/JSON/NPZ, ditambah model_E3_SVM.joblib, model_E3_RF.joblib, model_meta.json.")
    if files:
        sig = tuple((f.name, f.size) for f in files)
        if st.session_state.get("_up_sig") != sig:
            ok, skip = simpan_unggahan(files)
            st.session_state["_up_sig"] = sig
            st.session_state["_up_msg"] = (len(ok), skip)
            st.rerun()
    msg = st.session_state.get("_up_msg")
    if msg:
        st.caption(f"{msg[0]} file tersimpan." + (f" Dilewati: {', '.join(msg[1][:6])}." if msg[1] else ""))


def has(d: Path, name: str) -> bool:
    return (d / name).exists()


def load_csv(d: Path, name: str, required=(), **kw) -> pd.DataFrame:
    p = d / name
    if not p.exists():
        raise DataError(f"File `{name}` tidak ditemukan di `{d}`.")
    try:
        df = _read_csv(str(p), p.stat().st_mtime, **kw).copy()
    except Exception as e:  # file rusak / format tidak terbaca
        raise DataError(f"File `{name}` tidak dapat dibaca: {e}") from e
    hilang = [c for c in required if c not in df.columns]
    if hilang:
        raise DataError(f"Kolom {hilang} tidak ditemukan pada `{name}`. Kolom tersedia: {list(df.columns)}")
    return df


def load_json(d: Path, name: str) -> dict:
    p = d / name
    if not p.exists():
        raise DataError(f"File `{name}` tidak ditemukan di `{d}`.")
    try:
        return _read_json(str(p), p.stat().st_mtime)
    except Exception as e:
        raise DataError(f"File `{name}` tidak dapat dibaca: {e}") from e


def optional(fn, *a, **kw):
    """Jalankan loader; kembalikan None jika file tidak ada / tidak sesuai."""
    try:
        return fn(*a, **kw)
    except DataError:
        return None


def norm_name(s: str) -> str:
    return str(s).lower().replace("_", "").replace(" ", "")


_NAME_TO_LABEL = {norm_name(v): v for v in CLASS_NAMES.values()}


def nice_class(s: str) -> str:
    """'dog_bark' (CSV) -> 'Dog Bark' (konfigurasi notebook)."""
    return _NAME_TO_LABEL.get(norm_name(s), str(s))


def load_ringkas(d: Path) -> pd.DataFrame:
    req = ["kondisi", "skenario", "model"]
    for k in METRIK + ["t_latih", "t_prediksi", "t_total"]:
        req += [f"{k}_mean", f"{k}_std"]
    df = load_csv(d, F_RINGKAS, req)
    df["_o"] = df["kondisi"].map({k: i for i, k in enumerate(KONDISI_URUT)})
    return df.sort_values("_o").drop(columns="_o").reset_index(drop=True)


def load_fold(d: Path) -> pd.DataFrame:
    df = load_csv(d, F_FOLD, ["skenario", "model", "fold", "n_uji"] + METRIK + ["t_latih", "t_prediksi", "t_total"])
    df["kondisi"] = df["skenario"] + "-" + df["model"]
    return df


def load_cms(d: Path) -> dict:
    """Confusion matrix OOF 12 kondisi {'E3-SVM': array 10x10}. Utama: npz; cadangan: prediksi OOF."""
    p = d / F_CM_NPZ
    if p.exists():
        try:
            raw = _read_npz(str(p), p.stat().st_mtime)
            cms = {k.replace("_", "-"): np.asarray(v, dtype=int) for k, v in raw.items()}
            if cms and all(v.shape == (10, 10) for v in cms.values()):
                return cms
        except Exception:
            pass
    if has(d, F_OOF):
        df = load_csv(d, F_OOF, ["classID"])
        y = df["classID"].to_numpy(dtype=int)
        cms = {}
        for kond in KONDISI_URUT:
            col = "pred_" + kond.replace("-", "_")
            if col in df.columns:
                cms[kond] = np.bincount(y * 10 + df[col].to_numpy(dtype=int), minlength=100).reshape(10, 10)
        if cms:
            return cms
    raise DataError(f"Confusion matrix tidak tersedia: butuh `{F_CM_NPZ}` atau `{F_OOF}` (kolom pred_E1_KNN, dst.).")


# =============================================================================
# 3. PENGOLAHAN DATA (tanpa training; hanya agregasi hasil notebook)
# =============================================================================
def fmt(x, d: int = 4) -> str:
    if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
        return "–"
    return f"{x:.{d}f}".replace(".", ",")


def pm(m, s, d: int = 4) -> str:
    return f"{fmt(m, d)} ± {fmt(s, d)}"


def nint(x) -> str:
    """Bilangan bulat dengan pemisah ribuan titik: 8732 -> 8.732."""
    return f"{int(x):,}".replace(",", ".")


def sgn(x, d: int = 4) -> str:
    return f"{x:+.{d}f}".replace(".", ",")


def kondisi_label(k: str) -> str:
    s, m = k.split("-")
    return f"{k} · {SKENARIO_PENDEK[s]} · {MODEL_LABEL[m]}"


def best_info(R: pd.DataFrame, d: Path, tol: float = 0.01) -> dict:
    """Penetapan model terbaik; memakai bagian9_model_terbaik.json bila ada, jika tidak dihitung dari rekap."""
    Rk = R.set_index("kondisi")
    info = {
        "acc": Rk["accuracy_mean"].idxmax(),
        "f1": Rk["f1_macro_mean"].idxmax(),
        "cepat": Rk["t_total_mean"].idxmin(),
        "efisien": efisien(Rk, tol),
        "tol": tol,
    }
    j = optional(load_json, d, F_TERBAIK)
    if j:
        for k_info, k_json in [("f1", "terbaik_macro_f1"), ("acc", "terbaik_accuracy"),
                               ("efisien", "paling_efisien"), ("cepat", "tercepat")]:
            if j.get(k_json) in Rk.index:
                info[k_info] = j[k_json]
        if isinstance(j.get("toleransi_f1"), (int, float)):
            info["tol"] = float(j["toleransi_f1"])
    return info


def efisien(Rk: pd.DataFrame, tol: float) -> str:
    kand = Rk[Rk["f1_macro_mean"] >= Rk["f1_macro_mean"].max() - tol]
    return kand["t_total_mean"].idxmin()


def paired_diff(fold: pd.DataFrame, a: str, b: str, metric: str):
    fa = fold[fold.kondisi == a].sort_values("fold")
    fb = fold[fold.kondisi == b].sort_values("fold")
    diff = fa[metric].to_numpy() - fb[metric].to_numpy()
    stat = {"mean": diff.mean(), "std": diff.std(ddof=1) if len(diff) > 1 else np.nan,
            "wins": int((diff > 0).sum()), "n": len(diff)}
    return fa["fold"].to_numpy(), diff, stat


def compute_efek(fold: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Perubahan metrik antar skenario berurutan per algoritma (rumus sama dengan Cell 9.4)."""
    rows = []
    for m in KODE_MODEL:
        for a, b in zip(KODE_SKENARIO[:-1], KODE_SKENARIO[1:]):
            fa = fold[fold.kondisi == f"{a}-{m}"].sort_values("fold")[metric].to_numpy()
            fb = fold[fold.kondisi == f"{b}-{m}"].sort_values("fold")[metric].to_numpy()
            if len(fa) == 0 or len(fb) == 0:
                continue
            dd = fb - fa
            rows.append({"model": m, "perubahan": f"{a}->{b}", "selisih_rata2": dd.mean(),
                         "std": dd.std(ddof=1), "fold_naik": int((dd > 0).sum()), "fold_turun": int((dd < 0).sum())})
    return pd.DataFrame(rows)


def get_efek(d: Path, fold: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric == "f1_macro":
        df = optional(load_csv, d, F_EFEK, ["model", "perubahan", "selisih_rata2", "std", "fold_naik", "fold_turun"])
        if df is not None:
            return df
    return compute_efek(fold, metric)


def class_report(cm: np.ndarray) -> pd.DataFrame:
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1).astype(float)
    pred = cm.sum(axis=0).astype(float)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    f1 = np.divide(2 * prec * recall, prec + recall, out=np.zeros_like(tp), where=(prec + recall) > 0)
    return pd.DataFrame({"Kelas": CLASS_LABELS, "Precision": prec, "Recall": recall, "F1": f1,
                         "Support": support.astype(int), "True positive": tp.astype(int)})


def top_confusions(cm: np.ndarray) -> pd.DataFrame:
    n = cm.sum(axis=1)
    rows = [{"Kelas sebenarnya": CLASS_NAMES[i], "Diprediksi sebagai": CLASS_NAMES[j], "Jumlah": int(cm[i, j]),
             "% dari kelas sebenarnya": cm[i, j] / n[i] * 100}
            for i in CLASS_IDS for j in CLASS_IDS if i != j]
    return pd.DataFrame(rows).sort_values("Jumlah", ascending=False).reset_index(drop=True)


def top_pairs(cm: np.ndarray) -> pd.DataFrame:
    n = cm.sum(axis=1)
    rows = []
    for i in CLASS_IDS:
        for j in CLASS_IDS:
            if i < j:
                tot = cm[i, j] + cm[j, i]
                rows.append({"Pasangan kelas": f"{CLASS_NAMES[i]} <-> {CLASS_NAMES[j]}",
                             "i → j": int(cm[i, j]), "j → i": int(cm[j, i]), "Total tertukar": int(tot),
                             "Laju tertukar": tot / (n[i] + n[j])})
    return pd.DataFrame(rows).sort_values("Total tertukar", ascending=False).reset_index(drop=True)


def recall_matrix(cms: dict, kondisi: list[str]) -> pd.DataFrame:
    return pd.DataFrame({k: np.diag(cms[k]) / cms[k].sum(axis=1) for k in kondisi if k in cms}, index=CLASS_LABELS)


# =============================================================================
# 4. VISUALISASI (Plotly)
# =============================================================================
def style(fig: go.Figure, title: str | None = None, height: int = 420, legend_title: str | None = None) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16, color=NAVY)) if title else None,
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=NAVY),
        margin=dict(l=10, r=10, t=60 if title else 20, b=10),
        legend=dict(title=legend_title, orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0,
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(color=NAVY)),
        separators=",.",
    )
    fig.update_xaxes(showgrid=False, linecolor=BORDER, zeroline=False)
    fig.update_yaxes(gridcolor="#E6EDF3", linecolor=BORDER, zeroline=False)
    return fig


def fig_metric_bars(df: pd.DataFrame, metric: str, basis: str, best: str, zoom: bool, title: str) -> go.Figure:
    use_oof = basis == "oof" and f"{metric}_oof" in df.columns
    fig = go.Figure()
    for m in [x for x in KODE_MODEL if x in set(df["model"])]:
        sub = df[df.model == m].set_index("skenario").reindex([s for s in KODE_SKENARIO if s in set(df["skenario"])])
        y = sub[f"{metric}_oof"] if use_oof else sub[f"{metric}_mean"]
        err = None if use_oof else sub[f"{metric}_std"]
        kond = sub["kondisi"]
        fig.add_trace(go.Bar(
            x=[SKENARIO_PENDEK[s] for s in sub.index], y=y, name=f"{m} – {MODEL_LABEL[m]}",
            marker=dict(color=MODEL_COLOR[m], line=dict(color=[AMBER if k == best else "white" for k in kond],
                                                          width=[3 if k == best else 1 for k in kond])),
            error_y=dict(type="data", array=err, color="#44546A", thickness=1.2, width=3) if err is not None else None,
            customdata=np.stack([kond, err if err is not None else np.zeros(len(sub))], axis=1),
            text=[fmt(v, 3) for v in y], textposition="inside", insidetextanchor="start",
            textfont=dict(color="white", size=11), textangle=-90,
            hovertemplate="<b>%{customdata[0]}</b><br>" + METRIK_LABEL[metric] + ": %{y:.4f}"
                          + ("" if use_oof else " ± %{customdata[1]:.4f}") + "<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_yaxes(title=METRIK_LABEL[metric] + (" (gabungan OOF)" if use_oof else " (rata-rata 10 fold ± std)"),
                     range=None if zoom else [0, 1])
    fig.update_xaxes(title="Kombinasi fitur")
    return style(fig, title, 440, "Algoritma")


def fig_heat_models(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    p = df.pivot(index="model", columns="skenario", values=f"{metric}_mean")
    p = p.reindex(index=[m for m in KODE_MODEL if m in p.index], columns=[s for s in KODE_SKENARIO if s in p.columns])
    fig = go.Figure(go.Heatmap(
        z=p.values, x=[SKENARIO_PENDEK[s] for s in p.columns], y=[f"{m}" for m in p.index], colorscale=HEAT_SCALE,
        text=[[fmt(v) for v in r] for r in p.values], texttemplate="%{text}", textfont=dict(color=NAVY, size=13),
        hovertemplate="Algoritma %{y}<br>%{x}<br>" + METRIK_LABEL[metric] + ": %{z:.4f}<extra></extra>",
        colorbar=dict(title=METRIK_LABEL[metric], thickness=12)))
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, 300)


def fig_feature_lines(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    fig = go.Figure()
    skens = [s for s in KODE_SKENARIO if s in set(df["skenario"])]
    for m in [x for x in KODE_MODEL if x in set(df["model"])]:
        sub = df[df.model == m].set_index("skenario").reindex(skens)
        fig.add_trace(go.Scatter(
            x=[SKENARIO_PENDEK[s] for s in skens], y=sub[f"{metric}_mean"], mode="lines+markers", name=m,
            line=dict(color=MODEL_COLOR[m], width=2.5), marker=dict(size=9),
            error_y=dict(type="data", array=sub[f"{metric}_std"], color=MODEL_COLOR[m], thickness=1, width=3, visible=True),
            customdata=np.stack([sub["kondisi"], sub[f"{metric}_std"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>" + METRIK_LABEL[metric] + ": %{y:.4f} ± %{customdata[1]:.4f}<extra></extra>"))
    avg = df.groupby("skenario")[f"{metric}_mean"].mean().reindex(skens)
    fig.add_trace(go.Scatter(x=[SKENARIO_PENDEK[s] for s in skens], y=avg, mode="lines+markers", name="Rata-rata algoritma terpilih",
                             line=dict(color=AMBER, width=2, dash="dash"), marker=dict(size=7, symbol="diamond"),
                             hovertemplate="Rata-rata: %{y:.4f}<extra></extra>"))
    fig.update_yaxes(title=METRIK_LABEL[metric] + " (rata-rata 10 fold)")
    fig.update_xaxes(title="Kombinasi fitur")
    return style(fig, title, 430, "Algoritma")


def fig_delta(efek: pd.DataFrame, metric: str, title: str) -> go.Figure:
    fig = go.Figure()
    for m in [x for x in KODE_MODEL if x in set(efek["model"])]:
        sub = efek[efek.model == m]
        fig.add_trace(go.Bar(
            x=sub["perubahan"].str.replace("->", " → "), y=sub["selisih_rata2"], name=m, marker_color=MODEL_COLOR[m],
            error_y=dict(type="data", array=sub["std"], color="#44546A", thickness=1, width=3),
            text=[f"naik {a}/turun {b}" for a, b in zip(sub["fold_naik"], sub["fold_turun"])],
            textposition="outside", textfont=dict(size=10),
            hovertemplate="<b>" + m + "</b> %{x}<br>Selisih rata-rata: %{y:+.4f}<br>%{text} fold<extra></extra>"))
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=f"Perubahan {METRIK_LABEL[metric]} (rata-rata ± std per fold)")
    fig.update_xaxes(title="Penambahan fitur")
    return style(fig, title, 430, "Algoritma")


def fig_confusion(cm: np.ndarray, normalize: bool, title: str) -> go.Figure:
    n = cm.sum(axis=1, keepdims=True)
    pct = cm / n * 100
    z = pct if normalize else cm
    text = [[f"{pct[i, j]:.1f}%" if normalize else str(cm[i, j]) for j in range(10)] for i in range(10)]
    fig = go.Figure(go.Heatmap(
        z=z, x=CLASS_LABELS, y=CLASS_LABELS, colorscale=HEAT_SCALE, text=text, texttemplate="%{text}",
        textfont=dict(size=11, color=NAVY), customdata=np.dstack([cm, pct]),
        hovertemplate="Sebenarnya: <b>%{y}</b><br>Diprediksi: <b>%{x}</b><br>Jumlah: %{customdata[0]}"
                      "<br>% dari kelas sebenarnya: %{customdata[1]:.1f}%<extra></extra>",
        colorbar=dict(title="% baris" if normalize else "Jumlah", thickness=12)))
    fig.update_yaxes(autorange="reversed", title="Kelas sebenarnya")
    fig.update_xaxes(title="Kelas prediksi", tickangle=-35)
    return style(fig, title, 640)


def fig_class_bars(rep: pd.DataFrame, metric: str, title: str) -> go.Figure:
    r = rep.sort_values(metric, ascending=True)
    fig = go.Figure(go.Bar(
        x=r[metric], y=r["Kelas"], orientation="h",
        marker_color=[TEAL if v >= r[metric].median() else SOFT for v in r[metric]],
        text=[fmt(v, 3) for v in r[metric]], textposition="outside",
        customdata=np.stack([r["Precision"], r["Recall"], r["F1"], r["Support"]], axis=1),
        hovertemplate="<b>%{y}</b><br>Precision: %{customdata[0]:.4f}<br>Recall: %{customdata[1]:.4f}"
                      "<br>F1: %{customdata[2]:.4f}<br>Support: %{customdata[3]}<extra></extra>"))
    fig.update_xaxes(title=metric, range=[0, 1.08])
    return style(fig, title, 430)


def fig_heat_generic(df: pd.DataFrame, title: str, ztitle: str, height: int = 460, scale=HEAT_SCALE,
                     zmid=None, fmt_d: int = 3) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=df.values, x=list(df.columns), y=list(df.index), colorscale=scale, zmid=zmid,
        text=[[fmt(v, fmt_d) for v in r] for r in df.values], texttemplate="%{text}", textfont=dict(size=11, color=NAVY),
        hovertemplate="%{y}<br>%{x}<br>" + ztitle + ": %{z:.4f}<extra></extra>", colorbar=dict(title=ztitle, thickness=12)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-35)
    return style(fig, title, height)


def fig_compare_recall(ra: pd.Series, rb: pd.Series, na: str, nb: str, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=CLASS_LABELS, y=ra.values, name=na, marker_color=TEAL,
                         hovertemplate="%{x}<br>" + na + ": %{y:.4f}<extra></extra>"))
    fig.add_trace(go.Bar(x=CLASS_LABELS, y=rb.values, name=nb, marker_color=NAVY,
                         hovertemplate="%{x}<br>" + nb + ": %{y:.4f}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="Recall", range=[0, 1])
    fig.update_xaxes(tickangle=-30)
    return style(fig, title, 420, "Kondisi")


def fig_fold_lines(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    models = [m for m in KODE_MODEL if m in set(df["model"])]
    fig = px.line(df.sort_values("fold"), x="fold", y=metric, color="skenario", facet_col="model", markers=True,
                  color_discrete_map=SKENARIO_COLOR, category_orders={"model": models, "skenario": KODE_SKENARIO},
                  hover_data={"kondisi": True, "n_uji": True, "fold": True, metric: ":.4f", "skenario": False, "model": False})
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_traces(line=dict(width=2), marker=dict(size=6))
    fig.update_xaxes(dtick=1, title="Fold uji")
    fig.update_yaxes(title=METRIK_LABEL[metric])
    return style(fig, title, 430, "Skenario")


def fig_time_stack(R: pd.DataFrame, log: bool, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=R["kondisi"], y=R["t_latih_mean"], name="Latih", marker_color=NAVY,
                         error_y=dict(type="data", array=R["t_latih_std"], color="#44546A", thickness=1, width=2),
                         hovertemplate="%{x}<br>Latih: %{y:.3f} dtk/fold<extra></extra>"))
    fig.add_trace(go.Bar(x=R["kondisi"], y=R["t_prediksi_mean"], name="Prediksi", marker_color=TEAL,
                         error_y=dict(type="data", array=R["t_prediksi_std"], color="#44546A", thickness=1, width=2),
                         hovertemplate="%{x}<br>Prediksi: %{y:.3f} dtk/fold<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title="Waktu per fold (detik)", type="log" if log else "linear")
    fig.update_xaxes(tickangle=-35)
    return style(fig, title, 420, "Tahap")


def fig_time_scatter(R: pd.DataFrame, metric: str, tol: float, title: str) -> go.Figure:
    top = R[f"{metric}_mean"].max()
    fig = go.Figure()
    for m in [x for x in KODE_MODEL if x in set(R["model"])]:
        sub = R[R.model == m]
        fig.add_trace(go.Scatter(
            x=sub["t_total_mean"], y=sub[f"{metric}_mean"], mode="markers+text", name=m,
            text=sub["skenario"], textposition="top center", textfont=dict(size=10, color=MUTED),
            marker=dict(size=[16 if v >= top - tol else 11 for v in sub[f"{metric}_mean"]], color=MODEL_COLOR[m],
                        line=dict(color=[AMBER if v >= top - tol else "white" for v in sub[f"{metric}_mean"]], width=2.5)),
            customdata=np.stack([sub["kondisi"], sub[f"{metric}_std"], sub["t_latih_mean"], sub["t_prediksi_mean"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>" + METRIK_LABEL[metric] + ": %{y:.4f} ± %{customdata[1]:.4f}"
                          "<br>Waktu total: %{x:.3f} dtk/fold<br>Latih: %{customdata[2]:.3f} · Prediksi: %{customdata[3]:.3f}<extra></extra>"))
    fig.update_xaxes(title="Waktu latih + prediksi per fold (detik, skala log)", type="log")
    fig.update_yaxes(title=METRIK_LABEL[metric] + " (rata-rata 10 fold)")
    return style(fig, title, 440, "Algoritma")


def fig_noise_lines(g: pd.DataFrame, metric: str, baseline: float | None, title: str) -> go.Figure:
    fig = go.Figure()
    palette = [TEAL, NAVY, AMBER, SOFT]
    for i, mk in enumerate(g["model"].unique()):
        sub = g[g.model == mk].set_index("kondisi").reindex([k for k in KOND_NOISE if k in set(g.kondisi)])
        fig.add_trace(go.Scatter(
            x=list(sub.index), y=sub["mean"], mode="lines+markers", name=mk, line=dict(color=palette[i % 4], width=2.5),
            marker=dict(size=9), error_y=dict(type="data", array=sub["std"], color=palette[i % 4], thickness=1, width=3),
            customdata=sub["std"], hovertemplate="<b>" + mk + "</b> · uji %{x}<br>" + METRIK_LABEL[metric]
                                                 + ": %{y:.4f} ± %{customdata:.4f}<extra></extra>"))
    if baseline is not None:
        fig.add_hline(y=baseline, line_dash="dot", line_color=CORAL, annotation_text="Menebak satu kelas",
                      annotation_position="bottom right", annotation_font_color=CORAL)
    fig.update_xaxes(title="Kondisi audio uji (SNR white Gaussian noise)", categoryorder="array", categoryarray=KOND_NOISE)
    fig.update_yaxes(title=METRIK_LABEL[metric] + " (rata-rata 10 fold ± std)", rangemode="tozero")
    return style(fig, title, 430, "Model")


def fig_salience_bars(df: pd.DataFrame, metric: str, title: str) -> go.Figure:
    fig = go.Figure()
    for sal, color in [("Foreground", TEAL), ("Background", NAVY)]:
        sub = df[df.salience == sal].set_index("kondisi").reindex([k for k in KONDISI_URUT if k in set(df.kondisi)])
        fig.add_trace(go.Bar(x=sub.index, y=sub[metric], name=sal, marker_color=color,
                             customdata=sub["n"], hovertemplate="%{x} · " + sal + "<br>" + METRIK_LABEL[metric]
                                                                 + ": %{y:.4f}<br>n = %{customdata}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=METRIK_LABEL[metric], range=[0, 1])
    fig.update_xaxes(tickangle=-35)
    return style(fig, title, 400, "Salience")


# =============================================================================
# 5. KOMPONEN UI
# =============================================================================
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp, .stMarkdown, button, input, textarea {{ font-family: 'Inter', 'Segoe UI', sans-serif; }}
.stApp {{ background: {BG}; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1320px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {BORDER}; }}
h1, h2, h3, h4 {{ color: {NAVY}; letter-spacing: -0.01em; }}
h1 {{ font-size: 1.9rem; font-weight: 700; margin-bottom: .2rem; }}
.subtitle {{ color: {MUTED}; font-size: .98rem; margin-bottom: 1.4rem; max-width: 880px; line-height: 1.55; }}
.brand {{ background: linear-gradient(160deg, {NAVY}, {DEEP}); color: #fff; border-radius: 12px; padding: 16px 16px 14px; margin-bottom: 14px; }}
.brand b {{ font-size: 1.02rem; display: block; line-height: 1.3; }}
.brand span {{ font-size: .78rem; color: #B9CCE0; }}
.kpi {{ background: #fff; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px; min-height: 112px; }}
.kpi-label {{ font-size: .8rem; color: {MUTED}; font-weight: 500; }}
.kpi-value {{ font-size: 1.55rem; font-weight: 700; color: {NAVY}; line-height: 1.25; margin-top: 2px; }}
.kpi-sub {{ font-size: .8rem; color: {MUTED}; margin-top: 2px; }}
.note {{ background: #EAF3F8; border-left: 4px solid {SOFT}; border-radius: 8px; padding: 10px 14px; color: {NAVY}; font-size: .9rem; line-height: 1.55; margin: 6px 0 12px; }}
.caution {{ background: #FFF6E5; border-left: 4px solid {AMBER}; border-radius: 8px; padding: 10px 14px; color: {NAVY}; font-size: .9rem; line-height: 1.55; margin: 6px 0 12px; }}
.insight {{ background: #fff; border: 1px solid {BORDER}; border-radius: 10px; padding: 11px 15px; margin-bottom: 8px; color: {NAVY}; font-size: .93rem; line-height: 1.55; }}
.section-gap {{ height: 14px; }}
div[data-testid="stTabs"] button[role="tab"] {{ font-weight: 500; }}
@media (max-width: 760px) {{ h1 {{ font-size: 1.5rem; }} .kpi-value {{ font-size: 1.3rem; }} }}
</style>
"""


def kpi(label: str, value: str, sub: str = "", accent: str = TEAL) -> str:
    return (f'<div class="kpi" style="border-left:4px solid {accent}"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>')


def kpi_row(items: list[tuple]):
    cols = st.columns(len(items))
    for c, it in zip(cols, items):
        c.markdown(kpi(*it), unsafe_allow_html=True)


def note(text: str, kind: str = "note"):
    st.markdown(f'<div class="{kind}">{text}</div>', unsafe_allow_html=True)


def header(title: str, subtitle: str = ""):
    st.markdown(f"# {title}")
    if subtitle:
        st.markdown(f'<div class="subtitle">{subtitle}</div>', unsafe_allow_html=True)


def gap():
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)


def show_chart(fig: go.Figure, key: str):
    cfg = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=cfg)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key, config=cfg)


def show_table(df: pd.DataFrame, key: str | None = None, **kw):
    try:
        st.dataframe(df, hide_index=True, width="stretch", key=key, **kw)
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)


def download(df: pd.DataFrame, name: str, key: str):
    st.download_button("Unduh tabel (CSV)", df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv", key=key)


def missing_info(e: Exception, hint: str = ""):
    st.info(f"{e}" + (f"\n\n{hint}" if hint else ""))


@dataclass
class Ctx:
    dir: Path
    models: list
    scen: list


def filt(df: pd.DataFrame, ctx: Ctx) -> pd.DataFrame:
    out = df[df["model"].isin(ctx.models) & df["skenario"].isin(ctx.scen)]
    if out.empty:
        st.warning("Tidak ada data untuk kombinasi filter ini. Pilih minimal satu algoritma dan satu kombinasi fitur pada sidebar.")
        st.stop()
    return out


def kondisi_select(label: str, kondisi: list[str], default: str, key: str) -> str:
    idx = kondisi.index(default) if default in kondisi else 0
    return st.selectbox(label, kondisi, index=idx, format_func=kondisi_label, key=key)


# =============================================================================
# 6. HALAMAN
# =============================================================================
def build_insights(R: pd.DataFrame, fold: pd.DataFrame, best: dict, d: Path) -> list[str]:
    Rk = R.set_index("kondisi")
    out = []
    k_f1, k_acc = best["f1"], best["acc"]
    sama = "kedua kriteria menunjuk model yang sama" if k_f1 == k_acc else f"accuracy tertinggi ada pada {k_acc} (berbeda dari Macro F1)"
    out.append(f"<b>Model terbaik: {k_f1}</b> dengan Macro F1 {pm(Rk.loc[k_f1, 'f1_macro_mean'], Rk.loc[k_f1, 'f1_macro_std'])} "
               f"dan Accuracy {pm(Rk.loc[k_f1, 'accuracy_mean'], Rk.loc[k_f1, 'accuracy_std'])}; {sama}.")
    # juara 1 vs juara 2
    rank = Rk["f1_macro_mean"].sort_values(ascending=False)
    k1, k2 = rank.index[0], rank.index[1]
    _, _, st_ = paired_diff(fold, k1, k2, "f1_macro")
    kalimat = (f"<b>{k1} vs {k2}</b> (selisih Macro F1 per fold): rata-rata {sgn(st_['mean'])}, std {fmt(st_['std'])}, "
               f"{k1} lebih tinggi di {st_['wins']} dari {st_['n']} fold.")
    if st_["wins"] < 8:
        kalimat += " Keunggulan tidak konsisten di semua fold, sehingga tidak boleh dibaca sebagai keunggulan pasti."
    out.append(kalimat)
    # rentang per algoritma
    rng = {m: (Rk[Rk.model == m]["f1_macro_mean"].min(), Rk[Rk.model == m]["f1_macro_mean"].max()) for m in KODE_MODEL if (Rk.model == m).any()}
    teks = "; ".join(f"{m} {fmt(a, 3)}–{fmt(b, 3)}" for m, (a, b) in rng.items())
    if "KNN" in rng and len(rng) == 3 and rng["KNN"][1] < min(v[0] for m, v in rng.items() if m != "KNN"):
        out.append(f"<b>KNN paling rendah pada semua skenario.</b> Rentang Macro F1 per algoritma: {teks}.")
    else:
        out.append(f"<b>Rentang Macro F1 per algoritma</b> pada keempat skenario: {teks}.")
    # skenario
    avg = R.groupby("skenario")["f1_macro_mean"].mean()
    ts = ", ".join(f"{s} {fmt(avg[s])}" for s in KODE_SKENARIO if s in avg.index)
    out.append(f"<b>Kombinasi fitur terbaik (rata-rata Macro F1 tiga algoritma): {avg.idxmax()}.</b> {ts}.")
    # efek E3->E4
    ef = compute_efek(fold, "f1_macro")
    e34 = ef[ef.perubahan == "E3->E4"]
    if not e34.empty:
        t = "; ".join(f"{r.model} {sgn(r.selisih_rata2)} (turun di {r.fold_turun} dari {r.fold_naik + r.fold_turun} fold)" for r in e34.itertuples())
        out.append(f"<b>Menambah tiga fitur spektral (E3→E4)</b> memberi perubahan Macro F1 per algoritma sebagai berikut: {t}. Ketiganya ditambahkan sekaligus, "
                   f"sehingga dampak masing-masing fitur tidak dapat dipisahkan.")
    # fold
    kes = fold.groupby("fold")["f1_macro"].mean()
    rentang, selisih12 = kes.max() - kes.min(), rank.iloc[0] - rank.iloc[1]
    banding = ("Rentang ini lebih besar daripada selisih Macro F1 antara dua model teratas" if rentang > selisih12
               else "Rentang ini tidak lebih besar daripada selisih Macro F1 antara dua model teratas")
    out.append(f"<b>Variasi antar fold:</b> fold termudah {kes.idxmax()} (Macro F1 {fmt(kes.max())}), fold tersulit {kes.idxmin()} "
               f"({fmt(kes.min())}), rentang {fmt(rentang)} (rata-rata seluruh 12 kondisi). {banding} ({fmt(selisih12)}).")
    # efisiensi
    out.append(f"<b>Efisiensi:</b> dalam toleransi {fmt(best['tol'], 2)} dari Macro F1 tertinggi, kondisi paling efisien adalah <b>{best['efisien']}</b> "
               f"({fmt(Rk.loc[best['efisien'], 't_total_mean'], 3)} detik/fold, Macro F1 {fmt(Rk.loc[best['efisien'], 'f1_macro_mean'])}). "
               f"Tercepat mutlak: {best['cepat']} ({fmt(Rk.loc[best['cepat'], 't_total_mean'], 3)} detik/fold). "
               f"RF memakai 4 core, KNN dan SVM 1 core.")
    # per kelas
    cms = optional(load_cms, d)
    if cms and k_f1 in cms:
        rep = class_report(cms[k_f1])
        hi, lo = rep.loc[rep.Recall.idxmax()], rep.loc[rep.Recall.idxmin()]
        pr = top_pairs(cms[k_f1]).iloc[0]
        out.append(f"<b>Kelas ({k_f1}):</b> termudah {hi.Kelas} (recall {fmt(hi.Recall, 3)}), tersulit {lo.Kelas} (recall {fmt(lo.Recall, 3)}). "
                   f"Pasangan paling sering tertukar: {pr['Pasangan kelas']} ({pr['Total tertukar']} kesalahan, laju {fmt(pr['Laju tertukar'] * 100, 1)}%).")
    sal = optional(load_csv, d, F_SAL_KONDISI, ["kondisi", "salience", "accuracy", "n"])
    if sal is not None and k_f1 in set(sal.kondisi):
        s = sal[sal.kondisi == k_f1].set_index("salience")
        if {"Foreground", "Background"} <= set(s.index):
            out.append(f"<b>Foreground vs Background ({k_f1}):</b> accuracy {fmt(s.loc['Foreground', 'accuracy'])} (n={nint(s.loc['Foreground', 'n'])}) "
                       f"vs {fmt(s.loc['Background', 'accuracy'])} (n={nint(s.loc['Background', 'n'])}).")
    return out


def page_ringkasan(ctx: Ctx):
    header("Perbandingan Kinerja Algoritma Machine Learning dalam Klasifikasi Suara Lingkungan",
           "Ekstraksi fitur MFCC dan fitur spektral pada dataset UrbanSound8K, dengan KNN, SVM (RBF), dan Random Forest "
           "yang dievaluasi pada 10 fold resmi dataset.")
    R, fold = load_ringkas(ctx.dir), load_fold(ctx.dir)
    best = best_info(R, ctx.dir)
    Rk = R.set_index("kondisi")
    n_audio = int(fold[fold.kondisi == fold.kondisi.iloc[0]]["n_uji"].sum())
    n_fold = fold["fold"].nunique()

    kpi_row([("Audio dievaluasi", nint(n_audio), "UrbanSound8K", SOFT),
             ("Kelas suara", str(len(CLASS_IDS)), "kategori lingkungan", SOFT),
             ("Fold validasi", str(n_fold), "pembagian resmi dataset", SOFT),
             ("Kondisi eksperimen", str(len(R)), "4 skenario × 3 algoritma", SOFT)])
    gap()
    k = best["f1"]
    avg = R.groupby("skenario")["f1_macro_mean"].mean()
    kpi_row([("Model terbaik (Macro F1)", k, kondisi_label(k).split(" · ", 1)[1], TEAL),
             ("Macro F1", pm(Rk.loc[k, "f1_macro_mean"], Rk.loc[k, "f1_macro_std"], 4), "rata-rata ± std 10 fold", TEAL),
             ("Accuracy", pm(Rk.loc[k, "accuracy_mean"], Rk.loc[k, "accuracy_std"], 4), "rata-rata ± std 10 fold", TEAL),
             ("Skenario terbaik", avg.idxmax(), f"rata-rata Macro F1 3 algoritma: {fmt(avg.max())}", AMBER),
             ("Paling efisien", best["efisien"], f"{fmt(Rk.loc[best['efisien'], 't_total_mean'], 3)} dtk/fold · F1 {fmt(Rk.loc[best['efisien'], 'f1_macro_mean'], 4)}", AMBER)])
    gap()
    note("<b>Cara membaca.</b> Angka utama adalah rata-rata ± simpangan baku dari 10 fold. Macro F1 dipakai sebagai kriteria utama "
         "karena kelas tidak seimbang (Car Horn dan Gun Shot jauh lebih sedikit). Selisih antar model teratas lebih kecil daripada variasi antar fold.")

    st.markdown("### Ringkasan performa 12 kondisi")
    metric = st.radio("Metrik", METRIK, index=3, format_func=lambda x: METRIK_LABEL[x], horizontal=True, key="ring_metric")
    show_chart(fig_heat_models(filt(R, ctx), metric, f"{METRIK_LABEL[metric]} menurut algoritma dan kombinasi fitur"), "ring_heat")

    st.markdown("### Insight utama")
    st.caption("Seluruh angka pada bagian ini dihitung langsung dari file hasil notebook.")
    for t in build_insights(R, fold, best, ctx.dir):
        st.markdown(f'<div class="insight">{t}</div>', unsafe_allow_html=True)
    note("<b>Dugaan (belum diuji di notebook):</b> ringkasan mean dan std menghilangkan pola temporal, sehingga suara mekanis seperti "
         "Drilling dan Jackhammer sulit dibedakan. Pembuktiannya membutuhkan eksperimen dengan fitur temporal.", "caution")


def page_dataset(ctx: Ctx):
    header("Dataset dan Fitur", "Komposisi UrbanSound8K, definisi empat kombinasi fitur, dan eksplorasi nilai fitur per kelas.")
    d = ctx.dir
    t1, t2, t3 = st.tabs(["Distribusi data", "Kombinasi fitur E1–E4", "Eksplorasi fitur per kelas"])
    with t1:
        try:
            dk = load_csv(d, F_DIST_KELAS, ["classID", "jumlah", "persen"])
            dk["Kelas"] = dk["classID"].map(CLASS_NAMES)
            kpi_row([("Total audio", nint(dk["jumlah"].sum()), "", SOFT),
                     ("Kelas terbesar", dk.loc[dk.jumlah.idxmax(), "Kelas"], f"{int(dk.jumlah.max())} audio", SOFT),
                     ("Kelas terkecil", dk.loc[dk.jumlah.idxmin(), "Kelas"], f"{int(dk.jumlah.min())} audio", SOFT),
                     ("Rasio terbesar : terkecil", f"{fmt(dk.jumlah.max() / dk.jumlah.min(), 2)} : 1", "ketidakseimbangan kelas", AMBER)])
            gap()
            r = dk.sort_values("jumlah")
            fig = go.Figure(go.Bar(x=r["jumlah"], y=r["Kelas"], orientation="h", marker_color=TEAL,
                                   text=r["jumlah"], textposition="outside", customdata=r["persen"],
                                   hovertemplate="<b>%{y}</b><br>Jumlah: %{x}<br>%{customdata:.2f}% dari dataset<extra></extra>"))
            fig.update_xaxes(title="Jumlah audio", range=[0, r["jumlah"].max() * 1.12])
            show_chart(style(fig, "Jumlah audio per kelas", 400), "ds_kelas")
        except DataError as e:
            missing_info(e)
        c1, c2 = st.columns(2)
        with c1:
            try:
                df = load_csv(d, F_DIST_FOLD, ["fold", "jumlah"])
                fig = go.Figure(go.Bar(x=df["fold"].astype(str), y=df["jumlah"], marker_color=SOFT, text=df["jumlah"], textposition="outside",
                                       hovertemplate="Fold %{x}<br>%{y} audio<extra></extra>"))
                fig.update_xaxes(title="Fold")
                fig.update_yaxes(title="Jumlah audio", range=[0, df["jumlah"].max() * 1.15])
                show_chart(style(fig, "Jumlah audio per fold", 360), "ds_fold")
            except DataError as e:
                missing_info(e)
        with c2:
            try:
                df = load_csv(d, F_DIST_SAL, ["salience_label", "jumlah", "persen"])
                fig = go.Figure(go.Pie(labels=df["salience_label"], values=df["jumlah"], hole=0.55,
                                       marker=dict(colors=[TEAL, NAVY]), textinfo="label+percent",
                                       hovertemplate="%{label}<br>%{value} audio (%{percent})<extra></extra>"))
                show_chart(style(fig, "Foreground vs Background", 360), "ds_sal")
            except DataError as e:
                missing_info(e)
        sk = optional(load_csv, d, F_SAL_KELAS, ["kategori", "n_Foreground", "n_Background"])
        if sk is not None:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=sk["kategori"], y=sk["n_Foreground"], name="Foreground", marker_color=TEAL))
            fig.add_trace(go.Bar(x=sk["kategori"], y=sk["n_Background"], name="Background", marker_color=NAVY))
            fig.update_layout(barmode="stack")
            fig.update_yaxes(title="Jumlah audio")
            fig.update_xaxes(tickangle=-30)
            show_chart(style(fig, "Komposisi salience per kelas", 380, "Salience"), "ds_salkelas")
    with t2:
        grup = {"E1": "MFCC", "E2": "MFCC + ZCR", "E3": "MFCC + ZCR + RMS", "E4": "MFCC + ZCR + RMS + Centroid + Bandwidth + Rolloff"}
        tbl = pd.DataFrame({"Kode": KODE_SKENARIO, "Kombinasi fitur": [SKENARIO_LABEL[s] for s in KODE_SKENARIO],
                            "Kelompok fitur": [grup[s] for s in KODE_SKENARIO], "Jumlah fitur": [JUMLAH_FITUR[s] for s in KODE_SKENARIO]})
        show_table(tbl)
        fig = go.Figure()
        comp = [("MFCC (mean+std, 40 koefisien)", [80, 80, 80, 80], NAVY), ("ZCR", [0, 2, 2, 2], "#5B8DB8"), ("RMS", [0, 0, 2, 2], TEAL),
                ("Spectral (Centroid, Bandwidth, Rolloff)", [0, 0, 0, 6], AMBER)]
        for nm, vals, col in comp:
            fig.add_trace(go.Bar(x=KODE_SKENARIO, y=vals, name=nm, marker_color=col, hovertemplate=nm + ": %{y} fitur<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_yaxes(title="Jumlah fitur")
        show_chart(style(fig, "Komposisi fitur per skenario", 380, "Kelompok"), "ds_komposisi")
        note("Setiap kelompok fitur dirangkum dengan mean dan std per audio (total 90 fitur: 80 MFCC, 2 ZCR, 2 RMS, 2 Centroid, 2 Bandwidth, 2 Rolloff). "
             "Blok MFCC identik pada keempat skenario.")
    with t3:
        rata = optional(load_csv, d, F_RATA_FITUR, index_col=0)
        if rata is not None:
            rata.index = [nice_class(i) for i in rata.index]
            z = (rata - rata.mean()) / rata.std(ddof=0).replace(0, np.nan)
            fig = go.Figure(go.Heatmap(z=z.values, x=list(rata.columns), y=list(rata.index), colorscale=DIV_SCALE, zmid=0,
                                       text=[[fmt(v, 3) for v in r] for r in rata.values], texttemplate="%{text}",
                                       textfont=dict(size=11, color=NAVY), customdata=rata.values,
                                       hovertemplate="<b>%{y}</b><br>%{x}: %{customdata:.3f}<br>skor-z antar kelas: %{z:.2f}<extra></extra>",
                                       colorbar=dict(title="skor-z", thickness=12)))
            fig.update_yaxes(autorange="reversed")
            show_chart(style(fig, "Rata-rata fitur tambahan per kelas (warna = skor-z antar kelas, angka = nilai asli)", 440), "ds_rata")
        else:
            st.info(f"`{F_RATA_FITUR}` tidak tersedia.")
        if has(d, F_FITUR):
            try:
                cols = list(_read_csv(str(d / F_FITUR), (d / F_FITUR).stat().st_mtime, nrows=0).columns)
                fitur = [c for c in cols if c not in ("slice_file_name", "fsID", "fold", "classID", "class", "salience")]
                kel = optional(load_json, d, F_KEL_FITUR)
                c1, c2 = st.columns(2)
                if kel:
                    g = c1.selectbox("Kelompok fitur", list(kel.keys()), key="ds_grp")
                    pilihan = [f for f in kel[g] if f in fitur] or fitur
                else:
                    pilihan = fitur
                f = c2.selectbox("Fitur", pilihan, key="ds_fitur")
                df = load_csv(d, F_FITUR, ["classID", f], usecols=["classID", f])
                df["Kelas"] = df["classID"].map(CLASS_NAMES)
                fig = px.box(df, x="Kelas", y=f, color="Kelas", category_orders={"Kelas": CLASS_LABELS},
                             color_discrete_sequence=[TEAL, NAVY, "#5B8DB8", AMBER, SOFT, DEEP, "#7FC8BD", CORAL, "#9DB4CE", "#2E5E8C"])
                fig.update_layout(showlegend=False)
                fig.update_xaxes(tickangle=-30)
                show_chart(style(fig, f"Sebaran {f} per kelas", 440), "ds_box")
            except DataError as e:
                missing_info(e)
        else:
            st.info(f"`{F_FITUR}` (opsional) tidak tersedia, eksplorasi sebaran per audio dinonaktifkan.")


def page_perbandingan(ctx: Ctx):
    header("Perbandingan Model", "Accuracy dan Macro F1 pada 12 kondisi eksperimen (4 kombinasi fitur × 3 algoritma).")
    R, fold = load_ringkas(ctx.dir), load_fold(ctx.dir)
    best = best_info(R, ctx.dir)
    Rf = filt(R, ctx)
    c1, c2 = st.columns([2, 2])
    has_oof = {"accuracy_oof", "f1_macro_oof"} <= set(R.columns)
    opsi = {"fold": "Rata-rata ± std per fold"} | ({"oof": "Gabungan OOF (8.732 prediksi)"} if has_oof else {})
    basis = c1.radio("Basis nilai", list(opsi), format_func=lambda x: opsi[x], horizontal=True, key="pb_basis")
    zoom = c2.checkbox("Perbesar rentang sumbu-Y (tidak mulai dari 0)", value=False, key="pb_zoom")
    if basis == "oof":
        st.caption("Gabungan OOF menghitung semua observasi dengan bobot sama dan tidak memiliki std antar fold.")
    note(f"Garis tebal amber menandai model terbaik menurut Macro F1 ({best['f1']}).")
    a, b = st.columns(2)
    with a:
        show_chart(fig_metric_bars(Rf, "accuracy", basis, best["f1"], zoom, "Accuracy"), "pb_acc")
    with b:
        show_chart(fig_metric_bars(Rf, "f1_macro", basis, best["f1"], zoom, "Macro F1"), "pb_f1")

    t1, t2, t3 = st.tabs(["Tabel peringkat", "Semua metrik", "Uji berpasangan antar fold"])
    with t1:
        T = R.copy()
        T["Peringkat Macro F1"] = T["f1_macro_mean"].rank(ascending=False, method="min").astype(int)
        T["Peringkat Accuracy"] = T["accuracy_mean"].rank(ascending=False, method="min").astype(int)
        T = T[T["model"].isin(ctx.models) & T["skenario"].isin(ctx.scen)].sort_values("Peringkat Macro F1")
        out = pd.DataFrame({"Peringkat Macro F1": T["Peringkat Macro F1"], "Peringkat Accuracy": T["Peringkat Accuracy"], "Kondisi": T["kondisi"],
                            "Jml fitur": T["skenario"].map(JUMLAH_FITUR)})
        for m_ in METRIK:
            out[METRIK_LABEL[m_]] = [pm(x, y) for x, y in zip(T[f"{m_}_mean"], T[f"{m_}_std"])]
        out["Latih (dtk/fold)"] = [pm(x, y, 3) for x, y in zip(T["t_latih_mean"], T["t_latih_std"])]
        out["Prediksi (dtk/fold)"] = [pm(x, y, 3) for x, y in zip(T["t_prediksi_mean"], T["t_prediksi_std"])]
        show_table(out)
        st.caption("Peringkat dihitung dari seluruh 12 kondisi, bukan hanya yang terfilter. Nilai: rata-rata ± std dari 10 fold.")
        download(T.drop(columns=[c for c in T.columns if c.startswith("_")]), "perbandingan_12_eksperimen.csv", "pb_dl")
    with t2:
        m_ = st.selectbox("Metrik", METRIK, index=3, format_func=lambda x: METRIK_LABEL[x], key="pb_metrik_all")
        x1, x2 = st.columns(2)
        with x1:
            show_chart(fig_metric_bars(Rf, m_, "fold", best["f1"], zoom, METRIK_LABEL[m_]), "pb_all_bar")
        with x2:
            show_chart(fig_heat_models(Rf, m_, f"{METRIK_LABEL[m_]}: algoritma × kombinasi fitur"), "pb_all_heat")
    with t3:
        st.caption("Perbandingan berpasangan pada fold yang sama lebih tepat daripada membandingkan rata-rata saja.")
        ks = list(R["kondisi"])
        p1, p2, p3 = st.columns(3)
        A = kondisi_select("Kondisi A", ks, best["f1"], "pb_A")
        rest = [k for k in ks if k != A]
        sec = [k for k in R.set_index("kondisi")["f1_macro_mean"].sort_values(ascending=False).index if k != A][0]
        B = kondisi_select("Kondisi B", rest, sec, "pb_B")
        mp = p3.selectbox("Metrik", METRIK, index=3, format_func=lambda x: METRIK_LABEL[x], key="pb_pair_metric")
        folds, diff, s = paired_diff(fold, A, B, mp)
        kpi_row([("Selisih rata-rata (A − B)", sgn(s["mean"]), METRIK_LABEL[mp], TEAL if s["mean"] >= 0 else CORAL),
                 ("Std selisih", fmt(s["std"]), "antar fold", SOFT),
                 ("A lebih tinggi", f"{s['wins']} dari {s['n']} fold", "", AMBER)])
        fig = go.Figure(go.Bar(x=[f"Fold {f}" for f in folds], y=diff, marker_color=[TEAL if v >= 0 else CORAL for v in diff],
                               hovertemplate="%{x}<br>Selisih (A − B): %{y:+.4f}<extra></extra>"))
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        fig.update_yaxes(title=f"Selisih {METRIK_LABEL[mp]} (A − B)")
        show_chart(style(fig, f"{A} − {B} pada setiap fold", 380), "pb_pair")
        if s["wins"] < 8 and s["n"] - s["wins"] < 8:
            note("Keunggulan tidak konsisten di semua fold. Jangan klaim salah satu kondisi lebih baik secara pasti.", "caution")


def page_fitur(ctx: Ctx):
    header("Pengaruh Kombinasi Fitur", "Bagaimana performa berubah saat ZCR, RMS, dan fitur spektral ditambahkan ke MFCC.")
    R, fold = load_ringkas(ctx.dir), load_fold(ctx.dir)
    Rf = filt(R, ctx)
    metric = st.selectbox("Metrik", METRIK, index=3, format_func=lambda x: METRIK_LABEL[x], key="pf_metric")
    a, b = st.columns(2)
    with a:
        show_chart(fig_feature_lines(Rf, metric, f"{METRIK_LABEL[metric]} menurut kombinasi fitur"), "pf_line")
    with b:
        ef = get_efek(ctx.dir, fold, metric)
        ef = ef[ef.model.isin(ctx.models)]
        if ef.empty:
            st.info("Tidak ada perubahan antar skenario untuk filter ini.")
        else:
            show_chart(fig_delta(ef, metric, f"Perubahan {METRIK_LABEL[metric]} antar skenario berurutan"), "pf_delta")
    note("<b>Catatan dari notebook.</b> Penambahan ZCR dan RMS cenderung menaikkan Macro F1 dengan selisih kecil dibanding variasi antar fold, "
         "sehingga tidak dapat disebut signifikan. Efek tiga fitur spektral bergantung algoritma, dan dampak masing-masing fitur spektral tidak "
         "terpisahkan karena ditambahkan sekaligus.", "caution")
    st.markdown("### Skenario terbaik per algoritma")
    rows = []
    for m in [x for x in KODE_MODEL if x in set(R.model)]:
        sub = R[R.model == m].set_index("skenario")
        s = sub[f"{metric}_mean"].idxmax()
        rows.append({"Algoritma": m, "Skenario terbaik": s, METRIK_LABEL[metric]: pm(sub.loc[s, f"{metric}_mean"], sub.loc[s, f"{metric}_std"])})
    show_table(pd.DataFrame(rows))
    if not ef.empty:
        st.markdown("### Rincian perubahan")
        t = ef.copy()
        t["Perubahan"] = t["perubahan"].str.replace("->", " → ")
        show_table(pd.DataFrame({"Algoritma": t["model"], "Perubahan": t["Perubahan"], "Selisih rata-rata": t["selisih_rata2"].map(sgn),
                                 "Std": t["std"].map(fmt), "Fold naik": t["fold_naik"], "Fold turun": t["fold_turun"]}))


def page_kelas(ctx: Ctx):
    header("Analisis per Kelas", "Confusion matrix gabungan out-of-fold (setiap audio diprediksi oleh model yang tidak pernah melihatnya).")
    R = load_ringkas(ctx.dir)
    best = best_info(R, ctx.dir)
    cms = load_cms(ctx.dir)
    ks = [k for k in KONDISI_URUT if k in cms]
    A = kondisi_select("Kondisi", ks, best["f1"], "pk_A")
    cm = cms[A]
    t1, t2, t3, t4 = st.tabs(["Confusion matrix", "Metrik per kelas", "Kesalahan terbanyak", "Bandingkan dua kondisi"])
    with t1:
        mode = st.radio("Tampilan", ["Jumlah", "Persen per kelas sebenarnya"], horizontal=True, key="pk_mode")
        show_chart(fig_confusion(cm, mode != "Jumlah", f"Confusion matrix {A} (gabungan OOF, n = {nint(cm.sum())})"), "pk_cm")
        st.caption("Baris = kelas sebenarnya, kolom = kelas prediksi. Diagonal = prediksi benar.")
    with t2:
        rep = class_report(cm)
        met = st.radio("Urutkan dan tampilkan", ["Recall", "Precision", "F1"], horizontal=True, key="pk_met")
        show_chart(fig_class_bars(rep, met, f"{met} per kelas, {A}"), "pk_bar")
        show_table(rep.assign(Precision=rep.Precision.map(fmt), Recall=rep.Recall.map(fmt), F1=rep.F1.map(fmt)))
        st.caption("Dihitung dari confusion matrix gabungan OOF. 'True positive terbanyak' dipengaruhi jumlah data kelas, "
                   "gunakan Recall atau F1 untuk menilai kemudahan kelas.")
        download(rep, f"metrik_per_kelas_{A}.csv", "pk_dl1")
        st.markdown("### Recall per kelas pada seluruh kondisi")
        kond_f = [k for k in KONDISI_URUT if k.split("-")[0] in ctx.scen and k.split("-")[1] in ctx.models and k in cms]
        if kond_f:
            show_chart(fig_heat_generic(recall_matrix(cms, kond_f), "Recall per kelas × kondisi (mengikuti filter sidebar)", "Recall", 450), "pk_recall")
    with t3:
        n = st.slider("Jumlah kesalahan teratas", 5, 30, 10, key="pk_topn")
        tc = top_confusions(cm).head(n)
        fig = go.Figure(go.Bar(x=tc["Jumlah"][::-1], y=(tc["Kelas sebenarnya"] + " → " + tc["Diprediksi sebagai"])[::-1], orientation="h",
                               marker_color=CORAL, customdata=tc["% dari kelas sebenarnya"][::-1],
                               hovertemplate="%{y}<br>%{x} audio (%{customdata:.1f}% dari kelas sebenarnya)<extra></extra>"))
        fig.update_xaxes(title="Jumlah kesalahan")
        show_chart(style(fig, f"{n} kesalahan terarah terbanyak, {A}", max(360, 24 * n + 120)), "pk_conf")
        st.markdown("### Pasangan kelas yang paling sering tertukar (dua arah)")
        tp = top_pairs(cm).head(10)
        show_table(tp.assign(**{"Laju tertukar": (tp["Laju tertukar"] * 100).map(lambda v: fmt(v, 1) + "%")}))
        pas = optional(load_csv, ctx.dir, F_PASANGAN, ["pasangan", "laju_tertukar", "median_abs_d"])
        if pas is not None:
            st.markdown(f"### Kemiripan fitur vs laju tertukar ({best['f1']})")
            rho = pas["median_abs_d"].corr(pas["laju_tertukar"], method="spearman")
            fig = px.scatter(pas, x="median_abs_d", y="laju_tertukar", hover_name="pasangan",
                             hover_data={"total": True} if "total" in pas.columns else None, color_discrete_sequence=[TEAL])
            fig.update_traces(marker=dict(size=9, line=dict(color="white", width=1)))
            fig.update_xaxes(title="Median |Cohen's d| antar fitur (kecil = fitur mirip)")
            fig.update_yaxes(title="Laju tertukar")
            show_chart(style(fig, f"45 pasangan kelas · korelasi Spearman = {fmt(rho, 3)}", 400), "pk_sim")
            st.caption("Data dari bagian11C_pasangan_kelas.csv, model terbaik. Kemiripan fitur menjelaskan sebagian pola; "
                       "Drilling↔Jackhammer tidak dijelaskan oleh kemiripan fitur satu per satu.")
    with t4:
        rest = [k for k in ks if k != A]
        def_b = "E3-RF" if "E3-RF" in rest else rest[0]
        B = kondisi_select("Dibandingkan dengan", rest, def_b, "pk_B")
        ra = pd.Series(np.diag(cms[A]) / cms[A].sum(1), index=CLASS_LABELS)
        rb = pd.Series(np.diag(cms[B]) / cms[B].sum(1), index=CLASS_LABELS)
        show_chart(fig_compare_recall(ra, rb, A, B, f"Recall per kelas: {A} vs {B}"), "pk_cmp")
        dl = pd.DataFrame({"Kelas": CLASS_LABELS, f"Recall {A}": ra.map(fmt).values, f"Recall {B}": rb.map(fmt).values,
                           "Selisih (A − B)": (ra - rb).map(sgn).values})
        show_table(dl)


def page_fold(ctx: Ctx):
    header("Performa per Fold", "Eksplorasi stabilitas hasil pada 10 fold resmi UrbanSound8K.")
    R, fold = load_ringkas(ctx.dir), load_fold(ctx.dir)
    ff = filt(fold, ctx)
    metric = st.selectbox("Metrik", METRIK, index=3, format_func=lambda x: METRIK_LABEL[x], key="pfo_metric")
    t1, t2, t3 = st.tabs(["Garis per fold", "Heatmap fold × kondisi", "Tingkat kesulitan fold"])
    with t1:
        show_chart(fig_fold_lines(ff, metric, f"{METRIK_LABEL[metric]} pada setiap fold uji"), "pfo_line")
        fig = px.box(ff, x="kondisi", y=metric, color="model", color_discrete_map=MODEL_COLOR,
                     category_orders={"kondisi": [k for k in KONDISI_URUT if k in set(ff.kondisi)]}, points="all",
                     hover_data={"fold": True, "kondisi": False, "model": False})
        fig.update_xaxes(tickangle=-35, title=None)
        fig.update_yaxes(title=METRIK_LABEL[metric])
        show_chart(style(fig, f"Sebaran {METRIK_LABEL[metric]} antar fold per kondisi", 400, "Algoritma"), "pfo_box")
    with t2:
        piv = ff.pivot_table(index="fold", columns="kondisi", values=metric)
        piv = piv[[k for k in KONDISI_URUT if k in piv.columns]]
        piv.index = [f"Fold {i}" for i in piv.index]
        show_chart(fig_heat_generic(piv, f"{METRIK_LABEL[metric]} per fold × kondisi", METRIK_LABEL[metric], 460, fmt_d=3), "pfo_heat")
    with t3:
        kes = fold.groupby("fold")[["accuracy", "f1_macro"]].mean()
        kes["n_uji"] = fold.groupby("fold")["n_uji"].first()
        piv_all = fold.pivot_table(index="fold", columns="kondisi", values="f1_macro")
        corr = piv_all.corr().to_numpy()
        kor = corr[np.triu_indices(corr.shape[0], k=1)].mean()
        kpi_row([("Fold termudah (Macro F1)", f"Fold {kes.f1_macro.idxmax()}", fmt(kes.f1_macro.max()), TEAL),
                 ("Fold tersulit (Macro F1)", f"Fold {kes.f1_macro.idxmin()}", fmt(kes.f1_macro.min()), CORAL),
                 ("Rentang antar fold", fmt(kes.f1_macro.max() - kes.f1_macro.min()), "Macro F1", AMBER),
                 ("Korelasi pola antar kondisi", fmt(kor, 3), "rata-rata, 12 kondisi", SOFT)])
        gap()
        fig = go.Figure()
        for col, nm, c in [("f1_macro", "Macro F1", TEAL), ("accuracy", "Accuracy", NAVY)]:
            fig.add_trace(go.Bar(x=[f"Fold {i}" for i in kes.index], y=kes[col], name=nm, marker_color=c, customdata=kes["n_uji"],
                                 hovertemplate="%{x}<br>" + nm + ": %{y:.4f}<br>Audio uji: %{customdata}<extra></extra>"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Rata-rata dari seluruh 12 kondisi", range=[0, 1])
        show_chart(style(fig, "Kesulitan tiap fold (rata-rata seluruh 12 kondisi)", 400, "Metrik"), "pfo_diff")
        note("Fold yang sulit cenderung sulit bagi semua model, sehingga sebagian besar kesulitan melekat pada isi fold, bukan pada algoritma. "
             "Penyebab spesifik fold tersulit tidak diketahui; ukuran fold bukan penjelasannya.")
        show_table(pd.DataFrame({"Fold": kes.index, "Audio uji": kes["n_uji"].values, "Accuracy rata-rata": kes["accuracy"].map(fmt).values,
                                 "Macro F1 rata-rata": kes["f1_macro"].map(fmt).values}))


def page_waktu(ctx: Ctx):
    header("Waktu Komputasi", "Biaya waktu latih dan prediksi per fold, dibandingkan dengan performa.")
    R, fold = load_ringkas(ctx.dir), load_fold(ctx.dir)
    best = best_info(R, ctx.dir)
    Rf = filt(R, ctx)
    tot = fold.groupby("model")[["t_latih", "t_prediksi"]].sum()
    kpi_row([(f"Total waktu {m}", f"{fmt(tot.loc[m, 't_latih'] + tot.loc[m, 't_prediksi'], 1)} dtk",
              f"latih {fmt(tot.loc[m, 't_latih'], 1)} · prediksi {fmt(tot.loc[m, 't_prediksi'], 1)}", MODEL_COLOR[m]) for m in KODE_MODEL if m in tot.index])
    st.caption("Total seluruh skenario dan fold (40 pelatihan per algoritma).")
    note("<b>Catatan pembanding.</b> RF memakai n_jobs=-1 (4 core), sedangkan KNN dan SVM memakai 1 core, sehingga waktu belum setara beban kerja per core.", "caution")
    c1, c2 = st.columns([1, 1])
    log = c1.checkbox("Skala logaritmik pada grafik waktu", value=True, key="pw_log")
    metric = c2.radio("Metrik performa", ["f1_macro", "accuracy"], format_func=lambda x: METRIK_LABEL[x], horizontal=True, key="pw_metric")
    tol = st.slider("Toleransi dari performa tertinggi (penandaan kandidat efisien)", 0.0, 0.05, float(min(best["tol"], 0.05)), 0.005,
                    help="Nilai bawaan mengikuti notebook (0,01, ditetapkan sebelum melihat hasil).", key="pw_tol")
    a, b = st.columns(2)
    with a:
        show_chart(fig_time_stack(Rf, log, "Waktu latih dan prediksi per fold"), "pw_stack")
    with b:
        show_chart(fig_time_scatter(Rf, metric, tol, f"{METRIK_LABEL[metric]} vs waktu komputasi"), "pw_scatter")
    Rk = R.set_index("kondisi")
    kand = Rk[Rk[f"{metric}_mean"] >= Rk[f"{metric}_mean"].max() - tol]
    ef = kand["t_total_mean"].idxmin()
    st.markdown(f'<div class="insight">Dalam toleransi {fmt(tol, 3)} dari {METRIK_LABEL[metric]} tertinggi terdapat <b>{len(kand)} kandidat</b>; '
                f'yang tercepat adalah <b>{ef}</b> ({fmt(Rk.loc[ef, "t_total_mean"], 3)} detik/fold, {METRIK_LABEL[metric]} {fmt(Rk.loc[ef, f"{metric}_mean"])}). '
                f'Tercepat mutlak: <b>{best["cepat"]}</b> ({fmt(Rk.loc[best["cepat"], "t_total_mean"], 3)} detik/fold). Kandidat ditandai tepi amber pada grafik.</div>',
                unsafe_allow_html=True)
    tb = pd.DataFrame({"Kondisi": Rf["kondisi"], "Latih (dtk/fold)": [pm(x, y, 3) for x, y in zip(Rf["t_latih_mean"], Rf["t_latih_std"])],
                       "Prediksi (dtk/fold)": [pm(x, y, 3) for x, y in zip(Rf["t_prediksi_mean"], Rf["t_prediksi_std"])],
                       "Total (dtk/fold)": Rf["t_total_mean"].map(lambda v: fmt(v, 3)), METRIK_LABEL[metric]: Rf[f"{metric}_mean"].map(fmt)})
    show_table(tb)


def page_noise(ctx: Ctx):
    header("Pengaruh Noise terhadap Performa", "Model dilatih pada audio asli, lalu diuji pada audio yang ditambah white Gaussian noise (SNR 20, 10, dan 0 dB).")
    d = ctx.dir
    try:
        nf = load_csv(d, F_NOISE_FOLD, ["model", "kondisi", "fold"] + METRIK)
    except DataError as e:
        missing_info(e, "Halaman ini membutuhkan hasil analisis noise (Cell 11.4–11.6 notebook): file `bagian11B_*.csv`. "
                        "Jalankan sel tersebut atau salin file-nya ke folder hasil.")
        return
    nf = nf[nf["kondisi"].isin(KOND_NOISE)]
    metric = st.selectbox("Metrik", METRIK, index=0, format_func=lambda x: METRIK_LABEL[x], key="pn_metric")
    g = nf.groupby(["model", "kondisi"], sort=False)[metric].agg(["mean", "std"]).reset_index()
    baseline = None
    dk = optional(load_csv, d, F_DIST_KELAS, ["classID", "jumlah"])
    if dk is not None and metric in ("accuracy", "f1_macro"):
        n0, N = float(dk.loc[dk.classID == 0, "jumlah"].iloc[0]), float(dk["jumlah"].sum())
        baseline = n0 / N if metric == "accuracy" else (2 * n0 / (N + n0)) / len(CLASS_IDS)
    models = list(g["model"].unique())
    cols = st.columns(len(models))
    for c, mk in zip(cols, models):
        sub = g[g.model == mk].set_index("kondisi")
        if {"Asli", "0 dB"} <= set(sub.index):
            c.markdown(kpi(f"{mk}: {METRIK_LABEL[metric]}", f"{fmt(sub.loc['Asli', 'mean'], 3)} → {fmt(sub.loc['0 dB', 'mean'], 3)}",
                           "audio asli → 0 dB (noise tertinggi)", AMBER), unsafe_allow_html=True)
    gap()
    show_chart(fig_noise_lines(g, metric, baseline, f"{METRIK_LABEL[metric]} menurut tingkat noise"), "pn_line")
    if baseline is not None:
        st.caption("Garis putus-putus: performa jika selalu menebak satu kelas (Air Conditioner, 1.000 sampel), dihitung dari distribusi kelas.")
    # unggul per kondisi
    lead = g.loc[g.groupby("kondisi")["mean"].idxmax()].set_index("kondisi").reindex(KOND_NOISE).dropna(subset=["model"])
    st.markdown(f'<div class="insight"><b>Model tertinggi per kondisi ({METRIK_LABEL[metric]}):</b> '
                + "; ".join(f"{k}: {r.model} ({fmt(r['mean'])})" for k, r in lead.iterrows()) + ".</div>", unsafe_allow_html=True)
    t1, t2, t3 = st.tabs(["Penurunan vs audio asli", "Recall per kelas", "Distribusi prediksi"])
    with t1:
        dr = optional(load_csv, d, F_NOISE_DROP, ["model", "kondisi", "metrik", "selisih_rata2", "fold_turun"])
        if dr is None:
            st.info(f"`{F_NOISE_DROP}` tidak tersedia.")
        else:
            dm = dr[dr.metrik == metric] if metric in set(dr.metrik) else dr
            show_table(pd.DataFrame({"Model": dm["model"], "Kondisi uji": dm["kondisi"], "Metrik": dm["metrik"].map(METRIK_LABEL),
                                     "Audio asli": dm["asli"].map(fmt) if "asli" in dm else "", "Ber-noise": dm["ber_noise"].map(fmt) if "ber_noise" in dm else "",
                                     "Selisih rata-rata": dm["selisih_rata2"].map(sgn), "Fold turun": dm["fold_turun"].astype(str) + " dari 10"}))
            st.caption("Selisih berpasangan per fold terhadap audio asli. Hanya metrik accuracy dan Macro F1 yang tersedia pada tabel ini.")
    with t2:
        rc = optional(load_csv, d, F_NOISE_RECALL, index_col=0)
        if rc is None:
            st.info(f"`{F_NOISE_RECALL}` tidak tersedia.")
        else:
            rc.index = [nice_class(i) for i in rc.index]
            rc = rc[[c for c in KOND_NOISE if c in rc.columns]]
            show_chart(fig_heat_generic(rc, "Recall per kelas menurut tingkat noise (model terbaik)", "Recall", 440), "pn_recall")
            if {"Asli", "0 dB"} <= set(rc.columns):
                dd = (rc["Asli"] - rc["0 dB"])
                st.markdown(f'<div class="insight">Penurunan recall terbesar dari audio asli ke 0 dB: <b>{dd.idxmax()}</b> '
                            f'({fmt(rc.loc[dd.idxmax(), "Asli"], 3)} → {fmt(rc.loc[dd.idxmax(), "0 dB"], 3)}).</div>', unsafe_allow_html=True)
    with t3:
        dp = optional(load_csv, d, F_NOISE_DIST, index_col=0)
        if dp is None:
            st.info(f"`{F_NOISE_DIST}` tidak tersedia.")
        else:
            dp.index = [nice_class(i) for i in dp.index]
            fig = go.Figure()
            if "proporsi_sebenarnya" in dp.columns:
                fig.add_trace(go.Bar(x=dp.index, y=dp["proporsi_sebenarnya"], name="Proporsi sebenarnya", marker_color="#C9D6E3"))
            for k in KOND_NOISE:
                if k in dp.columns:
                    fig.add_trace(go.Bar(x=dp.index, y=dp[k], name=f"Prediksi: {k}", marker_color=NOISE_COLOR[k]))
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="Proporsi prediksi", tickformat=".0%")
            fig.update_xaxes(tickangle=-30)
            show_chart(style(fig, "Proporsi prediksi per kelas (kelas yang 'menyerap' prediksi saat noise naik)", 420, "Kondisi"), "pn_dist")
            if "0 dB" in dp.columns:
                st.markdown(f'<div class="insight">Pada 0 dB, kelas yang paling banyak menyerap prediksi: <b>{dp["0 dB"].idxmax()}</b> '
                            f'({fmt(dp["0 dB"].max() * 100, 1)}% dari seluruh prediksi).</div>', unsafe_allow_html=True)


def page_tambahan(ctx: Ctx):
    header("Analisis Tambahan", "Foreground vs Background dan sensitivitas terhadap fsID yang muncul di lebih dari satu fold.")
    d = ctx.dir
    R = load_ringkas(d)
    best = best_info(R, d)
    t1, t2 = st.tabs(["Foreground vs Background", "Sensitivitas fsID lintas fold"])
    with t1:
        try:
            sal = load_csv(d, F_SAL_KONDISI, ["kondisi", "salience", "n", "accuracy", "f1_macro"])
        except DataError as e:
            missing_info(e)
            sal = None
        if sal is not None:
            m = st.radio("Metrik", ["accuracy", "f1_macro"], format_func=lambda x: METRIK_LABEL[x], horizontal=True, key="pt_met")
            show_chart(fig_salience_bars(sal, m, f"{METRIK_LABEL[m]} menurut salience (12 kondisi, prediksi OOF)"), "pt_sal")
            s = sal[sal.kondisi == best["f1"]].set_index("salience")
            if {"Foreground", "Background"} <= set(s.index):
                kpi_row([(f"{best['f1']} · Foreground", fmt(s.loc["Foreground", m]), f"n = {nint(s.loc['Foreground', 'n'])}", TEAL),
                         (f"{best['f1']} · Background", fmt(s.loc["Background", m]), f"n = {nint(s.loc['Background', 'n'])}", NAVY),
                         ("Selisih (Foreground − Background)", sgn(s.loc["Foreground", m] - s.loc["Background", m]), METRIK_LABEL[m], AMBER)])
                gap()
        sk = optional(load_csv, d, F_SAL_KELAS, ["kategori", "recall_Foreground", "recall_Background", "selisih_fg_bg"])
        if sk is not None:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=sk["kategori"], y=sk["recall_Foreground"], name="Foreground", marker_color=TEAL))
            fig.add_trace(go.Bar(x=sk["kategori"], y=sk["recall_Background"], name="Background", marker_color=NAVY))
            fig.update_layout(barmode="group")
            fig.update_yaxes(title="Recall", range=[0, 1])
            fig.update_xaxes(tickangle=-30)
            show_chart(style(fig, f"Recall per kategori menurut salience ({best['f1']})", 400, "Salience"), "pt_salkelas")
            ok = sk[sk["catatan"].fillna("") == ""] if "catatan" in sk.columns else sk
            st.caption(f"Rata-rata selisih recall (Foreground − Background) pada {len(ok)} kategori dengan n ≥ 30: {sgn(ok['selisih_fg_bg'].mean())}. "
                       f"Foreground lebih tinggi pada {int((sk['selisih_fg_bg'] > 0).sum())} dari {len(sk)} kategori.")
        note("Komposisi kelas berbeda antara Foreground dan Background (misalnya Siren dan Car Horn lebih banyak Background), sehingga selisih accuracy "
             "bukan murni efek salience. Interval bootstrap 95% per fsID untuk selisih accuracy E3-SVM dihitung di Cell 11.2 notebook (hasil cetak: "
             "[+0,080, +0,225]).")
    with t2:
        try:
            sn = load_csv(d, F_SENS, ["kondisi", "acc_penuh", "acc_bersih", "f1m_penuh", "f1m_bersih"])
        except DataError as e:
            missing_info(e)
            return
        fs = optional(load_csv, d, F_FSID)
        if fs is not None and "jumlah_slice" in fs.columns:
            note(f"<b>{len(fs)} fsID</b> muncul di lebih dari satu fold dan memengaruhi <b>{int(fs['jumlah_slice'].sum())} observasi</b>. "
                 f"Pembagian fold resmi tidak diubah; analisis ini hanya sensitivitas dengan mengeluarkan observasi tersebut.")
        sn = sn.set_index("kondisi").reindex([k for k in KONDISI_URUT if k in set(sn.kondisi)]).reset_index()
        m = st.radio("Metrik", ["f1m", "acc"], format_func=lambda x: "Macro F1" if x == "f1m" else "Accuracy", horizontal=True, key="pt_sens")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=sn["kondisi"], y=sn[f"{m}_penuh"], name="Data penuh", marker_color=NAVY,
                             hovertemplate="%{x}<br>Data penuh: %{y:.4f}<extra></extra>"))
        fig.add_trace(go.Bar(x=sn["kondisi"], y=sn[f"{m}_bersih"], name="Tanpa fsID lintas fold", marker_color=TEAL,
                             hovertemplate="%{x}<br>Tanpa fsID lintas fold: %{y:.4f}<extra></extra>"))
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Metrik gabungan OOF", range=[0, 1])
        fig.update_xaxes(tickangle=-35)
        show_chart(style(fig, "Data penuh vs tanpa fsID lintas fold", 400, "Data"), "pt_sens_bar")
        sn["Peringkat penuh"] = sn["f1m_penuh"].rank(ascending=False, method="min").astype(int)
        sn["Peringkat tanpa fsID"] = sn["f1m_bersih"].rank(ascending=False, method="min").astype(int)
        show_table(pd.DataFrame({"Kondisi": sn["kondisi"], "Accuracy penuh": sn["acc_penuh"].map(fmt), "Accuracy tanpa fsID": sn["acc_bersih"].map(fmt),
                                 "Macro F1 penuh": sn["f1m_penuh"].map(fmt), "Macro F1 tanpa fsID": sn["f1m_bersih"].map(fmt),
                                 "Peringkat penuh": sn["Peringkat penuh"], "Peringkat tanpa fsID": sn["Peringkat tanpa fsID"]}))
        naik = int((sn["f1m_bersih"] > sn["f1m_penuh"]).sum())
        st.markdown(f'<div class="insight">Terbaik pada data penuh: <b>{sn.loc[sn.f1m_penuh.idxmax(), "kondisi"]}</b>; terbaik tanpa fsID lintas fold: '
                    f'<b>{sn.loc[sn.f1m_bersih.idxmax(), "kondisi"]}</b>. Setelah observasi dikeluarkan, Macro F1 naik pada {naik} dari {len(sn)} kondisi, '
                    f'sehingga tidak ada indikasi bahwa isu fsID menggelembungkan hasil utama.</div>', unsafe_allow_html=True)


def page_metodologi(ctx: Ctx):
    header("Metodologi dan Keterbatasan", "Rancangan eksperimen sebagaimana didokumentasikan pada notebook.")
    d = ctx.dir
    cfg = optional(load_json, d, F_KONFIG) or MODEL_CONFIG_NOTEBOOK
    st.markdown("### Rancangan eksperimen")
    st.markdown(
        "- **Dataset:** UrbanSound8K, 8.732 audio, 10 kelas, 10 fold resmi. Fold k dipakai sebagai data uji dan sembilan fold lain sebagai data latih.\n"
        "- **Preprocessing:** audio diseragamkan menjadi mono 22.050 Hz tanpa normalisasi amplitudo; audio sangat pendek diberi zero-padding.\n"
        "- **Ekstraksi fitur:** N_FFT 2048, hop length 512, 40 koefisien MFCC; setiap fitur dirangkum dengan mean dan std per audio (90 fitur).\n"
        "- **Standardisasi:** StandardScaler untuk KNN dan SVM, dipasang hanya pada data latih di setiap fold (diuji anti-kebocoran). "
        "Rasio rentang antar fitur mencapai 45.029 : 1.\n"
        "- **Evaluasi:** prediksi out-of-fold untuk seluruh audio; metrik per fold lalu dirata-ratakan, serta metrik gabungan OOF. "
        "Macro F1 menjadi kriteria utama karena kelas tidak seimbang.")
    st.markdown("### Konfigurasi algoritma")
    rows = []
    for m in KODE_MODEL:
        rows.append({"Algoritma": f"{m} · {MODEL_LABEL[m]}", "Pipeline": PIPELINE_TEXT[m],
                     "Parameter": ", ".join(f"{k}={v}" for k, v in cfg.get(m, {}).items())})
    show_table(pd.DataFrame(rows))
    sp = optional(load_csv, d, F_FOLD_SPLIT, ["fold_uji", "n_latih", "n_uji", "fsID_beririsan"])
    if sp is not None:
        st.markdown("### Pembagian fold")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=sp["fold_uji"].astype(str), y=sp["n_uji"], name="Data uji", marker_color=TEAL))
        fig.add_trace(go.Bar(x=sp["fold_uji"].astype(str), y=sp["fsID_beririsan"], name="fsID beririsan (latih ∩ uji)", marker_color=AMBER))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Fold uji")
        fig.update_yaxes(title="Jumlah")
        show_chart(style(fig, "Ukuran data uji dan fsID yang beririsan per iterasi", 360, "Keterangan"), "mt_split")
    st.markdown("### Keterbatasan yang tercatat di notebook")
    st.markdown(
        "- **fsID lintas fold:** sebagian rekaman sumber (fsID) muncul di lebih dari satu fold. Pembagian resmi tidak diubah; dampaknya dianalisis sebagai sensitivitas.\n"
        "- **Pemilihan model:** model terbaik dipilih dari 12 kandidat pada CV yang sama dengan yang dilaporkan, tanpa tuning, sehingga ada bias optimistik kecil.\n"
        "- **Perbedaan antar model teratas kecil** dibanding variasi antar fold; SVM dan RF tidak dapat diklaim berbeda secara pasti.\n"
        "- **Waktu komputasi:** RF memakai 4 core, KNN dan SVM 1 core.\n"
        "- **Fitur spektral** ditambahkan sekaligus, sehingga dampak masing-masing tidak terpisahkan.\n"
        "- **Pola temporal** hilang pada ringkasan mean/std (dugaan, belum diuji).")


# =============================================================================
# 6b. PREDIKSI AUDIO
#     Pengolahan sinyal dan ekstraksi fitur identik dengan notebook (Cell 4.1 dan 5.1).
#     Model dibaca dari file hasil Cell 14.1 (tidak ada training di dashboard).
# =============================================================================
SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MFCC = 22050, 2048, 512, 40
SEGMEN_DETIK, MIN_SEGMEN_DETIK, MAKS_DETIK, MAKS_UKURAN_MB = 4.0, 1.0, 60, 25
F_META = "model_meta.json"
MODEL_FILES = {"E3-SVM": "model_E3_SVM.joblib", "E3-RF": "model_E3_RF.joblib"}

FITUR_MFCC = ([f"mfcc_mean_{i:02d}" for i in range(1, N_MFCC + 1)] + [f"mfcc_std_{i:02d}" for i in range(1, N_MFCC + 1)])
FITUR_TAMBAHAN = ["zcr_mean", "zcr_std", "rms_mean", "rms_std", "centroid_mean", "centroid_std",
                  "bandwidth_mean", "bandwidth_std", "rolloff_mean", "rolloff_std"]
NAMA_FITUR = FITUR_MFCC + FITUR_TAMBAHAN  # 90 fitur, urutan baku notebook


def _librosa():
    try:
        import librosa
        return librosa
    except Exception as e:
        raise DataError(f"Library `librosa` belum terpasang ({e}). Pastikan `librosa` ada di requirements.txt.") from e


def ekstrak_fitur_sinyal(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Satu sinyal mono float32 -> vektor 90 fitur (urutan NAMA_FITUR). Sama dengan Cell 5.1 notebook."""
    librosa = _librosa()
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=sr, n_mels=128)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=N_MFCC)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)
    cen = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    bw = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    rol = librosa.feature.spectral_rolloff(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
    ringkas = []
    for f in (zcr, rms, cen, bw, rol):
        ringkas += [float(f.mean()), float(f.std())]
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), ringkas]).astype(np.float64)


@st.cache_data(show_spinner="Mengekstrak fitur audio...")
def analisis_audio(data: bytes) -> dict:
    """Muat audio (mono, 22.050 Hz, tanpa normalisasi amplitudo), potong per 4 detik, ekstrak 90 fitur per segmen."""
    librosa = _librosa()
    try:
        y, _ = librosa.load(io.BytesIO(data), sr=SAMPLE_RATE, mono=True, duration=MAKS_DETIK + 1)
    except Exception as e:
        raise DataError(f"File audio tidak dapat dibaca ({type(e).__name__}). Gunakan WAV yang valid. Detail: {e}") from e
    if y.size == 0:
        raise DataError("Sinyal audio kosong (0 sampel).")
    if not np.isfinite(y).all():
        raise DataError("Sinyal audio mengandung NaN atau Inf.")
    y = y.astype(np.float32)
    batas = int(MAKS_DETIK * SAMPLE_RATE)
    dipotong = y.size > batas
    y = y[:batas]
    n_seg = int(SEGMEN_DETIK * SAMPLE_RATE)
    if y.size <= n_seg:
        segmen = [(0, y)]
    else:
        segmen = [(i, y[i:i + n_seg]) for i in range(0, y.size, n_seg)]
        if segmen[-1][1].size < MIN_SEGMEN_DETIK * SAMPLE_RATE:  # sisa terlalu pendek dibuang
            segmen = segmen[:-1]
    fitur, mulai, akhir = [], [], []
    for start, seg in segmen:
        mulai.append(start / SAMPLE_RATE)
        akhir.append((start + seg.size) / SAMPLE_RATE)
        if seg.size < N_FFT:  # zero-padding hanya jika lebih pendek dari 1 jendela FFT (seperti notebook)
            seg = np.pad(seg, (0, N_FFT - seg.size), mode="constant")
        v = ekstrak_fitur_sinyal(np.ascontiguousarray(seg, dtype=np.float32))
        if v.shape[0] != len(NAMA_FITUR) or not np.isfinite(v).all():
            raise DataError("Ekstraksi fitur menghasilkan nilai tidak valid (NaN/Inf atau jumlah fitur salah).")
        fitur.append(v)
    # pratinjau gelombang (min/maks per bin agar puncak tetap terlihat)
    n_bin = min(1500, y.size)
    tepi = np.linspace(0, y.size, n_bin + 1, dtype=int)
    mx = np.array([y[a:b].max() if b > a else 0.0 for a, b in zip(tepi[:-1], tepi[1:])])
    mn = np.array([y[a:b].min() if b > a else 0.0 for a, b in zip(tepi[:-1], tepi[1:])])
    return {"fitur": np.vstack(fitur), "mulai": mulai, "akhir": akhir, "dipotong": dipotong,
            "durasi": y.size / SAMPLE_RATE, "senyap": bool(np.max(np.abs(y)) == 0.0), "pendek": bool(y.size < N_FFT),
            "t": (tepi[:-1] + tepi[1:]) / 2 / SAMPLE_RATE, "mx": mx, "mn": mn}


def find_models(d: Path) -> dict:
    out = {}
    for k, fn in MODEL_FILES.items():
        for base in [d, APP_DIR / "model", APP_DIR / "hasil", APP_DIR]:
            if (base / fn).exists():
                out[k] = base / fn
                break
    return out


def load_meta(d: Path) -> dict:
    for base in [d, APP_DIR / "model", APP_DIR / "hasil", APP_DIR]:
        if (base / F_META).exists():
            try:
                return load_json(base, F_META)
            except DataError:
                return {}
    return {}


@st.cache_resource(show_spinner="Memuat model...")
def _load_model(path: str, mtime: float):
    try:
        import joblib
        return joblib.load(path)
    except Exception as e:
        raise DataError(f"Model `{Path(path).name}` tidak dapat dimuat: {e}") from e


def pct(x: float) -> str:
    return f"{x * 100:.1f}%".replace(".", ",")


def skor_model(model, X: np.ndarray):
    """Probabilitas jika model menyediakannya (RF); jika tidak, skor keputusan (SVM, bukan probabilitas)."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)), "proba"
    return np.asarray(model.decision_function(X)), "decision"


def fig_waveform(h: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["t"], y=h["mx"], mode="lines", line=dict(color=TEAL, width=1), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=h["t"], y=h["mn"], mode="lines", line=dict(color=TEAL, width=1), fill="tonexty",
                             fillcolor="rgba(27,153,139,0.35)", showlegend=False, hovertemplate="%{x:.2f} dtk<extra></extra>"))
    for a in h["mulai"][1:]:
        fig.add_vline(x=a, line_dash="dot", line_color=SOFT)
    fig.update_xaxes(title="Waktu (detik)")
    fig.update_yaxes(title="Amplitudo")
    return style(fig, "Bentuk gelombang (garis putus-putus = batas segmen 4 detik)" if len(h["mulai"]) > 1 else "Bentuk gelombang", 260)


def fig_scores(skor: np.ndarray, kelas: list, pred_id: int, jenis: str) -> go.Figure:
    nama = [CLASS_NAMES[c] for c in kelas]
    order = np.argsort(skor)
    is_pct = jenis == "proba"
    fig = go.Figure(go.Bar(
        x=skor[order] * (100 if is_pct else 1), y=[nama[i] for i in order], orientation="h",
        marker_color=[TEAL if kelas[i] == pred_id else SOFT for i in order],
        text=[pct(skor[i]) if is_pct else fmt(skor[i], 3) for i in order], textposition="outside",
        hovertemplate="<b>%{y}</b><br>" + ("Probabilitas: %{x:.1f}%" if is_pct else "Skor keputusan: %{x:.3f}") + "<extra></extra>"))
    fig.update_xaxes(title="Probabilitas kelas (%)" if is_pct else "Skor keputusan SVM (bukan probabilitas)")
    return style(fig, "Skor per kelas", 420)


def fig_segment_heat(skor: np.ndarray, kelas: list, mulai: list, akhir: list, jenis: str) -> go.Figure:
    y = [f"{a:.0f}–{b:.0f} dtk" for a, b in zip(mulai, akhir)]
    fig = go.Figure(go.Heatmap(z=skor, x=[CLASS_NAMES[c] for c in kelas], y=y, colorscale=HEAT_SCALE,
                               text=[[fmt(v, 2) for v in r] for r in skor], texttemplate="%{text}", textfont=dict(size=10, color=NAVY),
                               hovertemplate="Segmen %{y}<br>%{x}: %{z:.3f}<extra></extra>",
                               colorbar=dict(title="Probabilitas" if jenis == "proba" else "Skor", thickness=12)))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(tickangle=-35)
    return style(fig, "Skor per segmen dan kelas", max(280, 38 * len(y) + 140))


def page_prediksi(ctx: Ctx):
    header("Prediksi Audio", "Unggah rekaman suara lingkungan, lalu model yang sudah dilatih mengklasifikasikannya ke salah satu dari 10 kelas UrbanSound8K.")
    models = find_models(ctx.dir)
    if not models:
        st.info(f"File model belum ditemukan. Jalankan Cell 14.1 (`sel_14_1_model_final.py`) di notebook, lalu salin "
                f"{', '.join('`' + v + '`' for v in MODEL_FILES.values())} dan `{F_META}` ke folder `hasil` di samping `app.py`.")
        return
    meta = load_meta(ctx.dir)
    fitur_names = meta.get("fitur") or NAMA_FITUR[:JUMLAH_FITUR["E3"]]
    if not all(n in NAMA_FITUR for n in fitur_names):
        raise DataError(f"`{F_META}`: nama fitur tidak dikenali.")
    ver = (meta.get("versi") or {}).get("scikit-learn")
    if ver:
        try:
            import sklearn
            if sklearn.__version__ != ver:
                note(f"Model dilatih dengan scikit-learn {ver}, sedangkan server memakai {sklearn.__version__}. "
                     f"Samakan versinya di requirements.txt agar model terbaca benar.", "caution")
        except Exception:
            pass

    c1, c2 = st.columns([3, 2])
    up = c1.file_uploader("Unggah file audio (WAV disarankan)", type=["wav", "flac", "ogg", "mp3"], key="pr_upload",
                          help=f"Maksimal {MAKS_UKURAN_MB} MB. Audio lebih panjang dari 4 detik dianalisis per segmen 4 detik (maks {MAKS_DETIK} detik).")
    key = c2.selectbox("Model", list(models), key="pr_model",
                       format_func=lambda k: f"{k} · {MODEL_LABEL[k.split('-')[1]]}")
    note("Model dilatih pada klip UrbanSound8K (maksimal 4 detik, 22.050 Hz mono) dengan fitur E3 (MFCC + ZCR + RMS). "
         "Audio lebih panjang dibagi menjadi segmen 4 detik, lalu skornya dirata-ratakan.")
    if up is None:
        st.info("Unggah file audio untuk memulai prediksi.")
        return
    data = up.getvalue()
    if len(data) > MAKS_UKURAN_MB * 1024 * 1024:
        st.error(f"Ukuran file {len(data) / 1024 ** 2:.1f} MB melebihi batas {MAKS_UKURAN_MB} MB.")
        return
    st.audio(data)
    try:
        h = analisis_audio(data)
    except DataError as e:
        st.error(str(e))
        return
    if h["senyap"]:
        note("Audio ini senyap total, sehingga prediksi tidak bermakna.", "caution")
    if h["pendek"]:
        note("Audio lebih pendek dari satu jendela FFT (93 ms) dan diberi zero-padding seperti pada notebook.", "caution")
    if h["dipotong"]:
        note(f"Audio lebih panjang dari {MAKS_DETIK} detik; hanya {MAKS_DETIK} detik pertama yang dianalisis.", "caution")

    model = _load_model(str(models[key]), models[key].stat().st_mtime)
    idx = [NAMA_FITUR.index(n) for n in fitur_names]
    X = h["fitur"][:, idx]
    n_in = getattr(model, "n_features_in_", X.shape[1])
    if n_in != X.shape[1]:
        raise DataError(f"Model mengharapkan {n_in} fitur, tetapi `{F_META}`/ekstraksi menghasilkan {X.shape[1]}.")
    skor, jenis = skor_model(model, X)
    kelas = [int(c) for c in model.classes_]
    label_seg = model.predict(X)
    if len(X) == 1:
        skor_all, pred_id = skor[0], int(label_seg[0])
    else:
        skor_all = skor.mean(axis=0)
        pred_id = kelas[int(np.argmax(skor_all))]
    nama_pred = CLASS_NAMES[pred_id]
    nilai = skor_all[kelas.index(pred_id)]

    cms = optional(load_cms, ctx.dir)
    prec = rec = None
    tertukar = None
    if cms and key in cms:
        rep = class_report(cms[key]).set_index("Kelas")
        prec, rec = rep.loc[nama_pred, "Precision"], rep.loc[nama_pred, "Recall"]
        kol = cms[key][:, pred_id].copy()
        kol[pred_id] = 0
        if kol.sum() > 0:
            tertukar = (CLASS_NAMES[int(kol.argmax())], int(kol.max()), int(cms[key][:, pred_id].sum()))
    gap()
    kpi_row([("Kelas prediksi", nama_pred, f"model {key}", TEAL),
             ("Probabilitas" if jenis == "proba" else "Skor keputusan", pct(nilai) if jenis == "proba" else fmt(nilai, 3),
              "estimasi RF, tidak terkalibrasi" if jenis == "proba" else "skor SVM (maks ≈ 9), bukan probabilitas", TEAL),
             ("Precision kelas ini (validasi)", fmt(prec, 3) if prec is not None else "–", "jika model memprediksi kelas ini", AMBER),
             ("Recall kelas ini (validasi)", fmt(rec, 3) if rec is not None else "–", "dari audio kelas ini yang terdeteksi", AMBER),
             ("Audio dianalisis", f"{h['durasi']:.1f} dtk", f"{len(X)} segmen", SOFT)])
    gap()
    if tertukar:
        st.markdown(f'<div class="insight">Pada validasi silang {key}, ketika model memprediksi <b>{nama_pred}</b>, kesalahan paling sering berasal dari '
                    f'audio <b>{tertukar[0]}</b> ({tertukar[1]} dari {nint(tertukar[2])} prediksi {nama_pred}).</div>', unsafe_allow_html=True)
    a, b = st.columns([3, 2])
    with a:
        show_chart(fig_scores(skor_all, kelas, pred_id, jenis), "pr_scores")
        if jenis == "decision":
            st.caption("Skor SVM = jumlah kemenangan one-vs-one (maksimum 9 dari 9 lawan) ditambah koreksi margin kecil. "
                       "Nilainya menunjukkan urutan kelas, bukan peluang. Pilih E3-RF jika membutuhkan probabilitas.")
    with b:
        top = np.argsort(skor_all)[::-1][:3]
        st.markdown("**Tiga kelas teratas**")
        show_table(pd.DataFrame({"Kelas": [CLASS_NAMES[kelas[i]] for i in top],
                                 ("Probabilitas" if jenis == "proba" else "Skor keputusan"):
                                     [pct(skor_all[i]) if jenis == "proba" else fmt(skor_all[i], 3) for i in top]}))
        R = optional(load_ringkas, ctx.dir)
        if R is not None and key in set(R["kondisi"]):
            r = R[R["kondisi"] == key].iloc[0]
            note(f"<b>Seberapa andal model ini?</b> Pada validasi silang 10 fold, {key} mencapai Accuracy {pm(r['accuracy_mean'], r['accuracy_std'], 3)} "
                 f"dan Macro F1 {pm(r['f1_macro_mean'], r['f1_macro_std'], 3)}. Prediksi tetap bisa keliru, terutama pada kelas yang mirip.", "caution")
    if len(X) > 1:
        show_chart(fig_segment_heat(skor, kelas, h["mulai"], h["akhir"], jenis), "pr_seg")
        show_table(pd.DataFrame({"Segmen": [f"{a_:.0f}–{b_:.0f} dtk" for a_, b_ in zip(h["mulai"], h["akhir"])],
                                 "Prediksi": [CLASS_NAMES[int(v)] for v in label_seg]}))
    show_chart(fig_waveform(h), "pr_wave")


# =============================================================================
# 7. APLIKASI
# =============================================================================
PAGES = {
    "Ringkasan": page_ringkasan,
    "Prediksi Audio": page_prediksi,
    "Dataset dan Fitur": page_dataset,
    "Perbandingan Model": page_perbandingan,
    "Pengaruh Kombinasi Fitur": page_fitur,
    "Analisis per Kelas": page_kelas,
    "Performa per Fold": page_fold,
    "Waktu Komputasi": page_waktu,
    "Pengaruh Noise": page_noise,
    "Analisis Tambahan": page_tambahan,
    "Metodologi dan Keterbatasan": page_metodologi,
}
FILTER_PAGES = {"Perbandingan Model", "Pengaruh Kombinasi Fitur", "Performa per Fold", "Waktu Komputasi", "Ringkasan", "Analisis per Kelas"}


def sidebar() -> tuple[str, Ctx]:
    sb = st.sidebar
    sb.markdown('<div class="brand"><b>Klasifikasi Suara Lingkungan</b><span>UrbanSound8K · KNN · SVM · Random Forest</span></div>',
                unsafe_allow_html=True)
    page = sb.radio("Navigasi", list(PAGES), label_visibility="collapsed", key="nav")
    sb.divider()
    sb.markdown("**Filter**")
    models = sb.multiselect("Algoritma", KODE_MODEL, default=KODE_MODEL, format_func=lambda m: f"{m} · {MODEL_LABEL[m]}", key="f_model")
    scen = sb.multiselect("Kombinasi fitur", KODE_SKENARIO, default=KODE_SKENARIO, format_func=lambda s: SKENARIO_PENDEK[s], key="f_scen")
    sb.caption("Filter berlaku pada grafik dan tabel perbandingan di halaman yang memakainya." if page in FILTER_PAGES
               else "Halaman ini tidak memakai filter algoritma dan kombinasi fitur.")
    with sb.expander("Sumber data"):
        upload_widget("up_side")
        path = st.text_input("Folder file hasil notebook", value="", placeholder="mis. ./hasil", key="f_path",
                             help="Kosongkan untuk mencari otomatis di ./hasil, ./data, atau folder app.py.")
    d = find_data_dir(path)
    sb.caption(f"Data: `{d}`")
    return page, Ctx(d, [m for m in KODE_MODEL if m in models], [s for s in KODE_SKENARIO if s in scen])


def show_setup_guide(d: Path):
    st.markdown("# Dashboard Klasifikasi Suara Lingkungan")
    st.info("Unggah file hasil eksperimen notebook untuk memulai. Dashboard hanya membaca file hasil dari notebook "
            "`Kelompok14_TugasWeek13.ipynb` dan tidak melatih ulang model.")
    upload_widget("up_main")
    st.markdown(
        "**Cara termudah:** unggah `paket_hasil_penelitian.zip` (Cell 12.1), atau pilih semua file di folder `hasil`. "
        "Untuk halaman Prediksi Audio, tambahkan juga `model_E3_SVM.joblib`, `model_E3_RF.joblib`, dan `model_meta.json` dari Cell 14.1.\n\n"
        f"**File wajib:** `{F_RINGKAS}`, `{F_FOLD}`. File lain bersifat opsional dan mengaktifkan halaman terkait "
        f"(`{F_CM_NPZ}` atau `{F_OOF}`, `{F_EFEK}`, `{F_TERBAIK}`, `{F_SAL_KONDISI}`, `{F_SAL_KELAS}`, `{F_SENS}`, "
        f"`{F_PASANGAN}`, `distribusi_*.csv`, `bagian11B_*.csv`, `{F_FITUR}`).\n\n"
        f"Alternatif: letakkan file di folder `hasil` di samping `app.py`, atau isi path-nya pada sidebar → *Sumber data*. "
        f"(Folder yang dicari saat ini: `{d}`.)")
    st.caption("File yang diunggah disimpan sementara di server dan dipakai bersama oleh semua pengunjung. "
               "Jika aplikasi restart atau tidur, unggah ulang.")


def main():
    st.set_page_config(page_title="Dashboard Klasifikasi Suara Lingkungan", page_icon="🔊", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    page, ctx = sidebar()
    if not (ctx.dir / F_RINGKAS).exists() or not (ctx.dir / F_FOLD).exists():
        show_setup_guide(ctx.dir)
        return
    try:
        PAGES[page](ctx)
    except DataError as e:
        st.error(f"Data tidak dapat ditampilkan: {e}")
    except Exception as e:  # tampilkan galat tanpa menghentikan navigasi
        st.error(f"Terjadi kesalahan saat menampilkan halaman '{page}': {e}")
        st.exception(e)


if __name__ == "__main__":
    main()
