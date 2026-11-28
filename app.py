import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="H5 Carotid Plaque Risk Prediction System | Wendy Hsu's Lab, NHRI",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# CUSTOM CSS: BILINGUAL TYPOGRAPHY (LARGER ENGLISH + PAIRED TRADITIONAL CHINESE)
# =============================================================================
st.markdown(
    """
    <style>
    /* Global bilingual typography scale: English larger, Chinese clean & paired */
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Inter", "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", sans-serif;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0b1f35 0%, #153658 62%, #134e4a 100%);
        color: #ffffff;
        padding: 1.45rem 1.7rem;
        border-radius: 14px;
        border-bottom: 4px solid #0d9488;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.08);
    }
    .hero-en-title {
        font-size: 1.72rem;
        font-weight: 800;
        line-height: 1.25;
        letter-spacing: -0.01em;
        color: #ffffff;
        margin-bottom: 0.25rem;
    }
    .hero-zh-title {
        font-size: 1.12rem;
        font-weight: 600;
        color: #cbd5e1;
        margin-bottom: 0.65rem;
    }
    .hero-credit {
        display: inline-block;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(153, 246, 228, 0.45);
        color: #99f6e4;
        font-size: 0.96rem;
        font-weight: 700;
        padding: 0.34rem 0.85rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-sub {
        font-size: 0.90rem;
        color: #e2e8f0;
        line-height: 1.45;
    }

    /* KPI Cards (No truncation, larger English + paired Chinese) */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.85rem;
        margin-bottom: 1.05rem;
    }
    @media (max-width: 1100px) {
        .kpi-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    @media (max-width: 600px) {
        .kpi-grid {
            grid-template-columns: 1fr;
        }
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .kpi-label-en {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0f2942;
        line-height: 1.25;
    }
    .kpi-label-zh {
        font-size: 0.78rem;
        font-weight: 500;
        color: #64748b;
        margin-bottom: 0.45rem;
    }
    .kpi-val-main {
        font-size: 1.68rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
        margin-bottom: 0.25rem;
    }
    .kpi-sub-en {
        font-size: 0.88rem;
        font-weight: 700;
        line-height: 1.25;
    }
    .kpi-sub-zh {
        font-size: 0.78rem;
        font-weight: 500;
        margin-top: 1px;
    }
    .txt-danger { color: #b91c1c; }
    .txt-safe { color: #0f766e; }
    .txt-neutral { color: #334155; }

    /* Bilingual Alert Boxes */
    .alert-box-danger {
        background: #fef2f2;
        border: 1.5px solid #fca5a5;
        border-left: 6px solid #dc2626;
        border-radius: 10px;
        padding: 1.0rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .alert-box-warn {
        background: #fffbeb;
        border: 1.5px solid #fcd34d;
        border-left: 6px solid #d97706;
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .alert-box-safe {
        background: #f0fdfa;
        border: 1.5px solid #99f6e4;
        border-left: 6px solid #0d9488;
        border-radius: 10px;
        padding: 1.0rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .alert-en-head {
        font-size: 1.06rem;
        font-weight: 800;
        margin-bottom: 0.15rem;
    }
    .alert-zh-head {
        font-size: 0.90rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .alert-en-body {
        font-size: 0.96rem;
        color: #1e293b;
        line-height: 1.5;
        margin-bottom: 0.35rem;
    }
    .alert-zh-body {
        font-size: 0.84rem;
        color: #475569;
        line-height: 1.5;
    }

    /* Section & Chart Bilingual Headers */
    .sec-en {
        font-size: 1.08rem;
        font-weight: 800;
        color: #0f2942;
        margin-top: 0.35rem;
    }
    .sec-zh {
        font-size: 0.84rem;
        color: #64748b;
        margin-bottom: 0.45rem;
    }

    /* Sidebar widget label enhancements */
    div[data-testid="stSidebar"] label p {
        font-size: 0.96rem !important;
        font-weight: 700 !important;
        color: #0f2942 !important;
    }

    /* Footer */
    .app-footer {
        margin-top: 1.8rem;
        padding: 1.0rem 1.2rem;
        background: #f8fafc;
        border-top: 2px solid #cbd5e1;
        border-radius: 10px;
        text-align: center;
    }
    .footer-credit {
        font-size: 1.0rem;
        font-weight: 800;
        color: #0f2942;
    }
    .footer-note {
        font-size: 0.84rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =============================================================================
# EXACT PANEL E MODEL PARAMETERS (Derived from Discovery Cohort, N = 154)
# Order: [Intercept, Age (years), Sex (Male=1, Female=0), SBP (mmHg), HDL-C (mg/dL), H5 (%)]
# =============================================================================
BETA = np.array([
    -7.956963268596255,
     0.07185349322387986,
     1.1831031927309272,
     0.023893089999948804,
    -0.033910496704635654,
     0.2498033340883207,
], dtype=float)

COV_MATRIX = np.array([
    [ 3.6193302187996315e+00, -1.8907932248296754e-02, -3.6748403126980510e-01, -1.1511693988491284e-02, -9.8999174652810060e-03, -3.9341348242049226e-02],
    [-1.8907932248296552e-02,  3.2672188546280770e-04,  2.2331055928079616e-03, -1.1459447159032978e-06, -4.3619455411637220e-05,  3.1415437547826296e-05],
    [-3.6748403126980590e-01,  2.2331055928079650e-03,  2.1915843640544386e-01, -1.4042447320916410e-04,  2.0098702221538513e-03,  2.7058108387649268e-03],
    [-1.1511693988491232e-02, -1.1459447159023071e-06, -1.4042447320917616e-04,  8.6525151855548040e-05, -6.4102643358295310e-06, -5.8874502988474500e-05],
    [-9.8999174652814200e-03, -4.3619455411635950e-05,  2.0098702221538725e-03, -6.4102643358272780e-06,  2.8103750397204400e-04, -3.3476374487176770e-04],
    [-3.9341348242048620e-02,  3.1415437547821905e-05,  2.7058108387648830e-03, -5.8874502988476085e-05, -3.3476374487176970e-04,  1.9045932283878644e-02],
], dtype=float)

COHORT_MEANS = {
    "age": 57.01298701298701,
    "sex": 0.6103896103896104,
    "sbp": 137.16883116883116,
    "hdl": 48.55194805194805,
    "h5":  3.1103246753246756,
}

COHORT_BOUNDS = {
    "age": (21.0, 85.0),
    "sbp": (75.0, 216.0),
    "hdl": (24.0, 104.0),
    "h5":  (1.31, 8.79),
}

Z_95 = 1.959963984540054
YOUDEN_CUTOFF = 0.441160
H5_THRESHOLD = 3.3
HDL_MMOL_FACTOR = 38.67

PRESETS = {
    "blindspot": {"age": 65, "sex": 1, "sbp": 140, "hdl": 60.0, "h5": 4.40},
    "low":       {"age": 41, "sex": 0, "sbp": 105, "hdl": 56.0, "h5": 2.08},
    "median":    {"age": 59, "sex": 1, "sbp": 135, "hdl": 46.0, "h5": 2.66},
    "high":      {"age": 73, "sex": 1, "sbp": 153, "hdl": 43.0, "h5": 6.58},
}


# =============================================================================
# CORE STATISTICAL ENGINE
# =============================================================================
def inv_logit(z):
    z_arr = np.asarray(z, dtype=float)
    pos = z_arr >= 0
    out = np.empty_like(z_arr, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    ez = np.exp(z_arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return float(out) if np.ndim(z) == 0 else out


def predict_panel_e(age: float, sex: int, sbp: float, hdl_mgdl: float, h5: float) -> dict:
    """Compute exact predicted probability and logit-transformed 95% CI."""
    x = np.array([1.0, float(age), float(sex), float(sbp), float(hdl_mgdl), float(h5)], dtype=float)
    eta = float(x @ BETA)
    var_eta = float(x @ COV_MATRIX @ x)
    se_eta = float(np.sqrt(max(0.0, var_eta)))

    prob = inv_logit(eta)
    ci_low = inv_logit(eta - Z_95 * se_eta)
    ci_high = inv_logit(eta + Z_95 * se_eta)

    if prob < 0.25:
        tier_en, tier_zh = "Low Risk (<25.0%)", "低預測風險層"
        cohort_rate = "12.7% (8/63)"
    elif prob < YOUDEN_CUTOFF:
        tier_en, tier_zh = "Moderate Risk (25.0–44.0%)", "中度風險層"
        cohort_rate = "32.1% (9/28)"
    else:
        tier_en, tier_zh = "Elevated Risk (≥44.1% Cutoff)", "高預測風險層（達 Youden 切點）"
        cohort_rate = "66.7% (42/63)"

    return {
        "eta": eta,
        "se_eta": se_eta,
        "prob": prob,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "youden_pos": bool(prob >= YOUDEN_CUTOFF),
        "h5_alert": bool(h5 > H5_THRESHOLD),
        "hdl_blindspot": bool(h5 > H5_THRESHOLD and hdl_mgdl >= 50.0),
        "tier_en": tier_en,
        "tier_zh": tier_zh,
        "cohort_rate": cohort_rate,
    }


def score_batch_dataframe(df_in: pd.DataFrame) -> pd.DataFrame:
    """Vectorized scoring for batch CSV/Excel uploads."""
    col_map = {str(c).strip().lower(): c for c in df_in.columns}

    def find_col(candidates):
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        raise KeyError(f"Missing required column. Expected one of: {candidates}")

    c_age = find_col(["age", "年齡"])
    c_sex = find_col(["sex", "gender", "性別"])
    c_sbp = find_col(["sbp", "systolic_bp", "收縮壓"])
    c_hdl = find_col(["hdl", "hdl-c", "hdl_c", "hdlc"])
    c_h5  = find_col(["h5", "h5%", "h5_pct"])

    age_v = pd.to_numeric(df_in[c_age], errors="coerce").values
    raw_sex = df_in[c_sex].astype(str).str.strip().str.lower()
    sex_v = np.where(
        raw_sex.isin(["1", "1.0", "male", "m", "男", "男性"]), 1.0,
        np.where(raw_sex.isin(["0", "0.0", "female", "f", "女", "女性"]), 0.0, np.nan)
    )
    sbp_v = pd.to_numeric(df_in[c_sbp], errors="coerce").values
    hdl_v = pd.to_numeric(df_in[c_hdl], errors="coerce").values
    h5_v  = pd.to_numeric(df_in[c_h5], errors="coerce").values

    X_mat = np.column_stack([np.ones(len(df_in)), age_v, sex_v, sbp_v, hdl_v, h5_v])
    eta = X_mat @ BETA
    var_eta = np.einsum("ij,jk,ik->i", X_mat, COV_MATRIX, X_mat)
    se_eta = np.sqrt(np.maximum(0.0, var_eta))

    prob = inv_logit(eta)
    ci_low = inv_logit(eta - Z_95 * se_eta)
    ci_high = inv_logit(eta + Z_95 * se_eta)

    out = df_in.copy()
    out["Pred_Plaque_Prob_Pct"] = np.round(prob * 100.0, 2)
    out["CI95_Low_Pct"] = np.round(ci_low * 100.0, 2)
    out["CI95_High_Pct"] = np.round(ci_high * 100.0, 2)
    out["Youden_44.1Pct_Screen"] = np.where(
        np.isnan(prob), "Invalid Input",
        np.where(prob >= YOUDEN_CUTOFF, "Positive (High Risk)", "Negative (<44.1%)")
    )
    out["H5_gt_3.3Pct_Alert"] = np.where(
        np.isnan(h5_v), "Invalid Input",
        np.where(h5_v > H5_THRESHOLD, "ALERT (H5 > 3.3%)", "Sub-threshold (<= 3.3%)")
    )
    out["High_HDL_Blind_Spot"] = np.where(
        (h5_v > H5_THRESHOLD) & (hdl_v >= 50.0), "Yes (HDL>=50 & H5>3.3%)", "No"
    )
    return out


# =============================================================================
# MATPLOTLIB VISUALIZATION HELPERS (CRISP LARGE ENGLISH LABELS FOR LINUX CLOUD)
# =============================================================================
def plot_h5_dose_response(age: float, sex: int, sbp: float, hdl_mgdl: float, h5: float, res: dict):
    h5_max = max(10.0, float(np.ceil(h5 + 0.8)))
    h5_grid = np.linspace(0.5, h5_max, 120)

    X_grid = np.column_stack([
        np.ones_like(h5_grid),
        np.full_like(h5_grid, age),
        np.full_like(h5_grid, sex),
        np.full_like(h5_grid, sbp),
        np.full_like(h5_grid, hdl_mgdl),
        h5_grid,
    ])
    eta_g = X_grid @ BETA
    se_g = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", X_grid, COV_MATRIX, X_grid)))
    p_g = inv_logit(eta_g) * 100.0
    lo_g = inv_logit(eta_g - Z_95 * se_g) * 100.0
    hi_g = inv_logit(eta_g + Z_95 * se_g) * 100.0

    fig, ax = plt.subplots(figsize=(6.1, 3.9), dpi=170)
    ax.axvspan(H5_THRESHOLD, h5_max, color="#fef2f2", alpha=0.85, zorder=0)
    ax.fill_between(h5_grid, lo_g, hi_g, color="#0f2942", alpha=0.14, label="95% Confidence Interval", zorder=2)
    ax.plot(h5_grid, p_g, color="#0f2942", linewidth=2.3, label="Panel E Logistic Model", zorder=3)

    ax.axvline(H5_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.4, zorder=4)
    ax.text(H5_THRESHOLD + 0.14, 93, "Pathological Cutoff: H5 = 3.3%", color="#b91c1c", fontsize=9.2, fontweight="bold")

    ax.axhline(YOUDEN_CUTOFF * 100.0, color="#64748b", linestyle=":", linewidth=1.3, zorder=4)
    ax.text(h5_max - 0.15, YOUDEN_CUTOFF * 100.0 + 2.5, "Youden Cutoff: 44.1%", color="#475569",
            fontsize=8.8, fontweight="bold", ha="right")

    pt_col = "#dc2626" if h5 > H5_THRESHOLD else "#0f766e"
    ax.errorbar(
        [h5], [res["prob"] * 100.0],
        yerr=[[res["prob"] * 100.0 - res["ci_low"] * 100.0], [res["ci_high"] * 100.0 - res["prob"] * 100.0]],
        fmt="o", color=pt_col, markersize=7.5, capsize=4.5, linewidth=2.0, zorder=5,
        label=f"Current Subject: {res['prob']*100:.1f}%",
    )

    ax.set_xlim(0.5, h5_max)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Electronegative HDL H5 (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Predicted Plaque Probability (%)", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="both", labelsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, fontsize=8.8)
    fig.tight_layout()
    return fig


def plot_contributions(age: float, sex: int, sbp: float, hdl_mgdl: float, h5: float):
    labels = ["Age", "Sex", "SBP", "HDL-C", "H5 (%)"]
    shifts = np.array([
        BETA[1] * (age - COHORT_MEANS["age"]),
        BETA[2] * (sex - COHORT_MEANS["sex"]),
        BETA[3] * (sbp - COHORT_MEANS["sbp"]),
        BETA[4] * (hdl_mgdl - COHORT_MEANS["hdl"]),
        BETA[5] * (h5 - COHORT_MEANS["h5"]),
    ])

    fig, ax = plt.subplots(figsize=(5.1, 3.9), dpi=170)
    y_pos = np.arange(len(labels))
    colors = ["#dc2626" if v >= 0 else "#0f766e" for v in shifts]
    ax.barh(y_pos, shifts, color=colors, height=0.54, alpha=0.88)
    ax.axvline(0.0, color="#334155", linewidth=1.2)

    max_abs = max(1.15, float(np.max(np.abs(shifts))) * 1.30)
    ax.set_xlim(-max_abs, max_abs)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Centered Log-Odds Shift vs. Cohort Mean", fontsize=10.2, fontweight="bold")
    ax.tick_params(axis="x", labelsize=9.5)

    for idx, val in enumerate(shifts):
        offset = max_abs * 0.035 if val >= 0 else -max_abs * 0.035
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=9.5, fontweight="bold", color=colors[idx])

    ax.grid(True, axis="x", linestyle=":", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


# =============================================================================
# SESSION STATE INITIALIZATION
# =============================================================================
if "age" not in st.session_state:
    st.session_state.age = 65
    st.session_state.sex = 1
    st.session_state.sbp = 140
    st.session_state.hdl_mgdl = 60.0
    st.session_state.h5 = 4.40


def load_preset(preset_key: str):
    p = PRESETS[preset_key]
    st.session_state.age = p["age"]
    st.session_state.sex = p["sex"]
    st.session_state.sbp = p["sbp"]
    st.session_state.hdl_mgdl = p["hdl"]
    st.session_state.h5 = p["h5"]


# =============================================================================
# SIDEBAR CONTROLS (BILINGUAL ENGLISH-PROMINENT + TRADITIONAL CHINESE)
# =============================================================================
with st.sidebar:
    st.markdown(
        """
        <div style="background:#0f2942;color:#ffffff;padding:0.75rem 0.85rem;border-radius:10px;margin-bottom:0.75rem;border-left:4px solid #0d9488;">
            <div style="font-size:0.96rem;font-weight:800;line-height:1.3;">Wendy Hsu's Lab at NHRI, Taiwan</div>
            <div style="font-size:0.76rem;color:#99f6e4;margin-top:2px;">國家衛生研究院 許文俐實驗室</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Illustrative Clinical Profiles**  \n<span style='font-size:0.82rem;color:#64748b;'>臨床代表性個案範例快速帶入</span>", unsafe_allow_html=True)
    c_p1, c_p2 = st.columns(2)
    with c_p1:
        if st.button("Low Risk\n低風險範例", use_container_width=True):
            load_preset("low")
        if st.button("Cohort Median\n世代中位數", use_container_width=True):
            load_preset("median")
    with c_p2:
        if st.button("HDL Blind Spot\n高 HDL 盲區", use_container_width=True):
            load_preset("blindspot")
        if st.button("Elevated H5\nH5 顯著升高", use_container_width=True):
            load_preset("high")

    st.markdown("---")
    st.markdown("**Subject Parameters**  \n<span style='font-size:0.82rem;color:#64748b;'>輸入受試者臨床與生化指標</span>", unsafe_allow_html=True)

    age = st.number_input(
        "Age (years) ｜ 年齡（歲）",
        min_value=18, max_value=95, value=int(st.session_state.age), step=1,
        help="Discovery cohort range: 21–85 years (探索世代範圍：21–85 歲)",
    )
    st.session_state.age = age

    sex_label = st.radio(
        "Biological Sex ｜ 生理性別",
        options=[1, 0],
        index=0 if st.session_state.sex == 1 else 1,
        format_func=lambda v: "Male (男性)" if v == 1 else "Female (女性)",
        horizontal=True,
    )
    st.session_state.sex = sex_label

    sbp = st.number_input(
        "Systolic BP (SBP, mmHg) ｜ 收縮壓",
        min_value=70, max_value=240, value=int(st.session_state.sbp), step=1,
        help="Discovery cohort range: 75–216 mmHg (探索世代範圍：75–216 mmHg)",
    )
    st.session_state.sbp = sbp

    hdl_unit = st.selectbox("HDL-C Unit ｜ 高密度脂蛋白單位", options=["mg/dL", "mmol/L"], index=0)
    if hdl_unit == "mg/dL":
        hdl_val = st.number_input(
            "HDL-C (mg/dL) ｜ 高密度脂蛋白膽固醇",
            min_value=15.0, max_value=140.0, value=float(round(st.session_state.hdl_mgdl, 1)), step=1.0,
            help="Discovery cohort range: 24–104 mg/dL (探索世代範圍：24–104 mg/dL)",
        )
        hdl_mgdl = float(hdl_val)
    else:
        hdl_mmol_default = round(st.session_state.hdl_mgdl / HDL_MMOL_FACTOR, 2)
        hdl_val = st.number_input(
            "HDL-C (mmol/L) ｜ 高密度脂蛋白膽固醇",
            min_value=0.40, max_value=3.60, value=float(hdl_mmol_default), step=0.05,
            help="1 mmol/L = 38.67 mg/dL (Discovery range: 0.62–2.69 mmol/L)",
        )
        hdl_mgdl = float(hdl_val) * HDL_MMOL_FACTOR
    st.session_state.hdl_mgdl = hdl_mgdl

    h5 = st.number_input(
        "Electronegative HDL H5 (%) ｜ 電負性 HDL H5 比例",
        min_value=0.50, max_value=15.00, value=float(st.session_state.h5), step=0.05, format="%.2f",
        help="Pathological threshold: H5 > 3.3% (Discovery range: 1.31–8.79%)",
    )
    st.session_state.h5 = h5


# =============================================================================
# MAIN HERO HEADER (BILINGUAL + EXPLICIT LAB ATTRIBUTION)
# =============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-en-title">Electronegative HDL H5 Subclinical Carotid Plaque Risk Prediction System</div>
        <div class="hero-zh-title">電負性高密度脂蛋白 H5 亞臨床頸動脈斑塊風險預測系統</div>
        <div class="hero-credit">Built and processed into this online predictions system by Wendy Hsu's Lab at NHRI, Taiwan.</div>
        <div class="hero-sub">
            Multivariable Biochemical Logistic Regression Model (Discovery Cohort N = 154; Figure 2, Panel E) &mdash; Real-time individual 95% confidence interval estimation &amp; pathological H5 &gt; 3.3% threshold alerting.<br/>
            <span style="font-size:0.82rem;color:#cbd5e1;">基於無症狀探索世代（N = 154；Figure 2 Panel E 多變量邏輯斯迴歸生化模型）｜即時運算個體 95% 信賴區間與 H5 &gt; 3.3% 病理閾值臨床警示</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_method = st.tabs([
    "Single-Patient Risk Assessment ｜ 單一個案風險判定",
    "Batch Cohort Screening (CSV / Excel) ｜ 批次名單篩檢",
    "Model Specification & Validation ｜ 模型公式與驗證指標",
])

# -----------------------------------------------------------------------------
# TAB 1: SINGLE-PATIENT ASSESSMENT
# -----------------------------------------------------------------------------
with tab_single:
    res = predict_panel_e(age, sex_label, sbp, hdl_mgdl, h5)

    # Extrapolation warning if outside discovery cohort bounds
    out_bounds = []
    if not (COHORT_BOUNDS["age"][0] <= age <= COHORT_BOUNDS["age"][1]):
        out_bounds.append("Age (年齡)")
    if not (COHORT_BOUNDS["sbp"][0] <= sbp <= COHORT_BOUNDS["sbp"][1]):
        out_bounds.append("SBP (收縮壓)")
    if not (COHORT_BOUNDS["hdl"][0] <= hdl_mgdl <= COHORT_BOUNDS["hdl"][1]):
        out_bounds.append("HDL-C")
    if not (COHORT_BOUNDS["h5"][0] <= h5 <= COHORT_BOUNDS["h5"][1]):
        out_bounds.append("H5 (%)")

    if out_bounds:
        st.warning(
            f"**Extrapolation Note:** Input parameter(s) **{', '.join(out_bounds)}** lie outside the observed discovery cohort range; interpret predicted probability and 95% CI cautiously.  \n"
            f"外推範圍提醒：輸入參數超出探索世代觀測範圍，請審慎解讀預測機率與 95% 信賴區間。"
        )

    # Custom Bilingual KPI Cards (Zero truncation, larger English + paired Chinese)
    tier_cls = "txt-danger" if res["youden_pos"] else "txt-safe"
    screen_en = "Positive (Ultrasound Warranted)" if res["youden_pos"] else "Negative (Below 44.1% Cutoff)"
    screen_zh = "陽性（建議安排頸動脈超音波）" if res["youden_pos"] else "陰性（低於最佳篩檢切點）"
    screen_cls = "txt-danger" if res["youden_pos"] else "txt-safe"

    h5_stat_en = "ALERT: Exceeds 3.3% Cutoff" if res["h5_alert"] else "Sub-Threshold (≤ 3.3%)"
    h5_stat_zh = "觸發 H5 > 3.3% 病理閾值警示" if res["h5_alert"] else "低於 3.3% 病理反曲閾值"
    h5_cls = "txt-danger" if res["h5_alert"] else "txt-safe"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label-en">Predicted Plaque Probability</div>
                <div class="kpi-label-zh">亞臨床頸動脈斑塊預測機率</div>
                <div class="kpi-val-main">{res['prob']*100:.1f}%</div>
                <div class="kpi-sub-en {tier_cls}">{res['tier_en']}</div>
                <div class="kpi-sub-zh {tier_cls}">{res['tier_zh']}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label-en">Exact Individual 95% CI</div>
                <div class="kpi-label-zh">個體 95% 信賴區間（Logit 精確法）</div>
                <div class="kpi-val-main">{res['ci_low']*100:.1f}% &ndash; {res['ci_high']*100:.1f}%</div>
                <div class="kpi-sub-en txt-neutral">Logit &eta; = {res['eta']:+.2f} &plusmn; {res['se_eta']:.2f}</div>
                <div class="kpi-sub-zh txt-neutral">線性預測值 &eta; &plusmn; 標準誤 SE</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label-en">Youden Cutoff Triage (44.1%)</div>
                <div class="kpi-label-zh">最佳篩檢切點（44.1%）判定</div>
                <div class="kpi-val-main" style="font-size:1.32rem;padding-top:0.15rem;">
                    <span class="{screen_cls}">{"POSITIVE" if res["youden_pos"] else "NEGATIVE"}</span>
                </div>
                <div class="kpi-sub-en {screen_cls}">{screen_en}</div>
                <div class="kpi-sub-zh {screen_cls}">{screen_zh}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label-en">Electronegative H5 Status</div>
                <div class="kpi-label-zh">H5 病理閾值（3.3%）狀態</div>
                <div class="kpi-val-main"><span class="{h5_cls}">{h5:.2f}%</span></div>
                <div class="kpi-sub-en {h5_cls}">{h5_stat_en}</div>
                <div class="kpi-sub-zh {h5_cls}">{h5_stat_zh}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Pathological H5 > 3.3% & High-HDL Blind Spot Bilingual Alert Banners
    if res["h5_alert"]:
        st.markdown(
            f"""
            <div class="alert-box-danger">
                <div class="alert-en-head txt-danger">&#9888; Pathological H5 &gt; 3.3% Threshold Exceeded (Current H5 = {h5:.2f}%)</div>
                <div class="alert-zh-head txt-danger">觸發 H5 &gt; 3.3% 病理閾值高危警示（目前 H5 = {h5:.2f}%）</div>
                <div class="alert-en-body">
                    Restricted cubic spline modeling identifies <strong>H5 = 3.3%</strong> as the pathological inflection threshold. Within the H5 &gt; 3.3% subgroup (N = 49), H5 is a potent independent determinant of carotid plaque (age/sex-adjusted OR = 2.285 per 1% increase, P = 0.005; adding H5 improves AUC from 0.802 to 0.874, likelihood ratio test P = 0.006), whereas conventional HDL-C concentration loses protective significance (P = 0.776). <strong>Targeted carotid ultrasonography is strongly warranted.</strong>
                </div>
                <div class="alert-zh-body">
                    限制性立方樣條（RCS）分析確立 3.3% 為電負性 HDL 誘發亞臨床動脈粥狀硬化之關鍵反曲點。在 H5 &gt; 3.3% 次族群（N = 49）中，H5 為頸動脈斑塊之強烈獨立危險因子（校正年齡與性別 OR = 2.285 / 1%, P = 0.005；加入 H5 使模型 AUC 由 0.802 提升至 0.874, LRT P = 0.006），而傳統 HDL-C 濃度在此區間喪失保護顯著性（P = 0.776）。<strong>臨床建議優先安排頸動脈超音波篩檢。</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if res["hdl_blindspot"]:
            st.markdown(
                f"""
                <div class="alert-box-warn">
                    <div class="alert-en-head" style="color:#b45309;">High HDL-C Clinical Blind Spot Detected (HDL-C = {hdl_mgdl:.0f} mg/dL &ge; 50 mg/dL with H5 = {h5:.2f}% &gt; 3.3%)</div>
                    <div class="alert-zh-head" style="color:#b45309;">偵測到「高 HDL-C 臨床盲區」（HDL-C = {hdl_mgdl:.0f} mg/dL &ge; 50 mg/dL 且 H5 = {h5:.2f}% &gt; 3.3%）</div>
                    <div class="alert-en-body">
                        Do not be falsely reassured by ostensibly favorable HDL-C quantity; elevated electronegative H5 reflects dysfunctional HDL remodeling and substantial residual atherosclerotic plaque risk.
                    </div>
                    <div class="alert-zh-body">
                        切勿因帳面 HDL-C 數值正常偏高而排除風險；高比例電負性 H5 代表高密度脂蛋白已出現功能質變並伴隨潛在殘餘血管風險。
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f"""
            <div class="alert-box-safe">
                <div class="alert-en-head txt-safe">Sub-Threshold H5 Phenotype (Current H5 = {h5:.2f}% &le; 3.3%)</div>
                <div class="alert-zh-head txt-safe">低於病理閾值表現型（目前 H5 = {h5:.2f}% &le; 3.3%）</div>
                <div class="alert-en-body">
                    Electronegative HDL H5 lies below the 3.3% pathological inflection threshold. In this range, subclinical carotid plaque risk is governed primarily by conventional cardiometabolic parameters (age, sex, SBP, and HDL-C). Refer to the overall probability and 44.1% Youden cutoff above.
                </div>
                <div class="alert-zh-body">
                    目前電負性 HDL H5 處於 3.3% 病理反曲閾值以下。在此區間內，亞臨床頸動脈斑塊風險主要由年齡、性別、收縮壓與傳統 HDL-C 濃度共同決定；請綜合參考上方預測機率與 Youden 切點（44.1%）分流結果。
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Bilingual Chart Titles + Matplotlib Figures
    col_chart1, col_chart2 = st.columns([1.22, 1.0])
    with col_chart1:
        st.markdown(
            '<div class="sec-en">Individualized H5 Dose-Response Curve (with 95% CI)</div>'
            '<div class="sec-zh">個體化 H5 劑量反應預測曲線（固定目前年齡、性別、收縮壓與 HDL-C）</div>',
            unsafe_allow_html=True,
        )
        fig1 = plot_h5_dose_response(age, sex_label, sbp, hdl_mgdl, h5, res)
        st.pyplot(fig1, use_container_width=True)
        plt.close(fig1)

    with col_chart2:
        st.markdown(
            '<div class="sec-en">Predictor Contribution Profile (Log-Odds Shift)</div>'
            '<div class="sec-zh">各因子風險貢獻拆解（相較探索世代平均值之 Log-Odds 偏移量）</div>',
            unsafe_allow_html=True,
        )
        fig2 = plot_contributions(age, sex_label, sbp, hdl_mgdl, h5)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

# -----------------------------------------------------------------------------
# TAB 2: BATCH COHORT SCREENING
# -----------------------------------------------------------------------------
with tab_batch:
    st.markdown(
        '<div class="sec-en" style="font-size:1.25rem;">Batch Cohort Screening (CSV / Excel Upload)</div>'
        '<div class="sec-zh" style="font-size:0.92rem;">批次上傳受試者名單自動計算頸動脈斑塊機率、95% 信賴區間與 H5 &gt; 3.3% 警示</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Upload a `.csv` or `.xlsx` file containing **`Age`**, **`Sex`** (`Male`/`Female` or `1`/`0`), **`SBP`** (mmHg), **`HDL`** (mg/dL), and **`H5`** (%) columns.  \n"
        "<span style='font-size:0.86rem;color:#475569;'>請上傳包含上述五個核心變數欄位的 CSV 或 Excel 檔案，系統將於記憶體內即時完成批次運算並提供結果下載。</span>",
        unsafe_allow_html=True,
    )

    sample_df = pd.DataFrame([
        {"ID": "Demo_01", "Age": 41, "Sex": "Female", "SBP": 105, "HDL": 56, "H5": 2.08},
        {"ID": "Demo_02", "Age": 59, "Sex": "Male",   "SBP": 135, "HDL": 46, "H5": 2.66},
        {"ID": "Demo_03", "Age": 65, "Sex": "Male",   "SBP": 140, "HDL": 60, "H5": 4.40},
        {"ID": "Demo_04", "Age": 73, "Sex": "Male",   "SBP": 153, "HDL": 43, "H5": 6.58},
    ])
    st.download_button(
        label="Download Sample CSV Template ｜ 下載範例 CSV 範本",
        data=sample_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="H5_batch_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader(
        "Upload CSV or XLSX File ｜ 上傳受試者資料表 (.csv / .xlsx)",
        type=["csv", "xlsx"],
    )
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                df_up = pd.read_csv(uploaded)
            else:
                df_up = pd.read_excel(uploaded)
            scored_df = score_batch_dataframe(df_up)
            st.success(f"Successfully scored {len(scored_df)} subjects. ｜ 已成功完成 {len(scored_df)} 筆受試者風險判定！")
            st.dataframe(scored_df, use_container_width=True)

            csv_bytes = scored_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="Download Scored Results (.csv) ｜ 下載完整預測結果表",
                data=csv_bytes,
                file_name="H5_Plaque_Risk_Scored_Results.csv",
                mime="text/csv",
                type="primary",
            )
        except Exception as exc:
            st.error(f"Column parsing error (欄位解析失敗，請確認欄位名稱是否符合範本): {exc}")

# -----------------------------------------------------------------------------
# TAB 3: MODEL SPECIFICATION & VALIDATION
# -----------------------------------------------------------------------------
with tab_method:
    st.markdown(
        '<div class="sec-en" style="font-size:1.25rem;">Multivariable Logistic Regression Specification (Figure 2, Panel E)</div>'
        '<div class="sec-zh" style="font-size:0.92rem;">Figure 2 Panel E 多變量邏輯斯迴歸模型方程式、校正後勝算比與驗證效能</div>',
        unsafe_allow_html=True,
    )
    st.latex(r"\eta = \text{logit}(P) = -7.9570 + 0.0719(\text{Age}) + 1.1831(\text{Male}) + 0.0239(\text{SBP}) - 0.0339(\text{HDL-C}) + 0.2498(\text{H5})")
    st.latex(r"P(\text{Plaque}) = \frac{1}{1 + e^{-\eta}}, \quad 95\%\text{ CI} = \frac{1}{1 + e^{-(\eta \pm 1.96 \times \sqrt{\mathbf{x}^\top \boldsymbol{\Sigma} \mathbf{x}})}}")

    coef_table = pd.DataFrame([
        {"Predictor Variable (預測變數)": "Intercept (截距項)", "Beta (Log-Odds)": -7.9570, "SE": 1.9025, "Adjusted OR (95% CI)": "—", "P-value": "<0.001"},
        {"Predictor Variable (預測變數)": "Age (per 1 year ｜ 每增加 1 歲)", "Beta (Log-Odds)": +0.0719, "SE": 0.0181, "Adjusted OR (95% CI)": "1.075 (1.037–1.113)", "P-value": "<0.001"},
        {"Predictor Variable (預測變數)": "Sex (Male vs. Female ｜ 男性 vs. 女性)", "Beta (Log-Odds)": +1.1831, "SE": 0.4681, "Adjusted OR (95% CI)": "3.265 (1.304–8.172)", "P-value": "0.011"},
        {"Predictor Variable (預測變數)": "SBP (per 1 mmHg ｜ 收縮壓每增加 1 mmHg)", "Beta (Log-Odds)": +0.0239, "SE": 0.0093, "Adjusted OR (95% CI)": "1.024 (1.006–1.043)", "P-value": "0.010"},
        {"Predictor Variable (預測變數)": "HDL-C (per 1 mg/dL ｜ 每增加 1 mg/dL)", "Beta (Log-Odds)": -0.0339, "SE": 0.0168, "Adjusted OR (95% CI)": "0.967 (0.935–0.999)", "P-value": "0.043"},
        {"Predictor Variable (預測變數)": "Electronegative HDL H5 (per 1% ｜ 每增加 1%)", "Beta (Log-Odds)": +0.2498, "SE": 0.1380, "Adjusted OR (95% CI)": "1.284 (0.980–1.683)", "P-value": "0.070"},
    ])
    st.table(coef_table)

    st.info(
        "**Validation Summary (Discovery Cohort, N = 154; 59 plaque events):** "
        "ROC-AUC = 0.817 (DeLong 95% CI: 0.751–0.884), 5-fold cross-validated AUC = 0.800, Brier score = 0.169, "
        "Hosmer–Lemeshow goodness-of-fit P = 0.804 (five equal-width intervals; quintile P = 0.950). "
        "Youden optimal probability threshold = 44.1% (sensitivity 71.2%, specificity 77.9%, NPV 81.3%, PPV 66.7%).  \n"
        "**驗證效能摘要（探索世代 N = 154；斑塊事件 59 例）：** 全世代 ROC-AUC = 0.817，5-fold 交叉驗證 AUC = 0.800，Brier score = 0.169，Hosmer–Lemeshow 校準檢定 P = 0.804；Youden 最佳切點為 44.1%（敏感度 71.2%、特異度 77.9%、陰性預測值 81.3%）。"
    )

# =============================================================================
# PERSISTENT FOOTER WITH EXPLICIT LAB ATTRIBUTION & RESEARCH DISCLAIMER
# =============================================================================
st.markdown(
    """
    <div class="app-footer">
        <div class="footer-credit">Built and processed into this online predictions system by Wendy Hsu's Lab at NHRI, Taiwan.</div>
        <div class="footer-note">
            Research &amp; Educational Use Notice: Provided for academic transparency and carotid ultrasonography triage support; not a certified diagnostic medical device.<br/>
            學術研究與教育用途聲明：本系統僅供學術透明化與頸動脈超音波篩檢分流參考，無法取代頸動脈超音波檢查與專科醫師診斷。
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
