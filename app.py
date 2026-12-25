import io
import json
import numpy as np
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torchvision import transforms

from src.models import build_model

st.set_page_config(
    page_title="PlantCare AI Studio | Leaf Pathology",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

CKPT_DIR = Path("checkpoints")
LABEL_MAP_PATH = CKPT_DIR / "label_map.json"
METRICS_DIR = Path("outputs/metrics")
PLOTS_DIR = Path("outputs/plots")

MODEL_META = {
    "resnet18": {"label": "ResNet18 (Transfer Learning)", "file": "resnet18_best.pt", "badge": "Recommended"},
    "cnn": {"label": "Custom CNN", "file": "cnn_best.pt", "badge": "Baseline CNN"},
    "ann": {"label": "ANN (MLP Baseline)", "file": "ann_best.pt", "badge": "Baseline MLP"},
}


def format_class_name(raw_name: str) -> tuple[str, str, bool]:
    cleaned = raw_name.replace("___", " - ").replace("__", " ").replace("_", " ").strip()
    is_healthy = "healthy" in raw_name.lower()
    if " - " in cleaned:
        plant, condition = cleaned.split(" - ", 1)
        return plant.strip(), condition.strip(), is_healthy
    return cleaned, ("Healthy" if is_healthy else "Disease"), is_healthy


def care_advice(condition: str, is_healthy: bool, lang: str) -> str:
    c = condition.lower()
    if is_healthy:
        return (
            "الورقة تبدو سليمة. حافظ على انتظام الري، وتهوية جيدة، وفحص دوري أسبوعي."
            if lang == "ar"
            else "Leaf appears healthy. Maintain balanced irrigation, airflow, and weekly inspection."
        )
    if "blight" in c:
        return (
            "أزل الأوراق المصابة فورًا، تجنب رش الماء على الأوراق، واستخدم برنامج مكافحة فطرية مناسب بعد التحقق المعملي."
            if lang == "ar"
            else "Prune affected foliage, avoid overhead watering, and apply an agronomist-approved fungicide."
        )
    if "spot" in c or "bacterial" in c:
        return (
            "اعزل النباتات المصابة، عقّم أدوات التقليم، وقلّل الرطوبة العالية حول المجموع الخضري."
            if lang == "ar"
            else "Isolate infected plants, sanitize pruning tools, and reduce canopy humidity."
        )
    if "mite" in c or "spider" in c:
        return (
            "راقب الوجه السفلي للأوراق، وحسّن الترطيب/التهوية مع استخدام معالجة عناكب متخصصة عند اللزوم."
            if lang == "ar"
            else "Inspect undersides of leaves and apply targeted miticide treatment if infestation persists."
        )
    return (
        "يُنصح بأخذ عينة للفحص المعملي ومراجعة مهندس وقاية قبل الرش."
        if lang == "ar"
        else "Confirm with agronomy inspection before applying chemical treatments."
    )


@st.cache_data
def load_label_map() -> dict[int, str]:
    if LABEL_MAP_PATH.exists():
        raw = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))
        first_val = next(iter(raw.values()), None)
        if isinstance(first_val, int):
            return {int(idx): name for name, idx in raw.items()}
        return {int(k): v for k, v in raw.items()}
    return {i: f"Class_{i}" for i in range(15)}


@st.cache_data
def load_comparison_metrics() -> pd.DataFrame:
    csv_path = METRICS_DIR / "comparison_summary.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "model" in df.columns:
            return df.set_index("model")
        return df
    return pd.DataFrame()


@st.cache_data
def load_history(model_key: str) -> pd.DataFrame:
    path = METRICS_DIR / f"{model_key}_history.json"
    if not path.exists():
        return pd.DataFrame()
    data = json.loads(path.read_text(encoding="utf-8"))
    return pd.DataFrame(data) if isinstance(data, (list, dict)) else pd.DataFrame()


@st.cache_resource
def load_model(model_key: str, num_classes: int, device_str: str):
    ckpt_path = CKPT_DIR / MODEL_META[model_key]["file"]
    if not ckpt_path.exists():
        return None, f"Checkpoint missing: {ckpt_path}"

    cfg_path = Path("configs/config.yaml")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    default_img_size = int(cfg.get("image_size", 224))

    device = torch.device(device_str)
    payload = torch.load(ckpt_path, map_location=device)
    state_dict = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    ckpt_classes = int(payload.get("num_classes", num_classes)) if isinstance(payload, dict) else num_classes
    ckpt_img_size = int(payload.get("image_size", default_img_size)) if isinstance(payload, dict) else default_img_size

    if ckpt_classes != num_classes:
        return None, f"Class mismatch: checkpoint={ckpt_classes}, label_map={num_classes}"

    model = build_model(
        model_name=model_key,
        image_size=ckpt_img_size,
        num_classes=ckpt_classes,
        freeze_backbone=False,
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        return None, f"State dict error (strict=True): {exc}"

    model.to(device)
    model.eval()
    return model, None



def find_last_conv_layer(model: nn.Module):
    last_conv = None
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            last_conv = mod
    return last_conv


def compute_gradcam(model: nn.Module, tensor: torch.Tensor, class_idx: int):
    target_layer = find_last_conv_layer(model)
    if target_layer is None:
        return None

    activations = []
    gradients = []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(tensor)
        score = logits[:, class_idx].sum()
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    if not activations or not gradients:
        return None

    act = activations[0].squeeze(0)   # [C, H, W]
    grad = gradients[0].squeeze(0)    # [C, H, W]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0))
    cam_np = cam.cpu().numpy()
    if cam_np.max() > cam_np.min():
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
    else:
        cam_np = np.zeros_like(cam_np)
    return cam_np


def overlay_gradcam(pil_img: Image.Image, cam_np: np.ndarray, alpha: float = 0.45) -> Image.Image:
    size = pil_img.size
    cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
    cam_arr = np.asarray(cam_img, dtype=np.float32) / 255.0

    # ????? ????? ????? (Jet-like) ???? ???????? ??? matplotlib
    r = np.clip(1.5 - np.abs(4.0 * cam_arr - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam_arr - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam_arr - 1.0), 0.0, 1.0)
    heatmap = np.stack([r, g, b], axis=-1)

    base = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    blended = np.clip((1.0 - alpha) * base + alpha * heatmap, 0.0, 1.0)
    return Image.fromarray((blended * 255).astype(np.uint8))


def preprocess_image(img: Image.Image, image_size: int = 224) -> torch.Tensor:
    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return tfm(img.convert("RGB")).unsqueeze(0)


label_map = load_label_map()
num_classes = len(label_map)
metrics_df = load_comparison_metrics()

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

with st.sidebar:
    st.markdown("### 🎛️ Control Center")
    lang = st.radio("Display Direction / اللغة", options=["ar", "en"], format_func=lambda x: "العربية (RTL)" if x == "ar" else "English (LTR)", horizontal=True)
    device_options = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    device_str = st.selectbox("Compute Device", device_options, index=0)

    selected_model = st.selectbox(
        "Model Architecture",
        options=list(MODEL_META.keys()),
        format_func=lambda k: f"{MODEL_META[k]['label']} · {MODEL_META[k]['badge']}",
        index=0,
    )
    conf_threshold = st.slider("Confidence Alert (%)", 30, 95, 70, step=5)
    show_advice = st.toggle("Agronomy Recommendations", value=True)
    show_gradcam = st.toggle("Grad-CAM Heatmap", value=True)

    st.divider()
    st.caption("Artifacts Status")
    for k, meta in MODEL_META.items():
        ok = (CKPT_DIR / meta["file"]).exists()
        st.markdown(f"{'🟢' if ok else '🟡'} `{meta['file']}`")
    st.markdown(f"{'🟢' if LABEL_MAP_PATH.exists() else '🟡'} `label_map.json` ({num_classes} classes)")

dir_attr = "rtl" if lang == "ar" else "ltr"
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Cairo', 'Plus Jakarta Sans', sans-serif;
            direction: {dir_attr};
        }}

        .stApp {{
            background:
                radial-gradient(circle at 12% 10%, rgba(16, 185, 129, 0.16), transparent 36%),
                radial-gradient(circle at 88% 18%, rgba(56, 189, 248, 0.12), transparent 34%),
                linear-gradient(180deg, #07110e 0%, #0b1915 55%, #08120f 100%);
            color: #ecfdf5;
        }}

        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.6rem;
            max-width: 1280px;
        }}

        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(12px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}

        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.55); }}
            50% {{ box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }}
        }}

        @keyframes barGrow {{
            from {{ width: 0%; }}
        }}

        .hero-glass {{
            animation: fadeInUp 0.55s ease-out both;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.22) 0%, rgba(6, 78, 59, 0.42) 55%, rgba(14, 116, 144, 0.20) 100%);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(167, 243, 208, 0.22);
            border-radius: 24px;
            padding: 1.8rem 2.2rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
        }}

        .live-dot {{
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #34d399;
            margin-inline-end: 8px;
            animation: pulseGlow 2s infinite;
        }}

        .hero-badge {{
            display: inline-flex;
            align-items: center;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.16);
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-size: 0.82rem;
            color: #d1fae5;
            margin-bottom: 0.7rem;
        }}

        .hero-title {{
            font-size: 2.15rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #ffffff 0%, #a7f3d0 55%, #67e8f9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        .hero-sub {{
            color: #a7f3d0;
            margin: 0.45rem 0 0 0;
            font-size: 0.98rem;
        }}

        .kpi-glass {{
            animation: fadeInUp 0.6s ease-out both;
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 18px;
            padding: 1.05rem 1.25rem;
            transition: transform 0.22s ease, border-color 0.22s ease;
        }}

        .kpi-glass:hover {{
            transform: translateY(-3px);
            border-color: rgba(52, 211, 153, 0.45);
        }}

        .kpi-lbl {{ font-size: 0.78rem; color: #94a3b8; font-weight: 600; }}
        .kpi-val {{ font-size: 1.65rem; font-weight: 800; color: #f8fafc; margin-top: 0.15rem; }}

        .diag-card {{
            animation: fadeInUp 0.45s ease-out both;
            background: rgba(15, 23, 42, 0.68);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 22px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1rem;
        }}

        .diag-healthy {{ border-inline-start: 6px solid #22c55e; box-shadow: 0 12px 30px rgba(34, 197, 94, 0.12); }}
        .diag-disease {{ border-inline-start: 6px solid #f43f5e; box-shadow: 0 12px 30px rgba(244, 63, 94, 0.12); }}
        .diag-warn    {{ border-inline-start: 6px solid #f59e0b; box-shadow: 0 12px 30px rgba(245, 158, 11, 0.12); }}

        .bar-item {{ margin-bottom: 0.7rem; }}
        .bar-top {{ display: flex; justify-content: space-between; font-size: 0.88rem; color: #e2e8f0; margin-bottom: 0.25rem; }}
        .bar-track {{ height: 10px; background: rgba(255,255,255,0.08); border-radius: 999px; overflow: hidden; }}
        .bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #10b981 0%, #34d399 55%, #38bdf8 100%);
            animation: barGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: rgba(255, 255, 255, 0.04);
            padding: 6px;
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.08);
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 12px;
            color: #cbd5e1;
            font-weight: 700;
            padding: 8px 18px;
        }}

        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg, #059669 0%, #0d9488 100%) !important;
            color: #ffffff !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero-glass">
        <div class="hero-badge"><span class="live-dot"></span>{selected_model.upper()} · {num_classes} Classes · {device_str.upper()}</div>
        <h1 class="hero-title">PlantCare AI Studio</h1>
        <p class="hero-sub">
            {"منظومة تشخيص أمراض أوراق النباتات · 20,624 صورة بعد إزالة التكرارات بـ MD5 وتجميد BatchNorm" if lang == "ar" else "Leaf pathology inference, model benchmarks, and leakage-free pipeline audit (20,624 MD5-deduplicated images)."}
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("""
    <style>
        /* High-Contrast Dark Botanical Overrides */
        [data-testid="stSidebar"] {
            background: #0d1b16 !important;
            border-inline-end: 1px solid #234236 !important;
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stMarkdown p {
            color: #e6f4ee !important;
        }

        .stMarkdown, .stMarkdown p, .stCaption, label, .stText {
            color: #e6f4ee !important;
        }

        .hero-glass {
            background: linear-gradient(125deg, #0c2b20 0%, #144534 58%, #0f3b4a 100%) !important;
            backdrop-filter: none !important;
            border: 1px solid #34d39955 !important;
        }
        .hero-title {
            background: none !important;
            -webkit-text-fill-color: #ffffff !important;
            color: #ffffff !important;
        }
        .hero-sub {
            color: #d1fae5 !important;
        }

        .kpi-glass {
            background: #101f19 !important;
            border: 1px solid #26463a !important;
        }
        .kpi-lbl { color: #9fc4b4 !important; }
        .kpi-val { color: #ffffff !important; }

        .diag-card {
            background: #101f19 !important;
            border: 1px solid #2a4d40 !important;
            color: #f1f5f9 !important;
        }
        .bar-top { color: #f8fafc !important; font-weight: 600; }
        .bar-track { background: #1e352c !important; }

        /* Inputs, Selectbox, File Uploader */
        [data-baseweb="select"] > div,
        [data-testid="stFileUploaderDropzone"] {
            background: #11211b !important;
            border-color: #3b7a62 !important;
            color: #f8fafc !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #e2f1ea !important;
        }

        /* Tabs & Dataframes */
        .stTabs [data-baseweb="tab-list"] {
            background: #0e1c17 !important;
            border: 1px solid #234236 !important;
        }
        .stTabs [data-baseweb="tab"] {
            color: #b7d4c7 !important;
        }
        .stTabs [aria-selected="true"] {
            background: #10b981 !important;
            color: #05130d !important;
        }
        [data-testid="stDataFrame"] {
            background: #101f19 !important;
            border: 1px solid #26463a !important;
            border-radius: 12px;
        }

        /* Alerts & Toasts */
        [data-testid="stAlert"] {
            background: #12261e !important;
            border: 1px solid #356854 !important;
            color: #ecfdf5 !important;
        }
    </style>
""", unsafe_allow_html=True)


k_cols = st.columns(4)
if not metrics_df.empty and "resnet18" in metrics_df.index:
    r = metrics_df.loc["resnet18"]
    kpi_items = [
        ("ResNet18 Accuracy", f"{float(r['accuracy'])*100:.2f}%"),
        ("Macro F1 Score", f"{float(r['macro_f1']):.4f}"),
        ("Weighted F1", f"{float(r['weighted_f1']):.4f}"),
        ("Macro Recall", f"{float(r['macro_recall']):.4f}"),
    ]
else:
    kpi_items = [
        ("Classes", str(num_classes)),
        ("Dataset", "20,624"),
        ("Deduplication", "MD5 (-14)"),
        ("Model", selected_model.upper()),
    ]
for col, (lbl, val) in zip(k_cols, kpi_items):
    col.markdown(f'<div class="kpi-glass"><div class="kpi-lbl">{lbl}</div><div class="kpi-val">{val}</div></div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "🔬 التشخيص المباشر" if lang == "ar" else "🔬 Live Inference",
    "📊 مقارنة ونماذج التدريب" if lang == "ar" else "📊 Benchmarks & Curves",
    "🛡️ تدقيق البيانات" if lang == "ar" else "🛡️ Data & Pipeline Audit",
])

with tab1:
    c_left, c_right = st.columns([1, 1.3], gap="large")
    with c_left:
        uploaded = st.file_uploader(
            "ارفع صورة ورقة النبات (JPG / PNG / WEBP)" if lang == "ar" else "Upload a plant leaf image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded is not None:
            image = Image.open(uploaded)
            st.image(image, caption=uploaded.name, use_container_width=True)

    with c_right:
        if uploaded is None:
            st.info("ارفع صورة من اليسار لبدء التحليل وعرض Top-5 والتوصيات." if lang == "ar" else "Upload an image on the left to run inference.")
        else:
            model, err = load_model(selected_model, num_classes, device_str)
            if err:
                st.error(err)
            else:
                tensor = preprocess_image(image).to(torch.device(device_str))
                tensor.requires_grad_(True)
                logits = model(tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0).detach().cpu()

                top_probs, top_idxs = torch.topk(probs, k=min(5, probs.numel()))
                best_idx = int(top_idxs[0].item())
                best_prob = float(top_probs[0].item()) * 100.0
                raw_label = label_map.get(best_idx, f"Class_{best_idx}")
                plant, condition, is_healthy = format_class_name(raw_label)

                cls_style = "diag-healthy" if is_healthy else ("diag-warn" if best_prob < conf_threshold else "diag-disease")
                status_txt = ("سليم (Healthy)" if is_healthy else "إصابة محتملة (Disease)") if lang == "ar" else ("Healthy" if is_healthy else "Disease Detected")

                st.markdown(
                    f"""
                    <div class="diag-card {cls_style}">
                        <div style="font-size:0.82rem;color:#94a3b8;">{status_txt} · {selected_model.upper()}</div>
                        <div style="font-size:1.55rem;font-weight:800;color:#f8fafc;margin:0.2rem 0;">{plant} — {condition}</div>
                        <div style="font-size:1rem;color:#a7f3d0;">Confidence: <b>{best_prob:.2f}%</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if best_prob < conf_threshold:
                    st.warning(f"الثقة أقل من {conf_threshold}% — يُنصح بصورة أوضح.")

                bars_html = ""
                for p_val, idx_val in zip(top_probs, top_idxs):
                    pct = float(p_val.item()) * 100.0
                    lbl = label_map.get(int(idx_val.item()), f"Class_{int(idx_val.item())}")
                    bars_html += (
                        f'<div class="bar-item"><div class="bar-top"><span>{lbl}</span><span>{pct:.2f}%</span></div>'
                        f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;"></div></div></div>'
                    )
                st.markdown(f'<div class="diag-card">{bars_html}</div>', unsafe_allow_html=True)

                if show_gradcam:
                    best_class_for_cam = int(top_idxs[0].item())
                    cam_np = compute_gradcam(model, tensor, best_class_for_cam)
                    if cam_np is not None:
                        cam_overlay = overlay_gradcam(image, cam_np)
                        g1, g2 = st.columns(2)
                        g1.image(image, caption="Original Leaf", use_container_width=True)
                        g2.image(cam_overlay, caption=f"Grad-CAM ? {label_map.get(best_class_for_cam, best_class_for_cam)}", use_container_width=True)
                    else:
                        st.caption("Grad-CAM ???? ??????? ??????? (ResNet18 / CNN) ???.")

                if show_advice:
                    st.success(care_advice(condition, is_healthy, lang))

                if st.button("💾 حفظ في سجل الجلسة" if lang == "ar" else "💾 Save to Session Log", use_container_width=True):
                    st.session_state.scan_history.append(
                        {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "file": uploaded.name,
                            "model": selected_model,
                            "prediction": raw_label,
                            "confidence_%": round(best_prob, 2),
                        }
                    )
                    st.toast("Saved to session log")

    if st.session_state.scan_history:
        st.divider()
        hist_df = pd.DataFrame(st.session_state.scan_history)
        st.dataframe(hist_df, use_container_width=True)
        d1, d2 = st.columns(2)
        buf_csv = io.StringIO()
        hist_df.to_csv(buf_csv, index=False)
        d1.download_button("Download CSV", buf_csv.getvalue(), file_name="session_predictions.csv", mime="text/csv", use_container_width=True)
        d2.download_button("Download JSON", hist_df.to_json(orient="records", indent=2), file_name="session_predictions.json", mime="application/json", use_container_width=True)

with tab2:
    if not metrics_df.empty:
        st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
    hist_df = load_history(selected_model)
    if not hist_df.empty:
        cols = [c for c in ["train_loss", "val_loss", "val_acc", "val_macro_f1"] if c in hist_df.columns]
        if cols:
            st.line_chart(hist_df[cols], height=280)
    cm_path = PLOTS_DIR / f"{selected_model}_confusion_matrix.png"
    if cm_path.exists():
        st.image(str(cm_path), caption=f"Confusion Matrix — {selected_model}", use_container_width=True)

with tab3:
    st.markdown(
        """
        - **Dataset:** PlantVillage (15 classes, **20,624** images after removing **14** MD5 duplicates).
        - **Leakage Prevention:** Stratified split executed after deduplication.
        - **Model Integrity:** `src.models.build_model` with `strict=True` and frozen BatchNorm kept in `eval()`.
        """
    )

st.markdown("""
    <style id="baseweb-fix">
        /* Selectboxes & Popovers (fix white-on-white bug) */
        [data-baseweb="select"] > div,
        [data-baseweb="select"] input,
        [data-baseweb="select"] span,
        div[role="listbox"],
        ul[role="listbox"] li {
            background-color: #132820 !important;
            color: #f8fafc !important;
            border-color: #34d39966 !important;
        }
        [data-baseweb="select"] svg {
            fill: #a7f3d0 !important;
        }

        /* Browse files button inside uploader */
        [data-testid="stFileUploaderDropzone"] button {
            background: #10b981 !important;
            color: #05130d !important;
            border: none !important;
            font-weight: 700 !important;
        }

        /* Toggles & Sliders */
        [data-testid="stToggle"] label span,
        [data-testid="stRadio"] label span {
            color: #ecfdf5 !important;
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button {
            background: linear-gradient(135deg, #10b981 0%, #0d9488 100%) !important;
            color: #04110c !important;
            border: none !important;
            font-weight: 700 !important;
            border-radius: 12px !important;
        }

        /* Artifacts status lines in sidebar */
        [data-testid="stSidebar"] code {
            background: #162e25 !important;
            color: #6ee7b7 !important;
            padding: 2px 6px !important;
            border-radius: 6px !important;
        }

        /* Keep tabs clear & clickable */
        .stTabs [data-baseweb="tab"] {
            opacity: 1 !important;
            border: 1px solid #2b4f42 !important;
        }
        .stTabs [aria-selected="true"] {
            background: #10b981 !important;
            color: #04110c !important;
            border-color: #34d399 !important;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <style id="light-buttons-override">
        /* Very light contrasting controls on dark botanical canvas */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-primary"] {
            background: #f0fdf4 !important;
            background-image: linear-gradient(180deg, #ffffff 0%, #dcfce7 100%) !important;
            color: #052e16 !important;
            border: 1.5px solid #86efac !important;
            font-weight: 800 !important;
            border-radius: 12px !important;
            box-shadow: 0 4px 14px rgba(220, 252, 231, 0.22) !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #ffffff !important;
            color: #02180c !important;
            border-color: #bbf7d0 !important;
            transform: translateY(-1px);
        }
        .stButton > button *,
        .stDownloadButton > button *,
        [data-testid="stFileUploaderDropzone"] button * {
            color: #052e16 !important;
        }

        /* Active tab & radio/toggle highlights */
        .stTabs [aria-selected="true"] {
            background: #ecfdf5 !important;
            color: #052e16 !important;
            border-color: #a7f3d0 !important;
        }
        [data-baseweb="select"] > div {
            background-color: #eefaf3 !important;
            color: #052e16 !important;
            border-color: #86efac !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] input {
            color: #052e16 !important;
        }
        [data-baseweb="select"] svg {
            fill: #052e16 !important;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <style id="black-selects-and-tabs">
        /* Compute Device & Model Architecture selects + dropdown list -> solid black */
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="select"] > div > div,
        [data-testid="stSidebar"] [data-baseweb="select"] input,
        [data-testid="stSidebar"] [data-baseweb="select"] span,
        div[data-baseweb="popover"] > div,
        div[role="listbox"],
        ul[role="listbox"],
        ul[role="listbox"] li {
            background: #050807 !important;
            background-color: #050807 !important;
            color: #f8fafc !important;
            border-color: #334155 !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] svg,
        div[data-baseweb="popover"] svg {
            fill: #f8fafc !important;
            color: #f8fafc !important;
        }
        ul[role="listbox"] li[aria-selected="true"],
        ul[role="listbox"] li:hover {
            background: #14261f !important;
            color: #6ee7b7 !important;
        }

        /* Main tabs bar & inactive tabs -> solid black */
        .stTabs [data-baseweb="tab-list"] {
            background: #050807 !important;
            border: 1px solid #263830 !important;
        }
        .stTabs [data-baseweb="tab"] {
            background: #050807 !important;
            color: #e2e8f0 !important;
            border: 1px solid #263830 !important;
            opacity: 1 !important;
        }
        .stTabs [data-baseweb="tab"] * {
            color: #e2e8f0 !important;
        }

        /* Active tab -> crisp black with emerald accent */
        .stTabs [aria-selected="true"] {
            background: #09120e !important;
            background-image: none !important;
            color: #ffffff !important;
            border: 1.5px solid #34d399 !important;
            box-shadow: 0 0 0 1px rgba(52, 211, 153, 0.25) !important;
        }
        .stTabs [aria-selected="true"] * {
            color: #ffffff !important;
        }
    </style>
    """, unsafe_allow_html=True)

st.markdown("""
    <style id="full-screen-theme-override">
        /* Full-screen light editorial canvas */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        .main {
            background: radial-gradient(circle at 85% 8%, #dff3e8 0%, #f3f6f4 45%, #eef2f0 100%) !important;
            color: #0f172a !important;
        }

        [data-testid="stSidebar"] {
            background: #f8faf9 !important;
            border-inline-end: 1px solid #cbd5e1 !important;
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stMarkdown p {
            color: #0f172a !important;
        }

        .stMarkdown, .stMarkdown p, .stCaption, label, .stText {
            color: #0f172a !important;
        }

        /* Hero banner */
        .hero-glass {
            background: linear-gradient(125deg, #0b3b2c 0%, #14533d 60%, #0f4c5c 100%) !important;
            border: 1px solid #0f766e !important;
            box-shadow: 0 14px 32px rgba(15, 23, 42, 0.14) !important;
        }
        .hero-title {
            background: none !important;
            -webkit-text-fill-color: #ffffff !important;
            color: #ffffff !important;
        }
        .hero-sub, .hero-badge {
            color: #ecfdf5 !important;
        }

        /* KPI & Diagnosis cards */
        .kpi-glass, .diag-card {
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            color: #0f172a !important;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06) !important;
        }
        .kpi-lbl { color: #475569 !important; }
        .kpi-val { color: #0f172a !important; }
        .bar-top { color: #0f172a !important; font-weight: 700; }
        .bar-track { background: #e2e8f0 !important; }
        .bar-fill {
            background: linear-gradient(90deg, #059669 0%, #0d9488 100%) !important;
        }

        /* Uploader */
        [data-testid="stFileUploaderDropzone"] {
            background: #ffffff !important;
            border: 1.5px dashed #0f766e !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #0f172a !important;
        }

        /* Keep Compute Device, Model Architecture & dropdowns solid black */
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="select"] > div > div,
        [data-testid="stSidebar"] [data-baseweb="select"] input,
        [data-testid="stSidebar"] [data-baseweb="select"] span,
        div[data-baseweb="popover"] > div,
        div[role="listbox"],
        ul[role="listbox"],
        ul[role="listbox"] li {
            background: #090d0c !important;
            background-color: #090d0c !important;
            color: #ffffff !important;
            border-color: #334155 !important;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] svg,
        div[data-baseweb="popover"] svg {
            fill: #ffffff !important;
            color: #ffffff !important;
        }

        /* Keep main tabs solid black */
        .stTabs [data-baseweb="tab-list"] {
            background: #090d0c !important;
            border: 1px solid #1e293b !important;
        }
        .stTabs [data-baseweb="tab"] {
            background: #090d0c !important;
            color: #f8fafc !important;
            border: 1px solid #1e293b !important;
            opacity: 1 !important;
        }
        .stTabs [data-baseweb="tab"] * {
            color: #f8fafc !important;
        }
        .stTabs [aria-selected="true"] {
            background: #111827 !important;
            border: 1.5px solid #34d399 !important;
        }

        /* Light contrasting buttons */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFileUploaderDropzone"] button {
            background: linear-gradient(180deg, #ffffff 0%, #dcfce7 100%) !important;
            color: #052e16 !important;
            border: 1.5px solid #16a34a !important;
            font-weight: 800 !important;
        }
        .stButton > button *,
        .stDownloadButton > button *,
        [data-testid="stFileUploaderDropzone"] button * {
            color: #052e16 !important;
        }

        /* Alerts & Dataframes */
        [data-testid="stAlert"] {
            background: #ffffff !important;
            border: 1px solid #94a3b8 !important;
            color: #0f172a !important;
        }
        [data-testid="stAlert"] * {
            color: #0f172a !important;
        }
        [data-testid="stDataFrame"] {
            background: #ffffff !important;
            border: 1px solid #cbd5e1 !important;
            border-radius: 12px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <style id="diag-text-black-override">
        /* Make diagnosis status, disease title, and confidence solid black */
        .diag-card,
        .diag-card div,
        .diag-card b,
        .diag-card strong,
        .diag-healthy,
        .diag-disease,
        .diag-warn {
            color: #050807 !important;
        }
        .diag-card .bar-top,
        .diag-card .bar-top span {
            color: #050807 !important;
        }
    </style>
""", unsafe_allow_html=True)
