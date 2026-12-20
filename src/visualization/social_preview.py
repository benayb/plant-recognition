import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import io
import pickle
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.models import load_model

# --- Config ---
MODEL_DIR = Path("src/streamlit/models")
CNN_PATH = MODEL_DIR / "cnn_model.keras"
VAL_CSV = "data/csv/val_df.csv"          
OUTPUT_PNG = "social_preview.png"
TITLE = "Plant Leaf Disease Recognition"
SUBTITLE = "38 Classes  •  53,761 Images  •  ML, DL and Transfer Learning"
IMG_SIZE = (256, 256)

# Toggle left panel: "confusion_matrix" (best DL model)
LEFT_PANEL = "confusion_matrix"

TYPE_COLORS = {
    "Classical ML":      "#4C9BE8",
    "Ensemble":          "#F4A261",
    "Deep Learning":     "#2A9D8F",
    "Transfer Learning": "#E76F51",
}


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_all_metrics():
    ml_results = load_pickle(MODEL_DIR / "ml_results.pkl")
    dl_results = load_pickle(MODEL_DIR / "dl_results.pkl")

    def calc(y_true, y_pred, m_type):
        macro_f1 = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]
        weighted_f1 = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)[2]
        acc = accuracy_score(y_true, y_pred)
        return {"Accuracy": acc, "Macro F1": macro_f1, "Weighted F1": weighted_f1, "Type": m_type}

    rows = []
    for name in ["Logistic Regression", "SVM", "Decision Tree (gini)", "Decision Tree (entropy)", "Bagging", "Random Forest"]:
        if name in ml_results:
            m_type = "Classical ML" if ("SVM" in name or "Logistic" in name) else "Ensemble"
            rows.append({"Model": name, **calc(ml_results["y_true"], ml_results[name], m_type)})

    for name in ["DNN 256x256", "DNN 64x64", "CNN", "EfficientNetB1", "ResNet50"]:
        if name in dl_results:
            m_type = "Transfer Learning" if ("Net" in name or "Res" in name) else "Deep Learning"
            rows.append({"Model": name, **calc(dl_results["y_true"], dl_results[name], m_type)})

    return pd.DataFrame(rows), dl_results


def grad_cam_overlay(img_pil: Image.Image, model, layer_name: str, alpha: float = 0.55):
    """Exact Grad-CAM logic adapted from your Streamlit app."""
    arr = np.array(img_pil.convert("RGB").resize(IMG_SIZE), dtype="float32")
    img_tensor = np.expand_dims(arr, axis=0)

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, preds = grad_model(img_tensor)
        pred_idx = int(tf.argmax(preds[0]))
        conf = float(preds[0][pred_idx])
        loss = preds[:, pred_idx]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = (heatmap / (tf.math.reduce_max(heatmap) + 1e-8)).numpy()

    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], IMG_SIZE).numpy().squeeze(-1)
    heatmap_colored = plt.colormaps["jet"](heatmap_resized)[..., :3]
    superimposed = np.clip(heatmap_colored * alpha + (arr / 255.0) * (1 - alpha * 0.4), 0, 1)
    return np.uint8(superimposed * 255), pred_idx, conf


def pick_gradcam_items(
    val_csv: str,
    model,
    class_names,
    layer_name: str,
    n: int = 4,
    max_scan: int = 120,
) -> list[tuple[np.ndarray, str, str, float]]:
    """
    Find the n cleanest Grad-CAM examples across distinct plant species:
    correct prediction, high confidence, and focused heatmap.
    """
    paths = pd.read_csv(val_csv)["image_path"].tolist()
    candidates = []
    seen_species = set()

    for p in paths:
        cls_name = Path(p).parent.name
        if "healthy" in cls_name.lower() or not Path(p).exists():
            continue

        species = cls_name.split("___")[0]
        if species in seen_species:
            continue

        img_pil = Image.open(p)
        arr = np.array(img_pil.convert("RGB").resize(IMG_SIZE), dtype="float32")
        img_tensor = np.expand_dims(arr, axis=0)

        # Compute raw heatmap + prediction
        grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[model.get_layer(layer_name).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(img_tensor)
            pred_idx = int(tf.argmax(preds[0]))
            conf = float(preds[0][pred_idx])
            loss = preds[:, pred_idx]

        pred_name = class_names[pred_idx]
        if pred_name != cls_name or conf < 0.95:
            continue

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        heatmap = (heatmap / (tf.math.reduce_max(heatmap) + 1e-8)).numpy()

        # Score how focused the Grad-CAM is (sweet spot: ~15%-40% hot pixels)
        hot_ratio = float(np.mean(heatmap > 0.5))
        focus_score = -abs(hot_ratio - 0.25)  # closest to 25% hot area wins

        heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], IMG_SIZE).numpy().squeeze(-1)
        heatmap_colored = plt.colormaps["jet"](heatmap_resized)[..., :3]
        overlay = np.uint8(
            np.clip(heatmap_colored * 0.55 + (arr / 255.0) * 0.78, 0, 1) * 255
        )

        candidates.append((focus_score, conf, species, overlay, cls_name, pred_name))
        seen_species.add(species)
        if len(candidates) >= max_scan:
            break

    # Sort by best heatmap focus, then highest confidence
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [(item[3], item[4], item[5], item[1]) for item in candidates[:n]]


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "arialbd.ttf" if bold else "arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_visuals(df_metrics: pd.DataFrame, dl_results: dict, gradcam_items: list):
    plt.rcParams.update({
        "text.color": "#F8FAFC",
        "axes.labelcolor": "#94A3B8",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "axes.edgecolor": "#334155",
        "axes.facecolor": "#1E293B",
        "figure.facecolor": "#0F172A",
    })

    fig = plt.figure(figsize=(10.72, 3.55), dpi=100)
    outer = GridSpec(1, 2, width_ratios=[1.15, 1.15], wspace=0.18)

    # --- Left Panel ---
    ax_left = fig.add_subplot(outer[0])
    if LEFT_PANEL == "comparison" and not df_metrics.empty:
        df_s = df_metrics.sort_values("Weighted F1")
        colors = [TYPE_COLORS[t] for t in df_s["Type"]]
        bars = ax_left.barh(df_s["Model"], df_s["Weighted F1"], color=colors, height=0.65)
        ax_left.set_xlim(0, 1.12)
        ax_left.set_title("Model Comparison (Weighted F1)", fontsize=10.5, fontweight="bold", pad=8)
        for bar, val in zip(bars, df_s["Weighted F1"]):
            ax_left.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.1%}", va="center", fontsize=7.5)
        ax_left.tick_params(axis="y", labelsize=8)
        legend_els = [mpatches.Patch(facecolor=v, label=k) for k, v in TYPE_COLORS.items()]
        ax_left.legend(handles=legend_els, loc="lower right", frameon=False, fontsize=7)
    else:
        y_true = dl_results["y_true"]
        y_pred = dl_results["CNN"] if "CNN" in dl_results else dl_results["ResNet50"]
        cm = confusion_matrix(y_true, y_pred, normalize="true")
        im = ax_left.imshow(cm, cmap="PuBu", vmin=0, vmax=1, aspect="auto")
        ax_left.set_title("CNN Confusion Matrix (38 Classes)", fontsize=10.5, fontweight="bold", pad=8)
        ax_left.set_xlabel("Predicted Class", fontsize=9)
        ax_left.set_ylabel("True Class", fontsize=9)
        ax_left.set_xticks([])
        ax_left.set_yticks([])
        cbar = fig.colorbar(im, ax=ax_left, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8, colors="#94A3B8")

    # --- Right Panel: 2x2 Grad-CAM Grid ---
    inner = outer[1].subgridspec(2, 2, wspace=0.08, hspace=0.28)
    for i in range(4):
        r, c = divmod(i, 2)
        ax = fig.add_subplot(inner[r, c])
        if i < len(gradcam_items):
            overlay, true_name, pred_name, conf = gradcam_items[i]
            ax.imshow(overlay)
            label = pred_name.replace("___", " ").replace("_", " ")
            if len(label) > 20:
                label = label[:19] + "…"
            color = "#34D399" if pred_name == true_name else "#F472B6"
            ax.set_title(f"{label} ({conf*100:.0f}%)", fontsize=7.8, fontweight="bold", color=color, pad=3)
        ax.axis("off")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#0F172A", dpi=100)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    print("1. Loading evaluation results from src/streamlit/models/...")
    df_metrics, dl_results = compute_all_metrics()
    encoder = load_pickle(MODEL_DIR / "dl_encoder.pkl")
    class_names = encoder.classes_

    best_row = df_metrics.sort_values("Macro F1", ascending=False).iloc[0]
    cnn_row = df_metrics[df_metrics["Model"] == "CNN"].iloc[0]

    print("2. Loading CNN & generating 4 Grad-CAM overlays...")
    cnn_model = load_model(CNN_PATH)
    last_conv = [l.name for l in cnn_model.layers if isinstance(l, Conv2D)][-1]
    gradcam_items = pick_gradcam_items(VAL_CSV, cnn_model, class_names, last_conv, n=4)

    print("3. Rendering social preview...")
    charts = render_visuals(df_metrics, dl_results, gradcam_items).resize((1072, 360), Image.Resampling.LANCZOS)

    W, H = 1200, 630
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 8], fill=(42, 157, 143))  # Deep Learning teal accent

    draw.text((64, 28), TITLE, font=load_font(40, bold=True), fill=(248, 250, 252))
    draw.text((64, 78), SUBTITLE, font=load_font(18), fill=(148, 163, 184))

    kpis = [
        ("BEST MODEL", f"{best_row['Model']}"),
        ("BEST MACRO F1", f"{best_row['Macro F1']*100:.1f}%"),
        ("CNN ACCURACY", f"{cnn_row['Accuracy']*100:.1f}%"),
        ("MODELS TESTED", f"{len(df_metrics)}"),
    ]
    card_w, card_h, gap = 252, 82, 20
    for i, (label, val) in enumerate(kpis):
        x0 = 64 + i * (card_w + gap)
        draw.rounded_rectangle([x0, 118, x0 + card_w, 118 + card_h], radius=12, fill=(30, 41, 59))
        draw.text((x0 + 18, 130), label, font=load_font(13, bold=True), fill=(56, 189, 248))
        draw.text((x0 + 18, 154), val, font=load_font(26, bold=True), fill=(248, 250, 252))

    img.paste(charts, (64, 218))
    draw.text((64, 592), "Authors: Benay Baskurt & Paula Martorell  •   TensorFlow / Scikit-Learn / Streamlit", font=load_font(15), fill=(148, 163, 184))

    img.save(OUTPUT_PNG)
    print(f"Done! Saved to {Path(OUTPUT_PNG).resolve()}")


if __name__ == "__main__":
    main()