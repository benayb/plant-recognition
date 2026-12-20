"""
PlantVillage Disease Recognition — Streamlit Presentation App
=============================================================
Run with:  streamlit run app.py

Expected folder structure:
    app.py
    models/
        pca.pkl
        scaler.pkl
        logistic_regression.pkl
        svm.pkl
        decision_trees_gini.pkl
        decision_trees_entropy.pkl
        bagging.pkl
        random_forest.pkl
        encoder.pkl
        dnn_model.keras
        dnn_model_256.keras
        dnn_model_64.keras
        cnn_model_GPU.keras
        efficientnet_model.keras
        resnet_model.keras
    assets/
        *.png
        *.pdf
        ...
"""

import streamlit as st
import numpy as np
import pickle
import io
import os
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as mpatches
import pandas as pd
import plotly.express as px
from sklearn.metrics import confusion_matrix
from skimage.feature import graycomatrix
from skimage.feature import graycoprops
from pdf2image import convert_from_path
from tensorflow.keras.layers import Conv2D
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PlantVillage Disease Recognition",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Constants ──────────────────────────────────────────────────────────────────
MODEL_DIR  = "src/streamlit/models"
ASSETS_DIR = "src/streamlit/assets"

DL_IMG_SIZES = {
    "DNN 256x256":    (256, 256),
    "DNN 64x64":      (64, 64),
    "CNN":            (256, 256),
    "EfficientNetB1": (240, 240),
    "ResNet50":       (224, 224),
}

TYPE_COLORS = {
    "Classical ML":      "#4C9BE8",
    "Ensemble":          "#F4A261",
    "Deep Learning":     "#2A9D8F",
    "Transfer Learning": "#E76F51"
}

# ── Model loading (cached) ─────────────────────────────────────────────────────
#@st.cache_resource
def load_dl_encoder():
    with open(os.path.join(MODEL_DIR, "dl_encoder.pkl"), "rb") as f:
        return pickle.load(f)

#@st.cache_resource
def load_ml_encoder():
    with open(os.path.join(MODEL_DIR, "ml_encoder.pkl"), "rb") as f:
        return pickle.load(f)

#@st.cache_resource
def load_pca():
    with open(os.path.join(MODEL_DIR, "pca.pkl"), "rb") as f:
        return pickle.load(f)
    
#@st.cache_resource
def load_scaler():
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
        return pickle.load(f)

#@st.cache_resource
def load_ml_model(name):
    with open(os.path.join(MODEL_DIR, f"{name}.pkl"), "rb") as f:
        return pickle.load(f)

#@st.cache_resource
def load_dl_model(name):
    return load_model(os.path.join(MODEL_DIR, f"{name}.keras"))

#@st.cache_resource
def load_dl_results():
    with open(os.path.join(MODEL_DIR, f"dl_results.pkl"), "rb") as f:
        return pickle.load(f)

#@st.cache_resource
def load_ml_results():
    with open(os.path.join(MODEL_DIR, f"ml_results.pkl"), "rb") as f:
        return pickle.load(f)

# ── Preprocessing helpers ──────────────────────────────────────────────────────
def extract_handcrafted_features(image):
    """Replicate exactly the features used during ML training."""
    img = np.array(image.convert("RGB"), dtype="float32")
    
    # RGB means
    rgb_means = img.mean(axis=(0,1)) / 255.0
    
    # HSV features
    hsv = cv2.cvtColor(img.astype("uint8"), cv2.COLOR_RGB2HSV)
    hsv_stds  = hsv.std(axis=(0,1))
    
    # Edge density
    gray_img  = cv2.cvtColor(img.astype("uint8"), cv2.COLOR_RGB2GRAY)
    edges     = cv2.Canny(gray_img, 100, 200)
    edge_density = np.mean(edges > 0)
    
    # Blur score
    blur = cv2.Laplacian(gray_img, cv2.CV_64F).var()
    
    # GLCM
    glcm        = graycomatrix(gray_img, [1], [0],  levels=256, symmetric=True, normed=True)
    glcm_contrast    = graycoprops(glcm, "contrast")[0, 0]
    glcm_homogeneity = graycoprops(glcm, "homogeneity")[0, 0]
    
    features = np.concatenate([
        rgb_means, hsv_stds,
        [ glcm_contrast, glcm_homogeneity, edge_density, blur]
    ])
    return features.reshape(1, -1)

def preprocess_for_ml(image, pca, scaler):
    img_flat = (np.array(image.convert("RGB").resize((64, 64)), dtype="float32")
                / 255.0).flatten().reshape(1, -1)
    X_pca = pca.transform(img_flat)                         
    X_handcrafted = extract_handcrafted_features(image)
    X_combined = np.hstack([X_pca, X_handcrafted])
    return scaler.transform(X_combined)  

def preprocess_for_dl(image, size):
    img = image.convert("RGB").resize(size)
    arr = np.array(img, dtype="float32")
    return np.expand_dims(arr, axis=0)

# ── Grad-CAM helpers ───────────────────────────────────────────────────────────
def grad_cam(image, model, layer_name):
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image)
        predicted_class = tf.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    grads        = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = (heatmap / tf.math.reduce_max(heatmap)).numpy()

    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (image.shape[1], image.shape[2])
    ).numpy()
    heatmap_resized = np.squeeze(heatmap_resized, axis=-1)
    heatmap_colored = plt.cm.jet(heatmap_resized)[..., :3]
    superimposed   = np.clip(heatmap_colored * 0.7 + image / 255.0, 0, 1)

    return np.squeeze(superimposed), int(predicted_class)

def show_grad_cam(image, model):
    conv_layers = [l.name for l in model.layers if isinstance(l, Conv2D)]
    
    fig = plt.figure(figsize=(6, 6))
    for j, layer in enumerate(conv_layers):
        ax = fig.add_subplot(1, len(conv_layers), j+1)
        overlay, _ = grad_cam(image, model, layer)
        plt.imshow(overlay)
        plt.title(f'Grad-CAM\n{layer}', fontsize=7)
        plt.axis('off')

    plt.tight_layout()
    plt.axis('off')
    st.pyplot(fig)

def interactive_gradcam(image, model):
    conv_layers = [l.name for l in model.layers if isinstance(l, Conv2D)]
    
    # Use a slider to pick which layer to see
    layer_idx = st.select_slider("Select Convolutional Layer (Depth)", 
                                 options=range(len(conv_layers)),
                                 format_func=lambda x: conv_layers[x])
    
    selected_layer = conv_layers[layer_idx]
    
    with st.spinner(f"Computing Grad-CAM for {selected_layer}..."):
        overlay, pred_class = grad_cam(image, model, selected_layer)
        fig = plt.figure(figsize=(6, 6))
        plt.imshow(overlay)
        plt.title(f'Grad-CAM\n{selected_layer}', fontsize=7)
        plt.axis('off')
        st.pyplot(fig)


def get_all_model_metrics():
    # Load your existing data
    ml_results = load_ml_results() 
    dl_results = load_dl_results() 

    all_metrics = {}

    categories = {
        "Machine Learning": ["Logistic Regression", "SVM", "Decision Tree (gini)", "Decision Tree (entropy)", "Bagging", "Random Forest"],
        "Deep Learning": ["DNN 256x256", "DNN 64x64", "CNN", "EfficientNetB1", "ResNet50"]
    }
    
    # Process Machine Learning
    y_true_ml = ml_results["y_true"]
    for model in categories["Machine Learning"]:
        if model in ml_results:
            y_pred = ml_results[model]
            all_metrics[model] = calculate_metrics(y_true_ml, y_pred, "Classical ML" if "SVM" in model or "Logistic" in model else "Ensemble")

    # Process Deep Learning
    y_true_dl = dl_results["y_true"]
    for model in categories["Deep Learning"]:
        if model in dl_results:
            y_pred = dl_results[model]
            cat = "Transfer Learning" if "Net" in model or "Res" in model else "Deep Learning"
            all_metrics[model] = calculate_metrics(y_true_dl, y_pred, cat)

    return all_metrics

def calculate_metrics(y_true, y_pred, model_type):
    # Get macro and weighted f1
    macro_f1 = precision_recall_fscore_support(y_true, y_pred, average='macro')[2]
    weighted_f1 = precision_recall_fscore_support(y_true, y_pred, average='weighted')[2]
    acc = accuracy_score(y_true, y_pred)
    
    return {
        "Accuracy": acc,
        "Macro F1": macro_f1,
        "Weighted F1": weighted_f1,
        "Type": model_type
    }

# ── Asset loader with graceful fallback ───────────────────────────────────────

def show_asset(filename, caption=""):
    path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(path):
        st.info(f"Place `{filename}` in the `assets/` folder to display this figure.")
        return

    if filename.endswith(".pdf"):
        try:
            pages = convert_from_path(path, dpi=150)
            st.image(pages[0], caption=caption, width='stretch')
        except Exception as e:
            st.warning(f"Could not render PDF: {e}")
    else:
        st.image(path, caption=caption, width='stretch')

def show_png(filename, caption=""):
    path = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(path):
        st.image(path, caption=caption, width='stretch')
    else:
        st.info(f"Place `{filename}` in the `assets/` folder to display this figure.")

# ── Model architecture display ────────────────────────────────────────────────
def show_model_architecture(model, model_name):
    st.markdown(f"#### {model_name} — Model Summary")
    stream = io.StringIO()
    model.summary(print_fn=lambda x: stream.write(x + "\n"))
    st.code(stream.getvalue(), language="text")
    trainable     = int(np.sum([np.prod(w.shape) for w in model.trainable_weights]))
    non_trainable = int(np.sum([np.prod(w.shape) for w in model.non_trainable_weights]))
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Parameters",         f"{trainable + non_trainable:,}")
    c2.metric("Trainable Parameters",     f"{trainable:,}")
    c3.metric("Non-trainable Parameters", f"{non_trainable:,}")

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("PlantVillage")
st.sidebar.markdown("*Plant Disease Recognition*")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["Project Introduction",
     "Project Overview",
     "Exploratory Analysis",
     "Machine Learning Modeling",
     "Model Architectures",
     "Training History",
     "Model Results",
     "Live Prediction",
     "Model Comparison",
     "Model Interpretability",
     "Conclusion & Future Directions"]
)

st.sidebar.divider()
st.sidebar.markdown("""
**Authors**  
Benay Baskurt & Paula Martorell  
*Data Science Bootcamp — March 2026*
""")
# ══════════════════════════════════════════════════════════════════════════════
# PAGE 0 — Project Introduction
# ══════════════════════════════════════════════════════════════════════════════
if page == "Project Introduction":
    st.title("Plant Disease Recognition")
    st.subheader("From leaf images to automated diagnosis using machine learning and deep learning")
    st.divider()

    col_left, col_right = st.columns([0.7, 1.15])

    with col_left:
        intro_img = os.path.join(ASSETS_DIR, "intro_collage.png")
        if os.path.exists(intro_img):
            st.image(intro_img, caption="Representative examples from the PlantVillage dataset", width=400)
        else:
            st.info("Place `intro_collage.png` in the `assets/` folder for a visual introduction page.")

    with col_right:
        st.markdown("### Why this project matters")
        st.markdown("""
        Plant diseases can severely affect crop yield and food production.  
        Early and accurate diagnosis is therefore essential for sustainable and efficient agriculture.
        """)

        st.markdown("### What we built")
        st.markdown("""
        We developed an image-based classification system trained on the **PlantVillage dataset**
        to recognize several plant–disease combinations from leaf images.
        """)

        #st.markdown("### How we approached it")
        #st.markdown("""
        #We compared **classical machine learning**, **deep learning**, and **transfer learning**
        #models, and used **Grad-CAM** to better understand what the CNN learned.
        #""")

    #st.divider()
        st.markdown("### Presentation roadmap")

        c1, c2, c3, c4, c5 = st.columns([0.2, 0.2,0.2,0.2,0.3])
        c1.info("Dataset")
        c2.info("Models")
        c3.info("Results")
        c4.info("Live Demo")
        c5.info("Interpretability")

        st.markdown("")
    st.success("""
    **Core question:** Can machine learning reliably identify plant diseases from leaf images,
    and which modeling approach performs best?
    """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Project Overview
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Project Overview":
    st.title("Plant Disease Recognition")
    st.subheader("Automated detection of plant species and diseases from leaf images")
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset",       "PlantVillage")
    c2.metric("Images",        "53,761")
    c3.metric("Classes",       "38")
    c4.metric("Best F1 Score", "99% (ResNet50)")
    st.divider()

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### Objectives")
        st.success("""
        - Classify **plant species and disease combinations** from leaf images
        - Progress from classical ML baselines to state-of-the-art deep learning
        - Interpret model decisions using **Grad-CAM** and **Feature-maps**
        - Evaluate feasibility for real-world agricultural diagnostics
        """)
        
        #st.markdown("### Initial preprocessing")
        #st.markdown("""
        #- Blur filtering via Laplacian variance (threshold: 35.4)
        #- Feature extraction: RGB means, HSV variance, GLCM contrast, homogeneity, edge density, blur
        #""")  

    with col_r:
        st.markdown("### Dataset")
        st.info("""
        - **Source:** PlantVillage (publicly available on Kaggle)
        - **Total Images:** 54,305
        - **Resolution:** 256x256 px, RGB
        - **Classes:** 38 classes of plant species combined with health status
        """)
        st.link_button("Click here to go to Kaggle Plant Village Dataset", "https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Data Exploration Visualizations
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Exploratory Analysis":
    st.title("Exploratory Data Analysis")
    st.markdown("Key visualizations from the data exploration phase of the project.")
    st.divider()

    tab0, tab00, tab1, tab2, tab3, tab4 = st.tabs([
        "Dataset sample images",
        "Dataframe and feature extraction",
        "Blur filtering",
        "Class distribution",
        "Image properties",
        "t-SNE projections"
    ])
    with tab0:
        st.markdown("### The sample images from the Plant Village dataset")
        show_asset("sample_img_plantvillage.pdf", "Example images from each class")

    with tab00:
        st.markdown("### The metadata creation and feature extraction")
        df = pd.read_csv('assets/df_village.csv',sep=';')
        st.dataframe(df.head(10))
        st.dataframe(df.describe())
   
    with tab1:
        col_1, col_2 = st.columns(2)
        with col_1:
            st.markdown("### Blur detection and extreme examples")
            show_asset("sharp_blurry_samples.pdf", "The blurriest and sharpest sample images")
        with col_2:
            st.markdown("### Blur filtering")
            st.markdown("""
        Images below the **1st percentile** of Laplacian variance (threshold: 35.4)
        were removed. This eliminated **544 images** (1% of dataset),
        leaving **53,761 high-quality images** for modeling.
        """)
            show_asset("blur_score_distribution_with_threshold.pdf", "Blur score distribution with cutoff threshold")
        st.info("""
            The conservative 1st-percentile threshold was chosen to avoid removing valid
            low-contrast images. Blurry images were excluded because they degrade both
            handcrafted feature extraction (GLCM, edge density) and deep learning training.
            """)
    
    with tab2:
        st.markdown("### Class Distribution — PlantVillage Dataset")
        st.markdown("""
        The dataset contains **38 classes** across 14 plant species.
        Tomato dominates (~18,000 images), while Raspberry has only ~370 —
        a significant class imbalance is observed.
        """)
        show_asset("class_dist_weights.pdf", "Image count and weight by class")
        st.info("""
        Class imbalance was handled differently per model family:
        **Classical ML** oversampled the dataset with SMOTE.
        **Deep Learning** used macro F1 as the evaluation metric to penalise poor minority class performance.
        """)

    with tab3:
        st.markdown("### Image Property Distributions by Health Status")
        st.markdown("""
        Properties extracted per image: RGB channel means, HSV variance,
        GLCM contrast and homogeneity, edge density, blur score (Laplacian variance).
        """)
        show_png("pairplot_image_props.png",
                   "Pairplot of image properties — healthy (blue) vs diseased (orange)")
        st.divider()

        show_asset("img_props_box_health_status.pdf",
                 "Boxplot of image properties — healthy (blue) vs diseased (orange)")
        st.divider()

        stats_data = {
            "Feature": ["Blur score (Laplacian)", "Saturation std dev",
                        "Edge density", "GLCM contrast"],
            "Healthy (mean +/- std)": ["5409 +/- 4463", "43.2 +/- 14.2",
                                       "60.0 +/- 20.2", "581 +/- 441"],
            "Diseased (mean +/- std)": ["3199 +/- 2948", "58.1 +/- 17.6",
                                        "48.5 +/- 23.9", "366 +/- 309"],
            "p-value": ["< 0.001", "< 0.001", "< 0.001", "< 0.001"],
            "Effect size (r_rb)": ["-0.32 (moderate)", "+0.48 (strong)",
                                   "-0.26 (small-mod)", "-0.31 (moderate)"],
        }
        st.dataframe(pd.DataFrame(stats_data), width='stretch', hide_index=True)
        st.info("""
        **Saturation standard deviation** is the strongest discriminator (r=0.48):
        diseased leaves show higher colour heterogeneity due to yellowing, browning, and lesions.
        Effect sizes are conservative — features were computed on full images including the gray background.
        """)

    with tab4:
        st.markdown("### t-SNE Projections of Flattened Images")
        st.markdown("""
        PCA (50 components) followed by t-SNE (2D) applied to flattened pixel arrays
        to assess the dataset's natural structure in low-dimensional space.
        """)
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Coloured by health status**")
            show_png("tsne_health_status.png")
        with col_r:
            st.markdown("**Coloured by species**")
            show_png("tsne_species.png")
        st.info("""
        **Health status:** Healthy and diseased images overlap substantially in raw pixel space —
        confirming that handcrafted features and spatial architectures (CNN) are necessary.
        **Species:** Some species (Raspberry, Grape) form compact clusters; others (Tomato, Apple)
        overlap — reflecting shared leaf morphology and the difficulty of fine-grained classification.
        """)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Machine learning models
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Machine Learning Modeling":
    st.title("Machine Learning Modeling")    
    st.divider()
    st.markdown("### Preprocessing steps ")
    c1, c2, c3, c4, c5, c6= st.columns([0.2,0.2,0.2,0.4,0.15,0.2])
    
    c1.success("Image preprocessing \n" \
    "- resizing \n" \
    "- converting into RGB")

    c2.success("Pixel normalization")
    c3.success("Flattening \n" \
    "& \n " \
    "dimentionality reduction (PCA)")
    c4.success("Feature matrix curation \n" \
    "- RGB means \n" \
    "- HSV stds \n" \
    "- GLCM contrast/homogeneity \n" \
    "- Edge density" \
    "- Blur score")
    c5.success("Dataset split (80/20)")
    c6.success("Oversampling (SMOTE)")

    st.divider()

    selected_model = st.selectbox(
        "Select model", 
        ["Logistic Regression", "SVM", "Decision Tree (gini)", "Decision Tree (entropy)", "Bagging", "Random Forest"]
    )
    
    results_data = load_ml_results()
    encoder = load_ml_encoder()

    class_names = encoder.classes_

    # Pull data instantly
    y_true = results_data["y_true"]
    y_pred = results_data[selected_model]

    def show_interactive_confusion_matrix(model_name, y_true, y_pred, class_names):
        # 1. Calculate the numerical matrix
        cm = confusion_matrix(y_true, y_pred,normalize='true')
        
        # 2. Create the Plotly figure
        fig = px.imshow(
            cm,
            text_auto=False,                # Shows the numbers inside the boxes
            x=class_names,                 # Horizontal labels (Predicted)
            y=class_names,                 # Vertical labels (Actual)
            labels=dict(x="Predicted", y="Actual", color="Percentage"),
            color_continuous_scale='Blues', # Clean professional look
            aspect="auto"                  # Makes it fit the Streamlit column
        )
        
        fig.update_layout(
            title=f"Confusion Matrix: {model_name}",
            width=800, 
            height=1000
        )
        
        # 3. Display it in Streamlit
        st.plotly_chart(fig, width='stretch')

   
    show_interactive_confusion_matrix(selected_model, y_true, y_pred, class_names)

    from sklearn.metrics import classification_report
    def show_class_report(y_true, y_pred, class_names):
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        df_report = pd.DataFrame(report).transpose().iloc[:-3, :] # Remove averages
        df_avg = pd.DataFrame(report).transpose().iloc[-3:, :] 

        st.write(f"### Per-Class Performance")
        st.dataframe(df_report.style.format("{:.2f}").background_gradient(cmap='RdYlGn', subset=['f1-score']))

        st.write(f"### Average Performance")
        st.dataframe(df_avg.style.format("{:.2f}").background_gradient(cmap='RdYlGn', subset=['f1-score']))

    show_class_report(y_true, y_pred, class_names)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Model arch
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Architectures":
    st.title("Model architectures")    
    st.divider()
    
    arch_choice = st.selectbox(
        "Select model to inspect",
        ["DNN 256x256", "DNN 64x64", "CNN", "EfficientNetB1", "ResNet50"]
    )

    st.markdown("### Preprocessing steps ")
    c1, c2, c3 = st.columns([0.3,0.3,0.3])
    
    c1.success("Random seed: 42")
    
    c2.success("One-hot encoding \n of class labels")

    c3.success("Dataset split \n (70/15/15)")


    st.markdown("### Compiling parameters ")

    c1, c2, c3 = st.columns([0.3,0.3,0.3])
    
    c1.info("Optimizer: Adam ")
    
    c2.info("Loss: categorical cross-entropy")

    c3.info("Metrics: accuracy, precision, and recall")

    st.divider()

    model_file_map = {
        "DNN 256x256":    "dnn_model_256",
        "DNN 64x64":      "dnn_model_64",
        "CNN":            "cnn_model",
        "EfficientNetB1": "efficientnet_model",
        "ResNet50":       "resnet_model",
    }
    try:
        arch_model = load_dl_model(model_file_map[arch_choice])
        show_model_architecture(arch_model, arch_choice)
    except FileNotFoundError:
        st.warning(f" not found in ")
    except Exception as e:
        st.error(f"Could not load model: {e}")
    

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Training History
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Training History":
    st.title("Model training history")
    st.divider()

    tab_dnn, tab_cnn, tab_eff, tab_res = st.tabs([
        "DNN",
        "CNN",
        "EfficientNetB1",
        "Resnet50"
    ])

    with tab_dnn:
        st.markdown("### DNN with images 256 x 256")
        st.markdown("#### Learning curve")
        show_asset("3.0-dnn_training_history_metrics_256_GPU.pdf", "Training learning curves")

        st.markdown("### DNN with images 64 x 64")
        st.markdown("#### Learning curve")
        show_asset("3.0-dnn_training_history_metrics_64_CPU.pdf", "Training learning curves")

    with tab_cnn:
        st.markdown("### CNN")
        
        st.markdown("#### Learning curve")
        show_asset("3.1-cnn_training_history_metrics_256_GPU.pdf", "Training learning curves")

    with tab_eff:
        st.markdown("### EfficientNetB1")

        st.markdown("#### Learning curve")
        show_asset("3.0-efficientnet_training_history_metrics_256_GPU.pdf", "Training learning curves")

        st.markdown("#### Learning curve after the finetuning")
        show_asset("3.0-efficientnet_finetune_training_history_metrics_256_GPU.pdf", "Training learning curves")

    with tab_res:
        st.markdown("### ResNet50")
        st.markdown("#### Learning curve")
        show_asset("3.3-resnet_training_history_metrics_256_GPU.pdf", "Training learning curves")
        
        st.markdown("#### Learning curve after the finetuning")
        show_asset("3.0-resnet_finetune_training_history_metrics_256_GPU.pdf", "Training learning curves")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Model results
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Results":
    st.title("Model evaluation results")
    st.divider()

    select_method = st.selectbox(
        "Select method", 
        ["Machine Learning", "Deep Learning"]
    )
    if select_method == 'Deep Learning':
        selected_model = st.selectbox(
            "Select model", 
            ["DNN 256x256", "DNN 64x64", "CNN", "EfficientNetB1", "ResNet50"]
        )
        split = 'test'
        results_data = load_dl_results()
        encoder = load_dl_encoder()

    elif select_method == 'Machine Learning':
        selected_model = st.selectbox(
            "Select model", 
            ["Logistic Regression", "SVM", "Decision Tree (gini)", "Decision Tree (entropy)", "Bagging", "Random Forest"]
        )
        results_data = load_ml_results()
        encoder = load_ml_encoder()

    class_names = encoder.classes_

    # Pull data instantly
    y_true = results_data["y_true"]
    y_pred = results_data[selected_model]

    def show_interactive_confusion_matrix(model_name, y_true, y_pred, class_names):
        # 1. Calculate the numerical matrix
        cm = confusion_matrix(y_true, y_pred,normalize='true')
        
        # 2. Create the Plotly figure
        fig = px.imshow(
            cm,
            text_auto=False,                # Shows the numbers inside the boxes
            x=class_names,                 # Horizontal labels (Predicted)
            y=class_names,                 # Vertical labels (Actual)
            labels=dict(x="Predicted", y="Actual", color="Percentage"),
            color_continuous_scale='Blues', # Clean professional look
            aspect="auto"                  # Makes it fit the Streamlit column
        )
        
        fig.update_layout(
            title=f"Confusion Matrix: {model_name}",
            width=800, 
            height=1000
        )
        
        # 3. Display it in Streamlit
        st.plotly_chart(fig, width='stretch')

   
    show_interactive_confusion_matrix(selected_model, y_true, y_pred, class_names)

    from sklearn.metrics import classification_report
    def show_class_report(y_true, y_pred, class_names):
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        df_report = pd.DataFrame(report).transpose().iloc[:-3, :] # Remove averages
        df_avg = pd.DataFrame(report).transpose().iloc[-3:, :] 

        st.write(f"### Per-Class Performance")
        st.dataframe(df_report.style.format("{:.2f}").background_gradient(cmap='RdYlGn', subset=['f1-score']))

        st.write(f"### Average Performance")
        st.dataframe(df_avg.style.format("{:.2f}").background_gradient(cmap='RdYlGn', subset=['f1-score']))

    show_class_report(y_true, y_pred, class_names)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Model results - old
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Results_old":
    st.title("Model evaluation results")
    st.divider()

    tab_lr, tab_svm, tab_dt, tab_bag, tab_rf, tab_dnn, tab_cnn, tab_eff, tab_res = st.tabs([
        "Logistic Regression",
        "Support Vector Machine",
        "Decision Trees",
        "Bagging",
        "Random Forest",
        "DNN",
        "CNN",
        "EfficientNetB1",
        "Resnet50"
    ])
    with tab_lr:
        st.markdown("### Logistic regression")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-lr_test_confusion_matrix.pdf", "Confusion matrix")
        with col_2:
            show_asset("2.0-lr_test_classification_report.pdf", "Classification report")

    with tab_svm:
        st.markdown("### The support vector machine")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-svm_test_confusion_matrix.pdf", "Confusion Matrix")
        with col_2:
            show_asset("2.0-svm_test_classification_report.pdf", "Classification report")

        st.markdown("### The support vector machine with GridsearchCV")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-svm_grid_test_confusion_matrix.pdf", "Confusion Matrix")
        with col_2:
            show_asset("2.0-svm_grid_test_classification_report.pdf", "Classification report")

    with tab_dt:
        st.markdown("### Decision Trees (gini)")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-dt_gini_test_confusion_matrix.pdf", "Confusion Matrix")
        with col_2:
            show_asset("2.0-dt_gini_test_classification_report.pdf", "Classification report")
        
        st.markdown("### Decision Trees (entropy)")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-dt_entropy_test_confusion_matrix.pdf", "Confusion Matrix")
        with col_2:
            show_asset("2.0-dt_entropy_test_classification_report.pdf", "Classification report")

    with tab_bag:
        st.markdown("### Bagging")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-bagging_test_confusion_matrix.pdf", "Confusion Matrix")
        with col_2:
            show_asset("2.0-bagging_test_classification_report.pdf", "Classification report")

    with tab_rf:
        st.markdown("### Random Forest")
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("2.0-rf_test_confusion_matrix.pdf", "Confusion Matrix")
        with col_2:
            show_asset("2.0-rf_test_classification_report.pdf", "Classification report")

    with tab_dnn:
        st.markdown("### DNN with images 256 x 256")
        st.markdown("#### Learning curve")
        show_asset("3.0-dnn_training_history_metrics_256_GPU.pdf", "Training learning curves")


        col_1, col_2 = st.columns(2)
        with col_1:
            st.markdown("#### Test evaluation")
            show_asset("3.0-dnn_test_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
        with col_2:
            st.markdown("#### Validation evaluation")
            show_asset("3.0-dnn_validation_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
       
        col_1, col_2 = st.columns(2)
        with col_1:
            show_png("3.0-dnn_test_classification_report_256_GPU.png", "Classification report")
        with col_2:
            show_png("3.0-dnn_validation_classification_report_256_GPU.png", "Classification report")

        st.markdown("### DNN with images 64 x 64")
        st.markdown("#### Learning curve")
        show_asset("3.0-dnn_training_history_metrics_64_CPU.pdf", "Training learning curves")

        col_1, col_2 = st.columns(2)
        with col_1:
            st.markdown("#### Test evaluation")
            show_png("3.0-dnn_test_confusion_matrix_64_GPU.png", "Confusion Matrix")
        with col_2:
            st.markdown("#### Validation evaluation")
            show_png("3.0-dnn_validation_confusion_matrix_64_GPU.png", "Confusion Matrix")
        
        col_1, col_2 = st.columns(2)
        with col_1:
            show_png("3.0-dnn_test_classification_report_64_GPU.png", "Classification report")
        with col_2:
            show_png("3.0-dnn_validation_classification_report_64_GPU.png", "Classification report")


    with tab_cnn:
        st.markdown("### CNN")
        
        st.markdown("#### Learning curve")
        show_asset("3.1-cnn_training_history_metrics_256_GPU.pdf", "Training learning curves")

        col_1, col_2 = st.columns(2)
        with col_1:
            st.markdown("#### Test evaluation")
            show_asset("3.1-cnn_test_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
        with col_2:
            st.markdown("#### Validation evaluation")
            show_asset("3.1-cnn_validation_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
      
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("3.0-cnn_test_classification_report_table_256_GPU.pdf", "Classification report")
        with col_2:
            show_asset("3.0-cnn_validation_classification_report_table_256_GPU.pdf", "Classification report")
    
    with tab_eff:
        st.markdown("### EfficientNetB1")

        st.markdown("#### Learning curve")
        show_asset("3.0-efficientnet_training_history_metrics_256_GPU.pdf", "Training learning curves")

        st.markdown("#### Learning curve after the finetuning")
        show_asset("3.0-efficientnet_finetune_training_history_metrics_256_GPU.pdf", "Training learning curves")

        col_1, col_2 = st.columns(2)
        with col_1:
            st.markdown("#### Test evaluation")
            show_asset("3.0-efficientnet_test_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
        with col_2:
            st.markdown("#### Validation evaluation")
            show_asset("3.0-efficientnet_validation_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
        
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("3.0-efficientnet_test_classification_report_table_256_GPU.pdf", "Classification report")
        with col_2:
            show_asset("3.0-efficientnet_validation_classification_report_table_256_GPU.pdf", "Classification report")


    with tab_res:
        st.markdown("### ResNet50")
        st.markdown("#### Learning curve")
        show_asset("3.3-resnet_training_history_metrics_256_GPU.pdf", "Training learning curves")
        
        st.markdown("#### Learning curve after the finetuning")
        show_asset("3.0-resnet_finetune_training_history_metrics_256_GPU.pdf", "Training learning curves")

        col_1, col_2 = st.columns(2)
        with col_1:
            st.markdown("#### Test evaluation")
            show_asset("3.0-resnet_test_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
        with col_2:
            st.markdown("#### Validation evaluation")
            show_asset("3.3-resnet_validation_confusion_matrix_256_GPU.pdf", "Confusion Matrix")
        
        col_1, col_2 = st.columns(2)
        with col_1:
            show_asset("3.0-resnet_test_classification_report_table_256_GPU.pdf", "Classification report")
        with col_2:
            show_asset("3.0-resnet_validation_classification_report_table_256_GPU.pdf", "Classification report")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Live Prediction
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Live Prediction":
    st.title("Live prediction")
    st.markdown("Upload a leaf image to get an automated diagnosis.")
    st.divider()
  
    col_upload, col_settings = st.columns(2)
    with col_upload:
        st.markdown("##### Upload an image")
        uploaded_file = st.file_uploader("",
            type=["jpg", "jpeg", "png"],
            help="Best results: centered leaf, plain background, good lighting"
        )
        
        if uploaded_file is not None:
            # ── True label selector ───────────────────────────────────────────
            encoder  = load_dl_encoder()
            true_label = uploaded_file.name[:-4]
            #true_label = st.selectbox(
            #    "Select the true class (folder name)",
            #    options=["— Unknown / skip —"] + sorted(encoder.classes_.tolist()),
            #    index=0,
            #    help="Pick the folder this image came from to validate the prediction")
        
        st.markdown("##### Select model")
        model_choice = st.selectbox(
            "",
            ["Logistic Regression", "SVM", "Decision Trees (gini)", "Decision Trees (entropy)",
             "Bagging", "Random Forest", "DNN 256x256", "DNN 64x64", "CNN", "EfficientNetB1", "ResNet50"],
            help="CNN and transfer learning models give the best results"
        )
        
        
        if model_choice == 'CNN':
            show_gradcam = st.checkbox(
                "Show Grad-CAM heatmap",
                value=True,
                help="Available for CNN only"
            )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded image", width='stretch')

        else:
            st.markdown("#### Upload an image above.")
            st.markdown("""
            **Tips for best results:**
            - Clear, well-lit photo of a single leaf
            - CNN / transfer learning models work best on images similar to PlantVillage (gray background, centered leaf)
            - Note that field photos with natural backgrounds may produce lower confidence scores
            """)

    with col_settings:
        if uploaded_file is not None:
            try:
                with st.spinner(f"Running {model_choice}..."):

                    scaler   = load_scaler()
                    probs    = None
                    pred_idx = None
                    model    = None

                    if model_choice in DL_IMG_SIZES:
                        model_file = {
                            "DNN 256x256":    "dnn_model_256",
                            "DNN 64x64":      "dnn_model_64",
                            "CNN":            "cnn_model",
                            "ResNet50":       "resnet_model",
                            "EfficientNetB1": "efficientnet_model",
                        }[model_choice]
                        encoder  = load_dl_encoder()
                        model     = load_dl_model(model_file)
                        img_array = preprocess_for_dl(image, DL_IMG_SIZES[model_choice])
                        probs     = model.predict(img_array, verbose=0)[0]
                        pred_idx  = int(np.argmax(probs))

                    else:
                        model_file = {
                            "Logistic Regression":        "logistic_regression",
                            "SVM":                        "svm",
                            "Decision Trees (gini)":      "decision_trees_gini",
                            "Decision Trees (entropy)":   "decision_trees_entropy",
                            "Bagging":                    "bagging",
                            "Random Forest":              "random_forest",

                        }[model_choice]
                        encoder  = load_ml_encoder()
                        ml_model = load_ml_model(model_file)
                        pca      = load_pca()
                        features = extract_handcrafted_features(image)
                        allfeatures = preprocess_for_ml(image, pca, scaler)
                        pred_idx = int(ml_model.predict(allfeatures)[0])
                        if hasattr(ml_model, "predict_proba"):
                            probs = ml_model.predict_proba(allfeatures)[0]

                    # Result display
                    top_label = encoder.classes_[pred_idx]
                    parts     = top_label.split("___")
                    species   = parts[0].replace("_", " ")
                    disease   = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"
                    
                    st.markdown("##### Diagnosis")
                    predicted_text = (f"**Predicted species:** {species}  \n"
                                f"**Predicted status:** {disease}")

                    if true_label == "— Unknown / skip —":
                        # No ground truth — show neutral
                        st.info(f"{predicted_text}")

                    elif true_label == top_label:
                        # Correct prediction → green
                        st.success(f"Correct!  \n{predicted_text}")

                    else:
                        # Wrong prediction → red + show true label
                        true_parts   = true_label.split("___")
                        true_species = true_parts[0].replace("_", " ")
                        true_disease = (true_parts[1].replace("_", " ")
                                        if len(true_parts) > 1 else "Unknown")
                        st.error(
                            f"Incorrect  \n"
                            f"{predicted_text}"
                        )

                    if probs is not None:
                        confidence = float(probs[pred_idx])
                        st.markdown("##### Confidence")
                        st.progress(confidence, text=f"{confidence:.1%}")
                        if confidence >= 0.90:
                            st.caption("High confidence")
                        elif confidence >= 0.70:
                            st.caption("Moderate confidence — consider expert review")
                        else:
                            st.caption("Low confidence — expert review recommended")
                            
            except FileNotFoundError as e:
                st.warning(f"Model file not found: {e}\n"
                            f"Ensure `.pkl` / `.keras` files are in `{MODEL_DIR}/`")
            except Exception as e:
                st.error(f"Prediction error: {e}")

            if model_choice == 'CNN':
                if show_gradcam:
                    interactive_gradcam(img_array, model)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Comparison":
    st.title("Model Comparison")

    st.divider()

    with st.spinner("Calculating metrics for all models..."):
        dynamic_metrics = get_all_model_metrics()

    if not dynamic_metrics:
        st.warning("No model results found. Please run evaluations first.")
    else:
        df = pd.DataFrame(dynamic_metrics).T.reset_index()
        df.columns = ["Model", "Accuracy", "Macro F1", "Weighted F1", "Type"]
        df = df.sort_values("Weighted F1")

    col1, col2 = st.columns([0.6,0.35])
    with col1:
        st.markdown("### Model Performance Overview")
        fig, ax = plt.subplots(figsize=(11, 8))
        bar_colors = [TYPE_COLORS[t] for t in df["Type"]]
        bars = ax.barh(df["Model"], df["Weighted F1"],
                    color=bar_colors, edgecolor="white", height=0.6)
        ax.set_xlabel("Weighted F1")
        ax.set_xlim(0, 1.08)
        ax.set_title("Model Weighted F1 Comparison — PlantVillage Dataset")
        for bar, val in zip(bars, df["Weighted F1"]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2%}", va="center", fontsize=9)
        legend_els = [mpatches.Patch(facecolor=v, label=k) for k, v in TYPE_COLORS.items()]
        ax.legend(handles=legend_els, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("### Key Takeaways")
        st.info("""
        - **SVM with GridSearch** is the best classical ML model (85%) — strong nonlinear boundary learning from handcrafted features
        - **DNN** plateaus around 76% regardless of resolution (64x64 vs 256x256), confirming the bottleneck is architectural
        - **CNN** achieves 98% by preserving spatial hierarchies — the single biggest performance jump in the project
        - **Transfer learning** converges in ~15 epochs vs 25 for the custom CNN, leveraging pretrained ImageNet features
        - **ResNet50** is recommended for deployment — highest macro F1, stable training, strong minority class performance
        """)

    st.divider()

    types = st.multiselect(
        "Filter by model type",
        options=df["Type"].unique().tolist(),
        default=df["Type"].unique().tolist()
    )
    df_f = df[df["Type"].isin(types)].sort_values("Accuracy", ascending=False)

    st.dataframe(
        df_f.style
            .format({"Accuracy": "{:.2%}", "Macro F1": "{:.2%}", "Weighted F1": "{:.2%}"})
            .background_gradient(subset=["Accuracy", "Macro F1", "Weighted F1"], cmap="Greens"),
        width='stretch',
        hide_index=True
    )
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        df_ac_sorted = df_f.sort_values("Accuracy")
        st.markdown("**Accuracy**")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(df_ac_sorted["Model"], df_ac_sorted["Accuracy"],
                color=[TYPE_COLORS[t] for t in df_ac_sorted["Type"]], edgecolor="white")
        ax.set_xlim(0, 1.1)
        for i, v in enumerate(df_ac_sorted["Accuracy"]):
            ax.text(v + 0.01, i, f"{v:.2%}", va="center", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.markdown("**Macro F1**")
        df_f1_sorted = df_f.sort_values("Macro F1")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(df_f1_sorted["Model"], df_f1_sorted["Macro F1"],
                color=[TYPE_COLORS[t] for t in df_f1_sorted["Type"]], edgecolor="white")
        ax.set_xlim(0, 1.1)
        for i, v in enumerate(df_f1_sorted["Macro F1"]):
            ax.text(v + 0.01, i, f"{v:.2%}", va="center", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)


    #st.divider()
    #st.markdown("### Note on Input Resolution")
    #st.warning("""
    #Models were not trained on identical input resolutions:\\
    #DNN 64x64 and 256x256, CNN 256x256, EfficientNetB1 240x240, ResNet50 224x224.
    #The DNN experiment at full 256x256 resolution confirmed that resolution is not the
    #limiting factor but the architecture is. Flattening discards spatial relationships regardless of resolution.
    #""")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — Model Interpretability
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Interpretability":
    st.title("Model Interpretability")
    st.markdown("Understanding what the CNN has learned and why it works.")
    st.divider()

    tab1, tab2 = st.tabs(["Grad-CAM", "Feature Maps"])

    with tab1:
        st.markdown("### Grad-CAM: Layer-by-Layer Feature Progression")
        st.markdown("""
        | Layer | What is learned |
        |---|---|
        | Conv Layer 1 | Low-level: edges, leaf margins, veins |
        | Conv Layer 2 | Mid-level: texture clusters, surface patterns|
        | Conv Layer 3 | High-level: necrotic lesions, disease markers |
        | Conv Layer 4 | High-level: necrotic lesions, disease markers|
        """)

        show_asset("3.1-cnn_grad_cam_visualization_256_GPU.pdf", "Grad-CAM heatmaps across the three convolutional layers")
        st.success("""
        The CNN progressively builds from low-level edge detection to high-level
        pathological markers — the same hierarchy a plant pathologist would use.
        This confirms the model is not memorising background artefacts.
        """)


    with tab2:
        st.markdown("### CNN Feature Maps")
        st.markdown("""
        | Layer | Filters | What is learned |
        |---|---|---|
        | Conv Layer 1 | 32 | Edges, orientations, leaf outline |
        | Conv Layer 2 | 64 | Textures, surface irregularities |
        | Conv Layer 3 | 128 | Disease-specific spatial patterns |
        | Conv Layer 4 | 128 | Highly abstract pathological markers |
        """)
        st.info("""
        As depth increases, filters become increasingly sparse and selective.
        Most filters produce near-zero activations for a given image, with only
        a few responding strongly to the specific disease pattern present.
        This is the hallmark of a well-trained convolutional network.
        """)
        col1,col2 = st.columns(2)
        with col1:
            show_asset("3.1-cnn_feature_maps_visualization_conv_layer1_img3_256_GPU.pdf", "Feature maps visualization of convolutional layer 1")
        with col2:
            show_asset("3.1-cnn_feature_maps_visualization_conv_layer2_img3_256_GPU.pdf", "Feature maps visualization of convolutional layer 2")
        
        col1,col2 = st.columns(2)
        with col1:
            show_asset("3.1-cnn_feature_maps_visualization_conv_layer3_img3_256_GPU.pdf", "Feature maps visualization of convolutional layer 3")
        with col2:
            show_asset("3.1-cnn_feature_maps_visualization_conv_layer4_img3_256_GPU.pdf", "Feature maps visualization of convolutional layer 4")


elif page == "Conclusion & Future Directions":
    st.title("Conclusion & Future Directions")
    st.divider()

    st.markdown("### Conclusion")
    st.success("""
            - Classical machine learning models are not suitable for plant classification task\n
            - Deep learning models achieve high performances
            - Convolutional layers are needed to extract the spatial features\n
            - ResNet50 is the best performing model for deployment""")    

    st.markdown("### Future Directions")
    st.info("""
            - Testing on out-of-distribution field images with more realistic agricultural conditions \n
            - Extending the pipeline to a mobile-deployable format \n
            - Drone-based monitoring systems""")