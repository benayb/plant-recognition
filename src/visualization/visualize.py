"""
src/visualization/visualize.py

Plotting functions for all models in the plant recognition project.

Available functions
-------------------
  Shared (all models)
    plot_training_curves        — loss / precision / recall / accuracy curves
    plot_confusion_matrix       — normalised heatmap
    plot_classification_report  — per-class precision / recall / f1 heatmap
    get_predictions_and_labels  — inference helper for tf.data.Dataset

  CNN / ResNet / EfficientNet
    grad_cam                    — single Grad-CAM overlay (internal helper)
    show_grad_cam               — Grad-CAM grid across all Conv2D layers
    show_feature_maps           — feature map grid per Conv2D layer

Usage
-----
    from src.visualization.visualize import (
        plot_training_curves,
        plot_confusion_matrix,
        plot_classification_report,
        get_predictions_and_labels,
        show_grad_cam,
        show_feature_maps,
    )
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import metrics
import tensorflow as tf
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.models import Model
from matplotlib.backends.backend_pdf import PdfPages

# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(history, model_name="model", 
                         fig_folder="../reports/figures", save_suffix=""):
    """
    Plot training and validation metrics (loss, precision, recall, accuracy)
    from a Keras history object.

    Parameters
    ----------
    history       : Keras History object returned by model.fit()
    model_name    : str  — used in the plot title and saved filename
    fig_folder    : str  — path to reports/figures directory
    save_suffix   : str  — appended to filename, e.g. image size or experiment tag
    """
    metric_list = ['loss', 'precision', 'recall', 'accuracy']

    plt.figure(figsize=(15, 5))
    plt.suptitle(f'{model_name.upper()} — Training and Validation Metrics')

    for i, metric in enumerate(metric_list):
        plt.subplot(1, 4, i + 1)
        plt.plot(history.history[metric],       label=f'Train {metric.capitalize()}')
        plt.plot(history.history[f'val_{metric}'], label=f'Val {metric.capitalize()}')
        plt.title(metric.capitalize())
        plt.xlabel('Epochs')
        plt.ylabel(metric.capitalize())
        if metric != 'loss':
            plt.ylim(0, 1)
            plt.legend(loc='lower right')
        else:
            plt.legend(loc='upper right')

    plt.tight_layout()
    save_path = f"{fig_folder}/{model_name}_training_metrics_{save_suffix}.pdf"
    plt.savefig(save_path, dpi=300)
    print(f"Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, class_names,
                          title="Confusion Matrix",
                          model_name="model",
                          split="test",
                          fig_folder="../reports/figures",
                          save_suffix=""):
    """
    Plot a normalised confusion matrix heatmap.

    Parameters
    ----------
    y_true       : array-like  — true integer class labels
    y_pred       : array-like  — predicted integer class labels
    class_names  : list        — ordered list of class name strings (encoder.classes_)
    title        : str         — plot title
    model_name   : str         — used in the saved filename
    split        : str         — 'test' or 'val', used in the saved filename
    fig_folder   : str         — path to reports/figures directory
    save_suffix  : str         — optional extra tag appended to filename
    """
    cm = metrics.confusion_matrix(y_true, y_pred, normalize='true')

    plt.figure(figsize=(12, 10))
    plt.title(title)
    sns.heatmap(
        cm,
        cmap='Blues',
        annot=False,
        cbar=True,
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.ylabel('True labels')
    plt.xlabel('Predicted labels')

    suffix = f"_{save_suffix}" if save_suffix else ""
    save_path = f"{fig_folder}/{model_name}_{split}_confusion_matrix{suffix}.pdf"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Classification report
# ---------------------------------------------------------------------------

def df_to_pdf(df_report, save_path):
         
    df_to_show = df_report
    
    with PdfPages(save_path) as pdf:
        fig, ax = plt.subplots(figsize=(9,10))
        ax.axis('tight')
        ax.axis('off')

        table = ax.table(cellText=df_to_show.values,
                         colLabels=df_to_show.columns,
                         cellLoc='center',
                         loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.auto_set_column_width(col=list(range(len(df_to_show.columns))))

        pdf.savefig(fig, bbox_inches='tight')
        plt.close(fig)

    print(f"PDF saved successfully as {save_path}")


def plot_classification_report(y_true, y_pred, class_names,
                                model_name="model",
                                split="test",
                                fig_folder="../reports/figures",
                                save_suffix=""):
    """
    Print and save a per-class classification report as printed dataframe on pdf.

    Parameters
    ----------
    y_true       : array-like  — true integer class labels
    y_pred       : array-like  — predicted integer class labels
    class_names  : list        — ordered list of class name strings
    model_name   : str         — used in the saved filename
    split        : str         — 'test' or 'val'
    fig_folder   : str         — path to reports/figures directory
    save_suffix  : str         — optional extra tag
    """

    report_df = pd.DataFrame(metrics.classification_report(y_true, y_pred, target_names=class_names, output_dict=True)).transpose()
    report_df = report_df.reset_index().rename(columns={"index": "class"})
    report_df = report_df.round(2)
    class_rows = report_df.iloc[:-3].sort_values(by='f1-score', ascending = False)
    avg_rows = report_df.iloc[-3:]
    df_sorted = pd.concat([class_rows, avg_rows])

    suffix = f"_{save_suffix}" if save_suffix else ""
    save_path = f"{fig_folder}/{model_name}_{split}_classification_report{suffix}.pdf"
    df_to_pdf(df_sorted, save_path)
    print(f"Saved: {save_path}")

    return df_sorted


# ---------------------------------------------------------------------------
# Helper used inside notebooks to extract true/predicted labels from a dataset
# ---------------------------------------------------------------------------

def get_predictions_and_labels(dataset, model):
    """
    Run inference on a tf.data.Dataset and return aligned true/predicted labels.

    Parameters
    ----------
    dataset : tf.data.Dataset  — batched dataset yielding (images, one-hot labels)
    model   : Keras model

    Returns
    -------
    y_true : np.ndarray  — integer true labels
    y_pred : np.ndarray  — integer predicted labels
    """
    true_labels = []
    pred_labels = []

    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        pred_labels.extend(np.argmax(preds, axis=-1))
        true_labels.extend(np.argmax(labels.numpy(), axis=-1))

    return np.array(true_labels), np.array(pred_labels)


# ---------------------------------------------------------------------------
# Grad-CAM  (CNN / ResNet / EfficientNet)
# ---------------------------------------------------------------------------

def grad_cam(image, model, layer_name):
    """
    Compute a Grad-CAM heatmap and superimpose it on the input image.

    Parameters
    ----------
    image      : np.ndarray  — single image (H, W, 3), uint8 or float
    model      : Keras model
    layer_name : str         — Conv2D layer to visualise

    Returns
    -------
    superimposed    : np.ndarray  — blended heatmap + image, values in [0, 1]
    predicted_class : int         — argmax class index
    """
    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    image_batch = tf.expand_dims(image, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch)
        predicted_class = tf.argmax(predictions[0])
        loss = predictions[:, predicted_class]

    grads        = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs[0]), axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = (heatmap / tf.math.reduce_max(heatmap)).numpy()

    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (image_batch.shape[1], image_batch.shape[2])
    ).numpy()
    heatmap_resized = np.squeeze(heatmap_resized, axis=-1)
    heatmap_colored = plt.cm.jet(heatmap_resized)[..., :3]
    superimposed   = np.clip(heatmap_colored * 0.7 + image / 255.0, 0, 1)

    return superimposed, int(predicted_class)


def show_grad_cam(images, model, model_name="model",
                  fig_folder="../reports/figures"):
    """
    Plot Grad-CAM heatmaps for a batch of images across every Conv2D layer.

    Works for any CNN-based model (custom CNN, ResNet, EfficientNet).

    Parameters
    ----------
    images     : np.ndarray  — batch (N, H, W, 3), uint8
    model      : Keras model
    model_name : str         — used in the filename
    fig_folder : str         — path to reports/figures/
    """
    conv_layers = [l.name for l in model.layers if isinstance(l, Conv2D)]
    n_images    = images.shape[0]

    plt.figure(figsize=(12, 8))
    for j, layer in enumerate(conv_layers):
        for i in range(n_images):
            plt.subplot(len(conv_layers), n_images, i + 1 + j * n_images)
            overlay, _ = grad_cam(images[i], model, layer)
            plt.imshow(overlay)
            plt.title(f'Grad-CAM\n{layer}', fontsize=7)
            plt.axis('off')

    plt.tight_layout()
    save_path = f"{fig_folder}/{model_name}_grad_cam.pdf"
    plt.savefig(save_path, dpi=150)
    print(f"Saved: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Feature maps  (CNN / ResNet / EfficientNet)
# ---------------------------------------------------------------------------

def show_feature_maps(image, model, model_name="model",
                      fig_folder="../reports/figures"):
    """
    Visualise feature maps for every Conv2D layer in a model.

    One PDF is saved per layer.

    Parameters
    ----------
    image      : np.ndarray  — single image (H, W, 3)
    model      : Keras model
    model_name : str         — used in filenames
    fig_folder : str         — path to reports/figures/
    """

    conv_layers = [l.name for l in model.layers if isinstance(l, Conv2D)]

    for layer_name in conv_layers:
        conv_model   = Model(inputs=model.input,
                             outputs=model.get_layer(layer_name).output)
        feature_maps = tf.squeeze(
            conv_model.predict(tf.expand_dims(image, axis=0), verbose=0)
        )

        n_filters = feature_maps.shape[-1]
        grid      = int(np.ceil(np.sqrt(n_filters)))

        plt.figure(figsize=(12, 12))
        for i in range(n_filters):
            plt.subplot(grid, grid, i + 1)
            plt.imshow(feature_maps[..., i])
            plt.axis('off')
            plt.title(f'filter {i + 1}', fontsize=max(4, 15 - grid))

        plt.suptitle(f'{model_name.upper()} — Feature maps: {layer_name}')
        plt.tight_layout()
        save_path = f"{fig_folder}/{model_name}_feature_maps_{layer_name}.pdf"
        plt.savefig(save_path, dpi=300)
        print(f"Saved: {save_path}")

    plt.show()