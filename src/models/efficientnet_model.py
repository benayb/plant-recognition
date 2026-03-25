"""
src/models/efficientnet_model.py

Transfer learning model using EfficientNetB1 for plant disease classification.

Usage
-----
    from src.models.efficientnet_model import build_efficientnet_model

    model, backbone = build_efficientnet_model(num_classes=38, lr=1e-4)

    # Fine-tuning — unfreeze last 20 layers and recompile
    fine_tune(model, backbone, lr=1e-5)
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import EfficientNetB1


# Native input size expected by EfficientNetB1
INPUT_SIZE = (240, 240)


def build_efficientnet_model(num_classes, lr=1e-4,
                              loss='categorical_crossentropy'):
    """
    Build and compile an EfficientNetB1 transfer learning model.

    The backbone is frozen by default — only the custom head is trained
    in the first phase. Call fine_tune() to unfreeze the top layers.

    Parameters
    ----------
    num_classes : int   — number of output classes
    lr          : float — Adam learning rate for the head-training phase
    loss        : str   — Keras loss function name

    Returns
    -------
    model    : compiled Keras Sequential model
    backbone : the EfficientNetB1 base model (pass to fine_tune() later)
    """
    backbone = EfficientNetB1(
        include_top=False,
        input_shape=(INPUT_SIZE[0], INPUT_SIZE[1], 3)
    )
    backbone.trainable = False   # freeze for head training

    model = Sequential([
        backbone,
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.2),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(64,  activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax'),
    ], name='efficientnet_model')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=['precision', 'recall', 'accuracy'],
    )
    return model, backbone


def fine_tune(model, backbone, unfreeze_last=20, lr=1e-5,
              loss='categorical_crossentropy'):
    """
    Unfreeze the last N layers of the backbone and recompile for fine-tuning.

    Call this after the head-training phase has converged, then run
    model.fit() again with fewer epochs and a lower learning rate.

    Parameters
    ----------
    model          : Keras model  — output of build_efficientnet_model()
    backbone       : Keras model  — the backbone returned alongside model
    unfreeze_last  : int          — number of backbone layers to unfreeze
    lr             : float        — lower learning rate for fine-tuning
    loss           : str          — Keras loss function name
    """
    backbone.trainable = True
    for layer in backbone.layers[:-unfreeze_last]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=['precision', 'recall', 'accuracy'],
    )
    print(f"Fine-tuning: last {unfreeze_last} backbone layers unfrozen, lr={lr}")
