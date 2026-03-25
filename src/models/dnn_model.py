"""
src/models/dnn_model.py

Dense Neural Network for plant disease classification.

Usage
-----
    from src.models.dnn_model import build_dnn_model

    model = build_dnn_model(num_classes=38, img_size=(256, 256),
                            dense_size=64, resizing=True, lr=0.00001)
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Rescaling, Resizing,
    Flatten, Dense, Dropout, BatchNormalization,
)


def build_dnn_model(num_classes, img_size=(256, 256),
                    dense_size=64, resizing=True,
                    lr=0.00001, loss='categorical_crossentropy'):
    """
    Build and compile a Dense Neural Network.

    Optionally resizes images inside the model before flattening,
    which dramatically reduces the number of parameters.

    Parameters
    ----------
    num_classes : int    — number of output classes
    img_size    : tuple  — (H, W) of incoming images
    dense_size  : int    — resize target (used only if resizing=True)
    resizing    : bool   — add an internal Resizing layer before Flatten
    lr          : float  — Adam learning rate
    loss        : str    — Keras loss function name

    Returns
    -------
    model : compiled Keras Sequential model
    """
    model = Sequential(name='dnn_model')
    model.add(Input(shape=(img_size[0], img_size[1], 3)))

    if resizing:
        model.add(Resizing(dense_size, dense_size))

    model.add(Rescaling(1. / 255))
    model.add(Flatten())

    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.1))

    model.add(Dense(128, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))

    model.add(Dense(64, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))

    model.add(Dense(64, activation='relu'))
    model.add(BatchNormalization())

    model.add(Dense(num_classes, activation='softmax'))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=['precision', 'recall', 'accuracy'],
    )
    return model
