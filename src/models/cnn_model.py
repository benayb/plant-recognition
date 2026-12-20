"""
src/models/cnn_model.py

Convolutional Neural Network for plant disease classification.

Usage
-----
    from src.models.cnn_model import build_cnn_model

    model = build_cnn_model(num_classes=38, img_size=(256, 256), lr=0.0001)
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Rescaling, Conv2D, MaxPooling2D,
    Flatten, Dense, Dropout, GlobalAveragePooling2D
)


def build_cnn_model(num_classes, img_size=(256, 256),
                    lr=0.0001, loss='categorical_crossentropy'):
    """
    Build and compile a 4-block Convolutional Neural Network.

    Architecture
    ------------
    Input → Rescaling → [Conv2D → MaxPool] × 3 → Flatten → Dense → Dropout → Softmax

    Parameters
    ----------
    num_classes : int    — number of output classes
    img_size    : tuple  — (H, W) of incoming images
    lr          : float  — Adam learning rate
    loss        : str    — Keras loss function name

    Returns
    -------
    model : compiled Keras functional model
    """
    inputs = Input(shape=(img_size[0], img_size[1], 3), name='Input')

    x = Rescaling(1. / 255)(inputs)

    # Block 1
    x = Conv2D(32, (3, 3), padding='valid', activation='relu', name='conv_layer1')(x)
    x = MaxPooling2D((2, 2), name='max_pooling_layer1')(x)

    # Block 2
    x = Conv2D(64, (3, 3), padding='same', activation='relu', name='conv_layer2')(x)
    x = MaxPooling2D((2, 2), name='max_pooling_layer2')(x)

    # Block 3
    x = Conv2D(128, (3, 3), padding='same', activation='relu', name='conv_layer3')(x)
    x = MaxPooling2D((2, 2), name='max_pooling_layer3')(x)

    # Block 4
    x = Conv2D(128, (3, 3), padding='same', activation='relu', name='conv_layer4')(x)
    x = MaxPooling2D((2, 2), name='max_pooling_layer4')(x)
    x = Dropout(0.3)(x)

    x = GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = Dense(128, activation='relu',name='dense_hidden_layer1')(x)
    x = Dropout(0.4)(x)

    outputs = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs, name='cnn_model')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss,
        metrics=['precision', 'recall', 'accuracy'],
    )
    return model
