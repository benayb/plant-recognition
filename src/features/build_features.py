"""
src/features/build_features.py

All preprocessing steps for the plant recognition project.
Turns raw data (CSV + images) into model-ready feature matrices.

Available functions
-------------------
  Shared
    load_and_clean      — load CSV, add helper columns, drop blurry images

  Classical ML pipeline  (2_0-machine-learning-modeling)
    flatten_images      — read images from disk, resize, normalise, flatten
    apply_pca           — PCA dimensionality reduction on flattened images
    combine_features    — stack PCA components with handcrafted features
    split_and_scale     — stratified split + StandardScaler + LabelEncoder

  Deep learning pipeline  (3_0-dnn, 3_1-cnn, 3_2-resnet, 3_3-efficientnet)
    stratified split    — stratified train/test/val split
    load_datasets       — loads already split csv datasets
    make_tf_datasets    — tf.data.Dataset (train/val/test)

Usage
-----
    from src.features.build_features import (
        load_and_clean,
        flatten_images, apply_pca, combine_features, split_and_scale,
        stratified_split, load_datasets, make_tf_datasets,
    )
"""

import numpy as np
import pandas as pd
import cv2
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import tensorflow as tf


# ============================================================================
# 1. Load CSV and remove blurry images  (shared by all notebooks)
# ============================================================================

def load_and_clean(csv_path, sep=';', blur_quantile=0.01):
    """
    Load the dataset CSV, add helper columns, and drop the blurriest images.

    Parameters
    ----------
    csv_path      : str   — path to df_village.csv
    sep           : str   — CSV separator (default ';')
    blur_quantile : float — rows below this Laplacian variance quantile are dropped

    Returns
    -------
    df_clean : pd.DataFrame
    """
    df = pd.read_csv(csv_path, sep=sep)

    df[['species', 'disease']] = df['class'].str.split('___', expand=True)
    df['health_status'] = df['class'].apply(
        lambda x: 0 if 'healthy' in x.lower() else 1
    )

    threshold = df['blur'].quantile(blur_quantile)
    df_clean  = df[df['blur'] >= threshold].copy()

    print(f"Blurriness threshold (q={blur_quantile}): {threshold:.4f}")
    print(f"Rows after cleaning : {len(df_clean):,} / {len(df):,} "
          f"({len(df) - len(df_clean):,} removed)")

    return df_clean


# ============================================================================
# 2. Classical ML — flatten images
# ============================================================================

def flatten_images(df, target_size=(64, 64), dtype=np.float32):
    """
    Read images from disk, resize, normalise to [0, 1], and flatten to 1-D.

    Parameters
    ----------
    df          : pd.DataFrame  — must contain an 'image_path' column
    target_size : tuple         — (width, height) to resize images to
    dtype       : np.dtype      — output array dtype

    Returns
    -------
    img_matrix : np.ndarray, shape (n_samples, width * height * 3)
    """
    flattened = []

    for path in df['image_path']:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
        flattened.append(img.flatten())

    img_matrix = np.array(flattened)
    print(f"Flattened image matrix shape: {img_matrix.shape}")
    return img_matrix


# ============================================================================
# 3. Classical ML — PCA
# ============================================================================

def apply_pca(img_matrix, n_components=10, seed=42):
    """
    Fit and apply PCA to the flattened image matrix.

    Parameters
    ----------
    img_matrix   : np.ndarray  — output of flatten_images()
    n_components : int         — number of PCA components to keep
    seed         : int         — random state

    Returns
    -------
    X_pca : np.ndarray, shape (n_samples, n_components)
    pca   : fitted sklearn PCA object  (save for inference)
    """
    pca   = PCA(n_components=n_components, random_state=seed)
    X_pca = pca.fit_transform(img_matrix)

    explained = pca.explained_variance_ratio_.sum()
    print(f"PCA shape: {X_pca.shape} — explained variance: {explained:.1%}")

    return X_pca, pca


# ============================================================================
# 4. Classical ML — combine PCA + handcrafted features
# ============================================================================

HANDCRAFTED_COLS = [
    'blue', 'green', 'red',
    'h_std', 's_std', 'v_std',
    'glcm_contrast', 'glcm_homogeneity',
    'edge_density', 'blur',
]


def combine_features(X_pca, df_clean, feature_cols=None):
    """
    Horizontally stack PCA components with handcrafted image features.

    Parameters
    ----------
    X_pca        : np.ndarray    — output of apply_pca()
    df_clean     : pd.DataFrame  — cleaned dataframe
    feature_cols : list or None  — columns to use; defaults to HANDCRAFTED_COLS

    Returns
    -------
    X_combined : np.ndarray, shape (n_samples, n_pca + n_handcrafted)
    """
    if feature_cols is None:
        feature_cols = HANDCRAFTED_COLS

    img_features = df_clean[feature_cols].values
    X_combined   = np.hstack([X_pca, img_features])

    print(f"Combined feature matrix: {X_combined.shape} "
          f"({X_pca.shape[1]} PCA + {img_features.shape[1]} handcrafted)")

    return X_combined


# ============================================================================
# 5. Classical ML — stratified split + scaling + label encoding
# ============================================================================

def split_and_scale(X, y, test_size=0.2, seed=12):
    """
    Stratified train/test split with StandardScaler and LabelEncoder.

    Parameters
    ----------
    X         : np.ndarray  — combined feature matrix
    y         : pd.Series   — raw string class labels
    test_size : float       — fraction for test set
    seed      : int         — random state

    Returns
    -------
    X_train_scaled  : np.ndarray
    X_test_scaled   : np.ndarray
    y_train_encoded : np.ndarray   — integer labels
    y_test_encoded  : np.ndarray   — integer labels
    scaler          : fitted StandardScaler  (save for inference)
    encoder         : fitted LabelEncoder    (save for inference)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    encoder         = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)
    y_test_encoded  = encoder.transform(y_test)

    print(f"Train: {X_train_scaled.shape[0]:,} | "
          f"Test: {X_test_scaled.shape[0]:,} | "
          f"Classes: {len(encoder.classes_)}")

    return X_train_scaled, X_test_scaled, y_train_encoded, y_test_encoded, scaler, encoder


# ============================================================================
# 6. Deep learning — build tf.data.Dataset pipeline
# ============================================================================

def stratified_split(df_clean,train_size=0.7, save_folder=None, seed=42):
    """
    Stratified train/test/val split.

    Parameters
    ----------
    df_clean   : pd.Dataframe
    train_size : float       — fraction for train set
    seed       : int         — random state

    Returns
    -------
    train_df  : pd.Dataframe
    val_df    : pd.Dataframe
    test_df   : pd.Dataframe

    """

    # Stratified 70 / 15 / 15 split
    train_df, temp_df = train_test_split(
        df_clean,
        test_size=1 - train_size,
        stratify=df_clean['class'],
        random_state=seed
    )
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df['class'],
        random_state=seed
    )

    train_df.to_csv(f"{save_folder}/train_df.csv", index=False)
    val_df.to_csv(f"{save_folder}/val_df.csv", index=False)
    test_df.to_csv(f"{save_folder}/test_df.csv", index=False)

    return train_df, val_df, test_df


def load_datasets(train_df_csv_path, val_df_csv_path, test_df_csv_path):
    """
    Loads already split csv datasets.

    Parameters
    ----------
    train_df_csv_path : str   — path to train_df.csv
    val_df_csv_path   : str   — path to val_df.csv
    test_df_csv_path  : str   — path to test_df.csv
 

    Returns
    -------
    train_df  : pd.Dataframe
    val_df    : pd.Dataframe
    test_df   : pd.Dataframe

    """

    train_df = pd.read_csv(train_df_csv_path)
    val_df = pd.read_csv(val_df_csv_path)
    test_df = pd.read_csv(test_df_csv_path)

    return train_df, val_df, test_df


def make_tf_datasets(train_df, val_df, test_df, img_size=(256, 256), batch_size=32,
                     train_size=0.7, seed=42):
    """
    Build train / val / test tf.data.Datasets from a cleaned dataframe.

    Handles stratified splitting (70/15/15), LabelEncoder, one-hot encoding,
    batching, and prefetching. Used by DNN, CNN, ResNet, and EfficientNet.

    Parameters
    ----------
    df_clean   : pd.DataFrame  — output of load_and_clean()
    img_size   : tuple         — (height, width) to resize images to
    batch_size : int
    train_size : float         — fraction for training (remainder split 50/50 val/test)
    seed       : int

    Returns
    -------
    train_dataset : tf.data.Dataset
    val_dataset   : tf.data.Dataset
    test_dataset  : tf.data.Dataset
    encoder       : fitted LabelEncoder  (use encoder.classes_ for class names)
    """
    # Label encoding
    encoder = LabelEncoder()
    train_df = train_df.copy()
    val_df   = val_df.copy()
    test_df  = test_df.copy()

    train_df['label_encoded'] = encoder.fit_transform(train_df['class'])
    val_df['label_encoded']   = encoder.transform(val_df['class'])
    test_df['label_encoded']  = encoder.transform(test_df['class'])

    num_classes = len(encoder.classes_)

    # tf.data pipeline
    def process_path(file_path, label):
        img = tf.io.read_file(file_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.resize(img, img_size)
        return img, tf.one_hot(label, num_classes)

    def build_ds(df, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices(
            (df['image_path'].values, df['label_encoded'].values)
        )
        ds = ds.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
        if shuffle:
            ds = ds.shuffle(1000, seed=seed)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    train_dataset = build_ds(train_df, shuffle=True)
    val_dataset   = build_ds(val_df)
    test_dataset  = build_ds(test_df)

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | "
          f"Test: {len(test_df):,} | Classes: {num_classes}")

    return train_dataset, val_dataset, test_dataset, encoder
