Plant Recognition Project
==============================

This repo is for image classification project on PlantVillage Dataset.

Project Organization
------------

    ├── LICENSE
    ├── README.md             <- The top-level README for developers using this project.
    ├── data                  <- Should be in your computer but not on Github (only in .gitignore)
    │   ├── csv               <- The csv data sets for loading.
    │   ├── newplantdiseases  <- The other datasets for data exploration.
    │   ├── nonsegmentedv2    <- The other datasets for data exploration.
    │   ├── plantdisease      <- The other datasets for data exploration.
    │   ├── plantseedlings    <- The other datasets for data exploration.
    │   └── plantvillage      <- The original, immutable data dump.
    │
    ├── models             <- Trained and serialized models, model predictions, or model summaries
    │
    ├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
    │                         the creator's name, and a short `-` delimited description, e.g.
    │                         `1.0-benay-data-exploration`.
    │
    ├── references         <- Data dictionaries, manuals, links, and all other explanatory materials.
    │
    ├── reports            <- The project reports as PDF
    │   └── figures        <- Generated graphics and figures to be used in reporting
    │
    ├── requirements.txt   <- The requirements file for reproducing the analysis environment.
    │
    ├── src                <- Source code for use in this project.
    │   ├── __init__.py    <- Makes src a Python module
    │   │
    │   ├── features       <- Scripts to turn raw data into features for modeling
    │   │   └── build_features.py
    │   │
    │   ├── models         <- Scripts to train models and then use trained models to make
    │   │   │                 predictions
    │   │   ├── train_ml_model.py
    │   │   ├── dnn_model.py
    │   │   ├── cnn_model.py
    │   │   ├── efficientnet_model.py
    │   │   └── resnet_model.py
    │   │
    │   ├── visualization  <- Scripts to create exploratory and results oriented visualizations
    │   │   └── visualize.py

--------

<p><small>Project based on the <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>. #cookiecutterdatascience</small></p>
