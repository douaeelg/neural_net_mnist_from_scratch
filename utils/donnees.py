"""Chargement de MNIST et découpage entraînement / validation / test."""
import os

import numpy as np

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def preparer(images):
    """Images 28x28 en 0..255 -> lignes de 784 valeurs dans [0, 1]."""
    return images.reshape(len(images), -1) / 255.0


def charger_mnist(chemin, n_train=None, n_validation=10000):
    """Renvoie {"train": (X, Y), "validation": (X, Y), "test": (X, Y)}."""
    if not os.path.exists(chemin):
        raise SystemExit(f"Fichier absent : {chemin}\nTélécharge-le ici : {URL}")
    with np.load(chemin) as d:
        X, y, Xt, yt = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    I = np.eye(10)
    coupe = len(X) - n_validation
    if n_validation < 1 or coupe < 1:
        raise SystemExit("N_VALIDATION doit laisser des images pour chaque partie")
    n = coupe if n_train is None else min(n_train, coupe)
    return {
        "train": (preparer(X[:n]), I[y[:n]]),
        "validation": (preparer(X[coupe:]), I[y[coupe:]]),
        "test": (preparer(Xt), I[yt]),
    }
