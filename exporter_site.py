"""
Exporte un modèle entraîné vers la page web (docs/modele.js).

    python exporter_site.py                    utilise best.npz
    python exporter_site.py --modele autre.npz
"""
import argparse
import json

import numpy as np

import config as c
from utils.donnees import charger_mnist
from utils.entrainement import precision
from utils.sauvegarde import charger_modele


def main():
    a = argparse.ArgumentParser(description="Export du modèle vers docs/modele.js")
    a.add_argument("--modele", default="best.npz")
    o = a.parse_args()

    params, _ = charger_modele(o.modele)
    if not all(np.all(np.isfinite(w)) and np.max(np.abs(w)) < 1e3 for w in params):
        raise SystemExit("Ce modèle a divergé : il faut le ré-entraîner.")

    X, Y = charger_mnist(c.CHEMIN_MNIST, 1, c.N_VALIDATION)["test"]
    # Le premier exemple de test de chaque chiffre, de 0 à 9
    exemples = [int(np.argmax(Y[:, k])) for k in range(10)]
    contenu = {
        "tailles": [params[0].shape[0]] + [w.shape[0] for w in params[1::2]],
        "precision_test": round(precision(params, X, Y), 4),
        "params": [np.round(w, 4).tolist() for w in params],
        "exemples": [np.round(X[i] * 255).astype(int).tolist() for i in exemples],
    }
    with open("docs/modele.js", "w", encoding="utf-8") as f:
        f.write("const MODELE = " + json.dumps(contenu, separators=(",", ":")) + ";\n")
    print(f"docs/modele.js créé, précision test = {contenu['precision_test']:.4f}")


if __name__ == "__main__":
    main()
