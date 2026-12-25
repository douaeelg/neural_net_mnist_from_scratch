"""
Utilise un modèle entraîné.

    python infer.py --evaluer             précision et confusion sur le test
    python infer.py --indice 12           prédit l'image de test numéro 12
    python infer.py --image chiffre.npy   tableau 28x28, 0..255, chiffre clair
                                          sur fond noir (comme MNIST)
"""
import argparse

import numpy as np

import config as c
import nn_normes as nn
from utils.donnees import charger_mnist, preparer
from utils.entrainement import precision
from utils.sauvegarde import charger_modele


def afficher_image(x):
    for ligne in x.reshape(28, 28):
        print("".join(" .:-=+*#%@"[min(9, int(v * 10))] * 2 for v in ligne))


def predire(params, sortie, x):
    Z, _ = nn.forward(params, x.reshape(1, -1))
    s = sortie(Z)[0]
    print("prédiction :", int(np.argmax(Z[0])))
    for k in np.argsort(-Z[0])[:3]:
        print(f"  classe {k} : sortie = {s[k]:.4f}")


def main():
    a = argparse.ArgumentParser(description="Inférence")
    a.add_argument("--modele", default=c.CHEMIN_MODELE)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--evaluer", action="store_true")
    g.add_argument("--indice", type=int)
    g.add_argument("--image")
    o = a.parse_args()

    params, nom_cout = charger_modele(o.modele)
    sortie = nn.COUTS[nom_cout][1]

    if o.image:
        img = np.load(o.image)
        if img.shape != (28, 28):
            raise SystemExit(f"Forme attendue (28, 28), reçue {img.shape}")
        x = preparer(img[None])[0]
        afficher_image(x)
        predire(params, sortie, x)
        return

    X, Y = charger_mnist(c.CHEMIN_MNIST, 1, c.N_VALIDATION)["test"]
    if o.evaluer:
        print(f"précision test = {precision(params, X, Y):.4f}")
        M = np.zeros((10, 10), dtype=int)
        np.add.at(M, (np.argmax(Y, 1), np.argmax(nn.forward(params, X)[0], 1)), 1)
        print("confusion (ligne = vrai chiffre, colonne = prédit)")
        print(M)
    else:
        if not 0 <= o.indice < len(X):
            raise SystemExit(f"L'indice doit être entre 0 et {len(X) - 1}")
        afficher_image(X[o.indice])
        print("vrai chiffre :", int(np.argmax(Y[o.indice])))
        predire(params, sortie, X[o.indice])


if __name__ == "__main__":
    main()
