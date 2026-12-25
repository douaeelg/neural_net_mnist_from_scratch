"""
Compare les normes, les pas ou les architectures.

    python compare.py normes --couches 64
    python compare.py pas --couches 64
    python compare.py tailles

Les réglages se choisissent sur la VALIDATION ; le test ne sert qu'à la fin.
"""
import argparse

import numpy as np

import config as c
import nn_normes as nn
from utils.architecture import construire_tailles, nombre_parametres
from utils.donnees import charger_mnist
from utils.entrainement import entrainer, precision

ETAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
ARCHITECTURES = ([], [32], [128], [128, 64])     # à adapter


def lancer(data, tailles, direction, pas, o, batch=c.BATCH, normalisee=False):
    return entrainer(data["train"], data["validation"], tailles,
                     nn.COUTS[o.cout][0], direction, pas, o.epochs, batch,
                     normalisee, c.LAMBDA, c.P_REG, c.SEED, verbose=False)


def meilleur_eta(data, tailles, direction, o, normalisee):
    """Un même eta n'a pas le même sens d'une norme à l'autre."""
    essais = []
    for eta in ETAS:
        params, h = lancer(data, tailles, direction, nn.PAS["fixe"](eta), o,
                           normalisee=normalisee)
        essais.append((h["precision_val"][-1], eta, params))
    val, eta, params = max(essais, key=lambda e: e[0])
    bord = "  (bord de la grille : élargis ETAS)" if eta in (ETAS[0], ETAS[-1]) else ""
    return (f"eta = {eta:<7g} validation = {val:.4f}  "
            f"test = {precision(params, *data['test']):.4f}{bord}")


def main():
    a = argparse.ArgumentParser(description="Comparaisons")
    a.add_argument("quoi", choices=("normes", "pas", "tailles"))
    a.add_argument("--couches", type=int, nargs="*", default=c.COUCHES_CACHEES)
    a.add_argument("--cout", choices=nn.COUTS, default=c.COUT)
    a.add_argument("--epochs", type=int, default=2)
    a.add_argument("--n-train", type=int, default=10000)
    o = a.parse_args()
    if o.quoi != "tailles":
        tailles = construire_tailles(o.couches, c.N_ENTREE, c.N_SORTIE)
    data = charger_mnist(c.CHEMIN_MNIST, o.n_train, c.N_VALIDATION)

    if o.quoi == "normes":
        for nom, direction in nn.NORMES.items():
            print(f"{nom:10s} {meilleur_eta(data, tailles, direction, o, True)}")
    elif o.quoi == "tailles":
        for cachees in ARCHITECTURES:
            t = construire_tailles(cachees, c.N_ENTREE, c.N_SORTIE)
            r = meilleur_eta(data, t, nn.NORMES[c.NORME], o, False)
            print(f"{str(cachees):12s} P = {nombre_parametres(t):<8d} {r}")
    else:
        for nom, eta in (("fixe", 0.1), ("decroissant", 0.5),
                         ("armijo", 1.0), ("optimal", 0.1)):
            _, h = lancer(data, tailles, nn.NORMES[c.NORME], nn.PAS[nom](eta), o,
                          batch=1024)
            print(f"{nom:12s} validation = {h['precision_val'][-1]:.4f}  "
                  f"eta médian = {np.median(h['eta']):.3g}  "
                  f"forwards en plus = {h['evals']}")


if __name__ == "__main__":
    main()
