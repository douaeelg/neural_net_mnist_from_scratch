"""
Entraîne un réseau et le sauvegarde.

    python train.py --couches 64 32 --norme linf --pas fixe --eta 0.001 --normalisee
    python train.py --couches            (aucune couche cachée : modèle linéaire)
"""
import argparse
import os

import config as c
import nn_normes as nn
from utils.architecture import construire_tailles, resume
from utils.donnees import charger_mnist
from utils.entrainement import entrainer
from utils.sauvegarde import sauver_historique, sauver_modele


def lire_options():
    a = argparse.ArgumentParser(description="Entraînement sur MNIST")
    a.add_argument("--couches", type=int, nargs="*", default=c.COUCHES_CACHEES,
                   help="tailles des couches cachées, ex. --couches 64 32")
    a.add_argument("--cout", choices=nn.COUTS, default=c.COUT)
    a.add_argument("--norme", choices=nn.NORMES, default=c.NORME)
    a.add_argument("--normalisee", action="store_true", default=c.NORMALISEE)
    a.add_argument("--pas", choices=nn.PAS, default=c.PAS)
    a.add_argument("--eta", type=float, default=c.ETA)
    a.add_argument("--epochs", type=int, default=c.EPOCHS)
    a.add_argument("--batch", type=int, default=c.BATCH)
    a.add_argument("--lam", type=float, default=c.LAMBDA)
    a.add_argument("--p-reg", type=float, default=c.P_REG)
    a.add_argument("--n-train", type=int, default=c.N_TRAIN)
    a.add_argument("--seed", type=int, default=c.SEED)
    a.add_argument("--modele", default=c.CHEMIN_MODELE)
    o = a.parse_args()
    if o.eta <= 0 or o.epochs < 1 or o.batch < 1 or o.lam < 0 or o.p_reg < 1:
        a.error("il faut eta > 0, epochs >= 1, batch >= 1, lam >= 0, p-reg >= 1")
    if not o.modele.endswith(".npz"):
        a.error("--modele doit finir par .npz")
    return o


def main():
    o = lire_options()
    tailles = construire_tailles(o.couches, c.N_ENTREE, c.N_SORTIE)
    data = charger_mnist(c.CHEMIN_MNIST, o.n_train, c.N_VALIDATION)
    print(resume(tailles, len(data["train"][0])))
    print(f"coût = {o.cout}, norme = {o.norme}, pas = {o.pas}, eta = {o.eta}")
    params, hist = entrainer(
        data["train"], data["validation"], tailles, nn.COUTS[o.cout][0],
        nn.NORMES[o.norme], nn.PAS[o.pas](o.eta), o.epochs, o.batch,
        o.normalisee, o.lam, o.p_reg, o.seed)
    sauver_modele(o.modele, params, o.cout)
    csv = os.path.splitext(o.modele)[0] + "_historique.csv"
    sauver_historique(csv, hist)
    print(f"sauvegardé : {o.modele} et {csv}")


if __name__ == "__main__":
    main()
