"""Sauvegarde du modèle (.npz) et de l'historique (.csv)."""
import numpy as np


def sauver_modele(chemin, params, nom_cout):
    np.savez(chemin, cout=np.array(nom_cout),
             **{f"p{i}": w for i, w in enumerate(params)})


def charger_modele(chemin):
    """Renvoie (params, nom_du_cout)."""
    with np.load(chemin) as d:
        n = sum(1 for k in d.files if k != "cout")
        return [d[f"p{i}"] for i in range(n)], str(d["cout"])


def sauver_historique(chemin, hist):
    colonnes = ("cout", "eta", "norme_grad")
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("iteration," + ",".join(colonnes) + "\n")
        for t, ligne in enumerate(zip(*(hist[c] for c in colonnes))):
            f.write(f"{t}," + ",".join(f"{v:.8g}" for v in ligne) + "\n")
