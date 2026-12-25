"""Contraintes sur la taille du réseau, et ce qu'elle coûte."""


def construire_tailles(cachees, n_entree=784, n_sortie=10):
    """[n_1, ..., n_(L-1)] -> [784, n_1, ..., n_(L-1), 10]"""
    if cachees is None:
        raise SystemExit(
            "Taille du réseau non décidée : remplis COUCHES_CACHEES dans "
            "config.py, ou utilise --couches (ex. --couches 64 32).")
    if any(not isinstance(n, int) or n < 1 for n in cachees):
        raise SystemExit("Chaque couche cachée doit avoir un nombre entier >= 1")
    return [n_entree, *cachees, n_sortie]


def nombre_parametres(tailles):
    """P = sum_l (n_(l-1) + 1) n_l        (+1 pour les biais)"""
    return sum((a + 1) * b for a, b in zip(tailles, tailles[1:]))


def resume(tailles, n_exemples):
    P = nombre_parametres(tailles)
    forward = 2 * sum(a * b for a, b in zip(tailles, tailles[1:]))
    return (f"architecture  : {' -> '.join(map(str, tailles))}  (L = {len(tailles) - 1})\n"
            f"paramètres P  : {P}   (P / N = {P / n_exemples:.2f})\n"
            f"forward       : ~{forward} opérations par image")
