"""Boucle d'entraînement : relie le réseau, le coût, la norme et le pas."""
import math

import numpy as np

import nn_normes as nn


def cout_et_grads(params, X, Y, cout, lam=0.0, p_reg=2):
    """J = L + R et son gradient."""
    Z, cache = nn.forward(params, X)
    L, dZ = cout(Z, Y)
    grads = nn.backward(params, cache, dZ)
    if lam > 0:
        R, gR = nn.penalite(params, lam, p_reg)
        L += R
        grads = [g + r for g, r in zip(grads, gR)]
    return L, grads


def cout_seul(params, X, Y, cout, lam=0.0, p_reg=2):
    L = cout(nn.forward(params, X)[0], Y)[0]
    return L + nn.penalite(params, lam, p_reg)[0] if lam > 0 else L


def precision(params, X, Y):
    Z, _ = nn.forward(params, X)
    if not np.all(np.isfinite(Z)):
        return 0.0
    return float(np.mean(np.argmax(Z, 1) == np.argmax(Y, 1)))


def entrainer(train, validation, tailles, cout, direction, pas, epochs, batch,
              normalisee=False, lam=0.0, p_reg=2, seed=0, verbose=True):
    """
    Même seed => même initialisation et mêmes batchs : comparaison équitable.
    Renvoie (params, historique).
    """
    X, Y = train
    rng = np.random.default_rng(seed)
    params = nn.init_params(list(tailles), rng)
    hist = {"cout": [], "eta": [], "norme_grad": [], "precision_val": [], "evals": 0}
    t = 0
    for ep in range(epochs):
        ordre = rng.permutation(len(X))
        debut = t
        for i in range(0, len(X), batch):
            idx = ordre[i:i + batch]
            Xb, Yb = X[idx], Y[idx]
            J, grads = cout_et_grads(params, Xb, Yb, cout, lam, p_reg)
            if not (math.isfinite(J) and all(np.all(np.isfinite(g)) for g in grads)):
                if verbose:
                    print("  divergence : diminue le pas")
                hist["precision_val"].append(0.0)
                return params, hist

            D = nn.direction_descente(grads, direction, normalisee)
            dphi0 = sum(float(np.sum(g * d)) for g, d in zip(grads, D))

            def phi(eta):
                hist["evals"] += 1   # forwards ajoutés par la recherche de pas
                essai = [w + eta * d for w, d in zip(params, D)]
                return cout_seul(essai, Xb, Yb, cout, lam, p_reg)

            eta = pas(phi, J, dphi0, t)
            params = [w + eta * d for w, d in zip(params, D)]
            hist["cout"].append(float(J))
            hist["eta"].append(float(eta))
            hist["norme_grad"].append(math.sqrt(sum(float(np.sum(g * g)) for g in grads)))
            t += 1
        hist["precision_val"].append(precision(params, *validation))
        if verbose:
            print(f"  epoch {ep + 1:3d}  coût = {np.mean(hist['cout'][debut:]):.4f}  "
                  f"précision validation = {hist['precision_val'][-1]:.4f}")
    return params, hist
