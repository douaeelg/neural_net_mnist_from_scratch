"""
Les maths du projet, avec numpy + math uniquement.

Les fonctions marquées TODO sont à coder (la formule est dans la docstring).
Le reste (données, entraînement, tests) est dans utils/, train.py, infer.py...

VARIABLES (ce que l'optimisation modifie)
    params = [W1, b1, ..., WL, bL]   W_l : (n_(l-1), n_l)    b_l : (n_l,)

DONNÉES (fixées)
    X : (N, 784)   une ligne = une image, valeurs dans [0, 1]
    Y : (N, 10)    one-hot

PROBLÈME
    min J(params) = (1/N) sum_n l(z_n, y_n) + (lam/p) sum |W|^p
    z_n = sortie linéaire du réseau pour x_n ; aucune contrainte sur params

HYPERPARAMÈTRES (choisis dans config.py, jamais appris)
    nombre de couches L, tailles n_1 ... n_(L-1), coût, norme, règle de pas

grads et directions : listes de mêmes formes que params
"""
import math as m

import numpy as np


# ====================================================================
# 1. ACTIVATIONS
# ====================================================================
def relu(Z):
    """max(0, z), terme à terme."""
    return np.maximum(0.0, Z)


def relu_prime(Z):

    """1 si z > 0, sinon 0, terme à terme."""
    return (Z > 0).astype(float)     


def softmax(Z):
    """
    Utile seulement si le coût choisi travaille sur des probabilités.
    Par ligne :  softmax(z)_k = exp(z_k) / sum_j exp(z_j)
    Stabilité : soustraire max(z) de chaque ligne avant l'exponentielle.
    """
    e_z=np.exp(Z-np.max(Z, axis=-1, keepdims=True))
    
    return e_z / np.sum(e_z, axis=-1, keepdims=True)

def sigmoid(Z):
    return(1/(1+np.exp(-np.clip(Z, -500, 500))))
    

# ====================================================================
# 2. FONCTION DE COÛT : À DÉCIDER
#
#    Un coût = deux fonctions :
#      cout(Z, Y)  -> (L, dZ)   L scalaire, dZ = dL/dZ de forme (N, 10)
#      sortie(Z)   -> (N, 10)   ce que le réseau "prédit" (identité, softmax...)
#
#    Forme générale : L = (1/N) sum_n l(z_n, y_n)
#
#    Contraintes (vérifiées par tests.py) :
#      C1  L est finie et minorée (ici : L >= 0)
#      C2  dZ est le vrai gradient de L (dérivable presque partout)
#      C3  L est une MOYENNE : dupliquer le batch ne change pas L
#      C4  descendre L pousse la bonne classe vers le haut :
#          à Z = 0, dZ < 0 sur la bonne classe et >= 0 sur les autres
#      C5  L et dZ restent finis pour de grands Z (|z| ~ 1000)
#          -> un coût en puissance p très grande peut échouer
#
# ====================================================================
def mon_cout(Z, Y):
    """Écrire ici la formule retenue, puis son gradient par rapport à Z."""
    N = len(Z)
    P = softmax(Z)
    L = (-1/N) * np.sum(Y * np.log(np.maximum(P, 1e-300)))
    dz=(1/N)*(P-Y)
    return L,dz

def ma_sortie(Z):
    """Transformation de Z cohérente avec mon_cout."""
    return softmax(Z)


# Pour comparer plusieurs coûts : une ligne par coût.
COUTS = {
    "mon_cout": (mon_cout, ma_sortie),
}


# ====================================================================
# 3. RÉSEAU
# ====================================================================
def init_params(tailles, rng):
    """
    tailles = [n_0, n_1, ..., n_L], longueur quelconque >= 2
    Initialisation de He : W ~ N(0, 2 / n_entree),  b = 0
    Aide : rng.normal(moyenne, ecart_type, forme) -> attention, écart-type !
    Renvoie [W1, b1, W2, b2, ...]
    """
    params = []
    for l in range(len(tailles) - 1):
        n_entree = tailles[l]
        n_sortie = tailles[l + 1]
        W = rng.normal(0, np.sqrt(2 / n_entree), (n_entree, n_sortie))
        b = np.zeros(n_sortie)
        params.append(W)
        params.append(b)
    return params

def forward(params, X):
    """
    A_0 = X
    Z_l = A_(l-1) W_l + b_l
    A_l = relu(Z_l)      sauf dernière couche : on garde Z_L
    Renvoie (Z_L, cache), cache = [(A_0, Z_1), (A_1, Z_2), ...]
    """
    L = len(params) // 2                    # nombre de couches
    A = X
    cache = []
    for l in range(L):
        W, b = params[2*l], params[2*l + 1]
        Z = A @ W + b                       # somme pondérée
        cache.append((A, Z))                # gardé pour backward
        if l < L - 1:                       # pas de relu à la dernière couche
            A = relu(Z)
    return Z, cache

def backward(params, cache, dZ):
    """
    delta_L = dZ = dL/dZ_L
    Pour l = L ... 1 :
        dL/dW_l = A_(l-1)^T delta_l
        dL/db_l = somme de delta_l sur les exemples (axis=0)
        delta_(l-1) = (delta_l W_l^T) * relu_prime(Z_(l-1))
    Renvoie [dW1, db1, dW2, db2, ...]
    """
    grads = [None] * len(params)
    delta = dZ
    for l in range(len(cache) - 1, -1, -1):     # de la dernière à la première
        A_prec, Z = cache[l]
        grads[2*l] = A_prec.T @ delta                       # A_prec^T delta
        grads[2*l + 1] = np.sum(delta,axis=0)                    # somme de delta, axis=0
        if l > 0:
            Z_prec = cache[l - 1][1]
            delta = (delta@params[2*l].T) * relu_prime(Z_prec)                       # (delta W^T) * relu_prime(Z_prec)
    return grads


def penalite(params, lam, p):
    """
    Régularisation lp sur les W uniquement (pas les biais) :
        R      = (lam / p) sum |W|^p
        dR/dW  = lam sign(W) |W|^(p-1)
    Renvoie (R, liste de gradients), avec des zéros pour les biais.
    """
    R=0.0
    grads =[]
    for i , param in enumerate(params):
        if i%2==0:
            R+=(lam/p)*np.sum(np.abs(param)**p)
            grads.append(lam * np.sign(param) * np.abs(param) ** (p - 1))
        else:
            grads.append(np.zeros_like(param))
    return R,grads



# ====================================================================
# 4. NORMES : le coeur du projet
#
#    Direction de plus forte descente pour une norme ||.|| :
#        d* = argmin { <G, d> : ||d|| <= 1 }     donc  <G, d*> = -||G||_*
#    où ||.||_* est la norme DUALE.
#
#    Chaque fonction prend un tableau G (W ou b) et renvoie
#        (norme_duale, d*)     avec d* de même forme que G et ||d*|| = 1
#    Si G = 0 : renvoyer (0.0, tableau de zéros).
# ====================================================================
def direction_l2(G):
    """duale = ||G||_2          d* = -G / ||G||_2"""
    duale = np.sqrt(np.sum(G ** 2))
    if duale == 0:
        return 0.0, np.zeros_like(G)
    return duale, -G / duale


def direction_l1(G):
    """duale = max |G_i|        d* = -sign(G_i) sur cette seule coordonnée"""
    d = np.zeros_like(G)
    i = np.argmax(np.abs(G))            # position du plus grand |G_i|
    duale = np.abs(G.flat[i])
    if duale == 0:
        return 0.0, d
    d.flat[i] = -np.sign(G.flat[i])
    return duale, d


def direction_linf(G):
    """duale = sum |G_i|        d* = -sign(G)"""
    return np.sum(np.abs(G)), -np.sign(G)


def direction_lp(p):
    """1 < p < inf,  q = p / (p - 1),  duale = ||G||_q"""
    q = p / (p - 1)

    def direction(G):
        m = np.max(np.abs(G))
        if m == 0:
            return 0.0, np.zeros_like(G)
        H = np.abs(G) / m               # valeurs entre 0 et 1 : calcul stable
        norme_H = np.sum(H ** q) ** (1 / q)
        return m * norme_H, -np.sign(G) * (H / norme_H) ** (q - 1)
    return direction


def direction_spectrale(G):
    """G = U S V^T,  duale = somme des valeurs singulières,  d* = -U V^T"""
    if G.ndim == 1:                     # un biais : c'est un vecteur
        return direction_l2(G)
    U, S, Vt = np.linalg.svd(G, full_matrices=False)
    duale = np.sum(S)
    if duale == 0:
        return 0.0, np.zeros_like(G)
    return duale, -U @ Vt


def direction_descente(grads, direction, normalisee=False):
    """
    (fourni) Applique la norme couche par couche.
        normalisee=False : D = ||G||_* d*   (en l2, on retrouve D = -G)
        normalisee=True  : D = d*           (longueur du pas indépendante de G)
    """
    D = []
    for G in grads:
        duale, d = direction(G)
        D.append(d if normalisee else duale * d)
    return D


# ====================================================================
# 5. PAS
#    phi(eta) = L(params + eta D) : le coût le long de la direction
#    phi0 = phi(0)       dphi0 = phi'(0) = <grad, D>  (< 0)
#    t = numéro d'itération (à partir de 0)
#    Chaque règle renvoie eta.
# ====================================================================
def pas_fixe(eta):
    """eta_t = eta"""
    def regle(phi, phi0, dphi0, t):
        return eta
    return regle


def pas_decroissant(eta0, k):
    """eta_t = eta0 / (1 + k t)"""
    def regle(phi, phi0, dphi0, t):
        return eta0/(1+k*t)
    return regle


def pas_armijo(eta0=1.0, c=1e-4, beta=0.5, max_iter=30):
    """
    Partir de eta = eta0 ; tant que
        phi(eta) > phi0 + c eta dphi0
    faire eta = beta eta (au plus max_iter fois).
    """
    def regle(phi, phi0, dphi0, t):
        eta=eta0
        while phi(eta)>phi0+ c*eta*dphi0:
            eta=eta*beta
        return eta
    return regle


def pas_optimal(eta0=0.1, tol=1e-2, max_iter=30):
    """
    eta* = argmin_{eta > 0} phi(eta), par section dorée.
    1) Encadrer : b = eta0 ; tant que phi(2b) < phi(b), b = 2b (au plus
       max_iter fois). Intervalle de départ [a, b] = [0, 2b].
    2) r = (sqrt(5) - 1) / 2
       x1 = b - r (b - a),  x2 = a + r (b - a)
       si phi(x1) < phi(x2) : b = x2, sinon a = x1 ; recommencer
       jusqu'à (b - a) < tol * b ou max_iter itérations.
       (Mieux : réutiliser x1 ou x2 -> une seule évaluation par tour.)
    3) Renvoyer (a + b) / 2
    phi n'est pas convexe ici : on obtient un minimum LOCAL.
    """
    def regle(phi, phi0, dphi0, t):
        # 0) partir d'un pas qui fait vraiment baisser le coût
        b = eta0
        for _ in range(30):
            if phi(b) < phi0:
                break
            b = b / 2
        else:
            return 0.0                      # aucun pas ne convient

        # 1) encadrer le minimum
        for _ in range(max_iter):
            if not phi(2 * b) < phi(b):
                break
            b = 2 * b
        meilleur, f_meilleur = b, phi(b)
        a, b = 0.0, 2 * b

        # 2) section dorée
        r = (np.sqrt(5) - 1) / 2
        x1, x2 = b - r * (b - a), a + r * (b - a)
        f1, f2 = phi(x1), phi(x2)
        for _ in range(max_iter):
            if b - a < tol * b:
                break
            if f1 < f2:                     # minimum à gauche de x2
                b, x2, f2 = x2, x1, f1
                x1 = b - r * (b - a)
                f1 = phi(x1)
            else:                           # minimum à droite de x1
                a, x1, f1 = x1, x2, f2
                x2 = a + r * (b - a)
                f2 = phi(x2)

        # 3) garder le milieu seulement s'il est meilleur
        eta = (a + b) / 2
        return eta if phi(eta) < f_meilleur else meilleur
    return regle
    

# ====================================================================
# 6. CATALOGUES (noms utilisés dans config.py et en ligne de commande)
# ====================================================================
NORMES = {
    "l2": direction_l2,
    "l1": direction_l1,
    "linf": direction_linf,
    "l1.5": direction_lp(1.5),
    "l3": direction_lp(3),
    "spectrale": direction_spectrale,
}

# Chaque entrée construit une règle à partir de eta (pas fixe ou pas initial).
PAS = {
    "fixe": lambda eta: pas_fixe(eta),
    "decroissant": lambda eta: pas_decroissant(eta, 0.01),
    "armijo": lambda eta: pas_armijo(eta0=eta),
    "optimal": lambda eta: pas_optimal(eta0=eta),
}
