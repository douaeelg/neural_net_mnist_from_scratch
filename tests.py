"""
Vérifie chaque fonction de nn_normes.py :  python tests.py
[ OK ] correct   [TODO] pas encore codé   [FAUX] à corriger
"""
import math

import numpy as np

import nn_normes as nn
from utils.entrainement import cout_et_grads, cout_seul


def cout_de_test(Z, Y):
    """Coût artificiel, qui permet de tester backward avant d'avoir choisi le tien."""
    C = np.cos(np.arange(Z.size)).reshape(Z.shape)
    return float(np.sum(C * Z)), C


def verifier_relu():
    Z = np.array([[-2.0, 0.0, 3.0]])
    assert np.allclose(nn.relu(Z), [[0, 0, 3]]), "relu"
    assert np.allclose(nn.relu_prime(Z), [[0, 0, 1]]), "relu_prime"


def verifier_sigmoid():
    Z = np.array([[0.0, math.log(3), -math.log(3)], [2.0, -2.0, 5.0]])
    A = nn.sigmoid(Z)
    assert A.shape == Z.shape, "forme incorrecte"
    assert np.allclose(A[0], [0.5, 0.75, 0.25]), "valeurs"
    assert np.all((A > 0) & (A < 1)), "valeurs hors de ]0, 1["
    assert np.allclose(nn.sigmoid(-Z), 1 - A), "sigmoid(-z) != 1 - sigmoid(z)"
    assert np.allclose(nn.sigmoid(np.array([-1000.0, 1000.0])), [0, 1]), "grands |z|"


def verifier_softmax():
    A = nn.softmax(np.array([[1000.0, 1000.0], [0.0, math.log(3)]]))
    assert np.allclose(A, [[0.5, 0.5], [0.25, 0.75]])


def verifier_init():
    P = nn.init_params([400, 300, 10], np.random.default_rng(0))
    assert [w.shape for w in P] == [(400, 300), (300,), (300, 10), (10,)], "formes"
    assert abs(P[0].std() - math.sqrt(2 / 400)) < 2e-3, "écart-type de W1"
    assert np.all(P[1] == 0), "biais non nuls"


def verifier_gradient(cout, cachees, lam=0.0, p_reg=2):
    """dJ/dw comparé à (J(w + h) - J(w - h)) / (2h)."""
    rng = np.random.default_rng(1)
    X, Y = rng.normal(size=(8, 6)), np.eye(4)[rng.integers(0, 4, 8)]
    params = nn.init_params([6, *cachees, 4], rng)
    _, grads = cout_et_grads(params, X, Y, cout, lam, p_reg)
    h = 1e-6
    for w, g in zip(params, grads):
        assert w.shape == g.shape, "forme du gradient incorrecte"
        for i in range(w.size):
            v = w.flat[i]
            w.flat[i] = v + h
            haut = cout_seul(params, X, Y, cout, lam, p_reg)
            w.flat[i] = v - h
            bas = cout_seul(params, X, Y, cout, lam, p_reg)
            w.flat[i] = v
            num = (haut - bas) / (2 * h)
            assert abs(num - g.flat[i]) < 1e-5, f"numérique {num}, toi {g.flat[i]}"


def verifier_contraintes_cout(cout, sortie):
    rng = np.random.default_rng(3)
    Z, Y = rng.normal(size=(6, 10)), np.eye(10)[rng.integers(0, 10, 6)]
    L, dZ = cout(Z, Y)
    assert np.ndim(L) == 0 and np.shape(dZ) == Z.shape, "formes de (L, dZ)"
    assert sortie(Z).shape == Z.shape, "forme de sortie(Z)"
    assert L >= 0, "C1 : L < 0"
    L2, dZ2 = cout(np.vstack([Z, Z]), np.vstack([Y, Y]))
    assert abs(L2 - L) < 1e-9, "C3 : L n'est pas une moyenne sur le batch"
    assert np.allclose(dZ2[:6], dZ / 2), "C3 : facteur 1/N absent de dZ"
    h = 1e-6
    for i in range(Z.size):
        haut, bas = Z.copy(), Z.copy()
        haut.flat[i] += h
        bas.flat[i] -= h
        num = (cout(haut, Y)[0] - cout(bas, Y)[0]) / (2 * h)
        assert abs(num - dZ.flat[i]) < 1e-5, "C2 : dZ n'est pas le gradient de L"
    d0 = cout(np.zeros_like(Z), Y)[1]
    assert np.all(d0[Y == 1] < 0) and np.all(d0[Y == 0] >= 0), "C4 : signe à Z = 0"
    L3, dZ3 = cout(1000 * Z, Y)
    assert np.isfinite(L3) and np.all(np.isfinite(dZ3)), "C5 : valeurs non finies"


def verifier_direction(direction, norme):
    """||d*|| = 1, <G, d*> = -||G||_*, optimalité, puis le cas G = 0."""
    rng = np.random.default_rng(2)
    for G in (rng.normal(size=(7, 4)), rng.normal(size=5)):
        duale, d = direction(G)
        assert d.shape == G.shape, "forme incorrecte"
        assert abs(norme(d) - 1) < 1e-8, f"||d*|| = {norme(d)} au lieu de 1"
        assert abs(np.sum(G * d) + duale) < 1e-8, "<G, d*> != -||G||_*"
        for _ in range(200):
            e = rng.normal(size=G.shape)
            assert np.sum(G * e / norme(e)) >= -duale - 1e-8, "d* non optimale"
    duale, d = direction(np.zeros((3, 2)))
    assert duale == 0 and np.all(d == 0), "cas G = 0"


def phi(e):
    return (e - 3.0) ** 2       # minimum en 3, phi(0) = 9, phi'(0) = -6


def verifier_pas_fixe():
    assert nn.pas_fixe(0.1)(phi, 9.0, -6.0, 5) == 0.1


def verifier_pas_decroissant():
    assert abs(nn.pas_decroissant(1.0, 0.5)(phi, 9.0, -6.0, 2) - 0.5) < 1e-12


def verifier_pas_armijo():
    assert nn.pas_armijo(eta0=16.0)(phi, 9.0, -6.0, 0) == 4.0


def verifier_pas_optimal():
    for e0 in (0.1, 50.0):
        e = nn.pas_optimal(eta0=e0, tol=1e-4)(phi, 9.0, -6.0, 0)
        assert abs(e - 3) < 1e-2, f"trouvé {e} au lieu de 3"


def lp(p):
    return lambda d: np.sum(np.abs(d) ** p) ** (1 / p)


def main():
    normes = {"l2": lp(2), "l1": lp(1), "linf": lambda d: np.max(np.abs(d)),
              "l1.5": lp(1.5), "l3": lp(3), "spectrale": lambda d: np.linalg.norm(d, 2)}
    tests = [
        ("relu", verifier_relu),
        ("sigmoid", verifier_sigmoid),
        ("softmax (si utilisé)", verifier_softmax),
        ("init_params", verifier_init),
        ("backward, 0 couche cachée", lambda: verifier_gradient(cout_de_test, [])),
        ("backward, 1 couche cachée", lambda: verifier_gradient(cout_de_test, [5])),
        ("backward, 2 couches cachées", lambda: verifier_gradient(cout_de_test, [5, 7])),
        ("pénalité l1", lambda: verifier_gradient(cout_de_test, [5], 0.1, 1)),
        ("pénalité l2", lambda: verifier_gradient(cout_de_test, [5], 0.1, 2)),
    ]
    for nom, (cout, sortie) in nn.COUTS.items():
        tests.append((f"coût {nom}",
                      lambda c=cout, s=sortie: verifier_contraintes_cout(c, s)))
    for nom, direction in nn.NORMES.items():
        if nom in normes:
            tests.append((f"direction {nom}",
                          lambda d=direction, n=normes[nom]: verifier_direction(d, n)))
    tests += [("pas fixe", verifier_pas_fixe),
              ("pas décroissant", verifier_pas_decroissant),
              ("pas armijo", verifier_pas_armijo),
              ("pas optimal", verifier_pas_optimal)]
    for nom, test in tests:
        try:
            test()
            print(f"[ OK ]  {nom}")
        except NotImplementedError as e:
            print(f"[TODO]  {nom} : {e}")
        except Exception as e:
            print(f"[FAUX]  {nom} : {type(e).__name__} {e}")


if __name__ == "__main__":
    main()
