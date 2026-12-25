"""
Tous les choix du projet. None = pas encore décidé.
Chaque valeur peut être remplacée en ligne de commande (python train.py --help).
"""

# ---- À DÉCIDER -----------------------------------------------------
COUCHES_CACHEES = None   # [n_1, ..., n_(L-1)] ; ex. [] = modèle linéaire,
                         # [n] = une couche cachée, [n, m] = deux
COUT = "mon_cout"        # un nom de COUTS dans nn_normes.py

# ---- Contraintes imposées par MNIST (ne pas changer) ----------------
N_ENTREE = 784           # 28 x 28 pixels
N_SORTIE = 10            # 10 chiffres, one-hot

# ---- Optimisation --------------------------------------------------
NORME = "l2"             # l2, l1, linf, l1.5, l3, spectrale
NORMALISEE = False       # False : D = ||G||_* d*     True : D = d*
PAS = "fixe"             # fixe, decroissant, armijo, optimal
ETA = 0.1                # pas fixe, ou pas initial des autres règles
BATCH = 256
EPOCHS = 5

# ---- Régularisation (lam / p) sum |W|^p ----------------------------
LAMBDA = 0.0
P_REG = 2

# ---- Données et reproductibilité -----------------------------------
CHEMIN_MNIST = "donnees/mnist.npz"
N_TRAIN = None           # None = 50000 ; un petit nombre pour aller vite
N_VALIDATION = 10000     # pris à la fin des 60000 images d'entraînement
SEED = 0
CHEMIN_MODELE = "modele.npz"
