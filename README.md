# MNIST : comparer des normes et des pas, avec numpy et math

| Fichier | Rôle | À modifier ? |
|---|---|---|
| `nn_normes.py` | les maths : réseau, coût, normes, pas | oui, les `TODO` |
| `config.py` | tous les choix | oui, `COUCHES_CACHEES` en premier |
| `tests.py` | vérifie chaque fonction | non |
| `train.py` | entraîne et sauvegarde un modèle | non |
| `infer.py` | évalue ou prédit une image | non |
| `compare.py` | compare normes, pas ou tailles | grilles `ETAS`, `ARCHITECTURES` |
| `utils/donnees.py` | charge et découpe MNIST | non |
| `utils/architecture.py` | contraintes de taille, nombre de paramètres | non |
| `utils/entrainement.py` | boucle d'entraînement | non |
| `utils/sauvegarde.py` | modèle `.npz`, historique `.csv` | non |

## Démarrer

Il faut Python 3.9 ou plus et numpy. Lancer les commandes depuis ce dossier.

1. Placer [mnist.npz](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) dans `donnees/`.
2. Coder les `TODO` de `nn_normes.py`, en lançant `python tests.py` après chacun.
3. Décider du coût (`mon_cout`, `ma_sortie`) et de la taille (`COUCHES_CACHEES`).
4. Lancer :

```
python train.py
python infer.py --evaluer
python infer.py --indice 12
python compare.py normes
python compare.py pas
python compare.py tailles
```

## Ajouter un coût, une norme ou un pas

Écrire la fonction dans `nn_normes.py`, puis l'ajouter à `COUTS`, `NORMES` ou `PAS`.
Son nom est alors accepté par `train.py`. `tests.py` vérifie automatiquement
chaque nouveau coût ; pour une norme ou un pas, il faut ajouter le test.
