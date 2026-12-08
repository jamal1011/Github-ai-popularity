# GitHub AI Popularity

**Classification de la popularité des dépôts GitHub d’intelligence artificielle.**

Un projet Python qui analyse les caractéristiques techniques et l’activité des dépôts d’AI Engineering pour estimer leur classe de popularité. Il compare trois algorithmes, sélectionne un modèle par validation croisée et mesure ses performances sur un ensemble de test réservé.

**30 198 dépôts · 11 variables explicatives · 4 classes · 3 modèles comparés**

[Présentation](#présentation) · [Installation](#installation) · [Exécution](#exécution) · [Résultats](#résultats-de-référence) · [Données](#données) · [Organisation](#organisation)

## Présentation

Le projet étudie les liens entre la popularité d’un dépôt, son activité, son état de maintenance et ses caractéristiques techniques. Le programme réalise le parcours complet, du chargement du CSV à l’interprétation du modèle retenu.

La cible est la colonne `popularity_tier`, qui contient quatre classes :

| Classe | Étiquette dans les données | Étoiles — convention du projet |
| --- | --- | --- |
| Emerging | `Emerging (<100)` | De 0 à 99 |
| Established | `Established (100-1k)` | De 100 à 999 |
| High | `High (1k-10k)` | De 1 000 à 9 999 |
| Mega | `Mega (10k+)` | 10 000 et plus |

Cette convention est cohérente avec toutes les étiquettes observées dans le CSV Kaggle version 1. Ce fichier ne contient aucun dépôt ayant exactement 1 000 ou 10 000 étoiles : ces deux cas ne peuvent donc pas être confirmés par observation. Le contrôle applique néanmoins la convention à toutes les valeurs valides, y compris ces seuils, et signale les classes contradictoires.

Les modèles comparés sont la **régression logistique**, l’**arbre de décision** et la **forêt aléatoire**. Une référence majoritaire permet de mesurer le gain par rapport à une prédiction systématique de la classe la plus fréquente.

## Installation

Les dépendances et leurs versions sont définies dans [requirements.txt](requirements.txt) : `numpy`, `pandas`, `scikit-learn` et `kagglehub`.

Ouvrir un terminal dans le dossier contenant `main.py`, puis créer un environnement virtuel et installer les dépendances.

### Windows — PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Les commandes ci-dessous utilisent directement le Python de cet environnement ; son activation est facultative.

<details>
<summary>Linux et macOS</summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

Pour utiliser un CSV local, ajouter `--csv "chemin/vers/ai_engineering_ecosystem_intelligence.csv"` à la dernière commande.

</details>

## Exécution

### Téléchargement automatique depuis Kaggle

```powershell
.\.venv\Scripts\python.exe main.py
```

Le programme télécharge la **version 1** du jeu de données avec `kagglehub`. Cette première récupération nécessite un accès à Kaggle.

### Utilisation d’un CSV local

Placer le CSV à la racine du projet, à côté de `main.py`, puis exécuter :

```powershell
.\.venv\Scripts\python.exe main.py --csv "ai_engineering_ecosystem_intelligence.csv"
```

L’option `--csv` accepte également un chemin vers un fichier situé dans un autre dossier.

### Aide de la commande

```powershell
.\.venv\Scripts\python.exe main.py --help
```

Les résultats sont affichés dans la console sous forme de **sept étapes numérotées**, avec des titres et des tableaux. Aucun fichier de résultats n’est généré. La recherche de paramètres, notamment pour les forêts de 200 et 500 arbres, peut prendre du temps selon la machine.

## Fonctionnement

| Étape | Traitement |
| --- | --- |
| 1. Chargement et contrôles | Lecture du CSV, nettoyage des libellés, contrôle des doublons, des nombres, des dates et des valeurs extrêmes. |
| 2. Exploration | Répartition des classes, comparaisons par maintenance, catégorie d’IA et langage, puis médianes par classe. |
| 3. Séparation | Répartition stratifiée : 80 % pour l’entraînement et 20 % pour le test ; préparation de cinq plis de validation. |
| 4. Comparaison des modèles | Recherche des paramètres des trois algorithmes sur les mêmes plis, avec sélection selon le macro-F1 moyen. |
| 5. Comparaison des variables | Retraits séparés de `forks`, `framework_stack` et `maintenance_status`, avec réajustement des paramètres. |
| 6. Évaluation | Comparaison du modèle retenu à la référence majoritaire, rapport par classe, matrice de confusion et exemples de prédictions. |
| 7. Importance des variables | Mesure de la baisse de macro-F1 après permutation de chaque variable. |

Dans le tableau des langages, les langages comptant moins de **30 dépôts** sont regroupés sous **« Autres (moins de 30 dépôts) »**. Ce regroupement concerne uniquement l’affichage ; les valeurs d’origine sont conservées pour l’entraînement.

### Préparation des variables

Les transformations sont intégrées au pipeline et ajustées dans les plis d’entraînement :

- **Nombres** : imputation par la médiane, transformation `log1p` et standardisation.
- **Archivage** : codage binaire et imputation par la valeur la plus fréquente.
- **Catégories** : remplacement des absences et encodage one-hot.
- **Frameworks** : représentation de la présence de chaque framework.

Le jeu de test reste réservé à l’évaluation et à l’interprétation après sélection du modèle. Les rappels des classes **High** et **Mega** sont suivis en complément du macro-F1.

## Résultats de référence

### Comparaison des modèles en validation croisée

Lors de l’exécution de référence, les trois modèles sont comparés sur les mêmes cinq plis de l’ensemble d’entraînement :

| Modèle | Macro-F1 (validation) | Écart-type |
| --- | ---: | ---: |
| **Régression logistique** | **0,8315** | 0,0076 |
| Arbre de décision | 0,8096 | 0,0150 |
| Forêt aléatoire | 0,8001 | 0,0084 |

La régression logistique est retenue selon le meilleur macro-F1 moyen en validation croisée.

**Retrait de `forks` :** en validation croisée, le macro-F1 moyen passe de **0,8315** à **0,4668** lorsque cette variable est retirée. Ce résultat indique une forte dépendance du modèle à `forks`.

### Évaluation sur le test réservé

L’exécution de référence documentée par l’auteur porte sur **6 040 observations de test** :

| Modèle | Exactitude | Macro-F1 | Rappel High | Rappel Mega |
| --- | ---: | ---: | ---: | ---: |
| Référence majoritaire | 81,24 % | 0,2241 | 0,00 % | 0,00 % |
| **Régression logistique** | **92,48 %** | **0,8233** | **72,51 %** | **79,37 %** |

Pour cette exécution, la configuration retenue utilise **les onze variables**, avec `C=1` et `class_weight=None`. Elle obtient **5 586 prédictions correctes sur 6 040**.

Ces chiffres proviennent de l’exécution de référence et servent de point de comparaison. Une nouvelle exécution recalcule les mesures ; ses résultats peuvent varier selon les données et les versions logicielles utilisées.

## Données

Source : **Mansi Aggarwal — AI Engineering GitHub Repositories**, disponible sur [Kaggle](https://www.kaggle.com/datasets/mansiaggarwal88/ai-engineering-github-repositories/data).

| Élément | Valeur |
| --- | --- |
| Version téléchargée | `1` |
| Identifiant Kaggle | `mansiaggarwal88/ai-engineering-github-repositories/versions/1` |
| Fichier attendu | `ai_engineering_ecosystem_intelligence.csv` |
| Dimensions de référence | 30 198 dépôts et 37 colonnes |
| Cible | `popularity_tier` |

Le CSV source est téléchargé lors de l’exécution ou fourni avec `--csv` ; il n’est pas inclus dans le projet.

### Variables explicatives

| Type | Colonnes |
| --- | --- |
| Numériques | `forks`, `open_issues`, `size_kb`, `repo_age_days`, `days_since_last_push` |
| Binaire | `archived` |
| Catégorielles | `language`, `maintenance_status`, `ai_category`, `license_family` |
| Frameworks | `framework_stack` |

La colonne `stars` sert au contrôle de cohérence de la cible et est exclue des prédicteurs, car les classes de popularité dépendent des étoiles. Les identifiants et les champs d’enrichissement ne font pas partie des onze variables retenues.

## Organisation

Le point d’entrée [main.py](main.py) coordonne les six modules du dossier `codes`.

| Fichier | Rôle |
| --- | --- |
| [main.py](main.py) | Lancement du programme et enchaînement des sept étapes. |
| [codes/configuration.py](codes/configuration.py) | Classes, variables, modèles et mesures d’évaluation. |
| [codes/affichage.py](codes/affichage.py) | Présentation des titres, tableaux et comparaisons. |
| [codes/donnees.py](codes/donnees.py) | Chargement, contrôles de qualité et séparation des données. |
| [codes/exploration.py](codes/exploration.py) | Distributions et comparaisons descriptives. |
| [codes/entrainement.py](codes/entrainement.py) | Pipelines, recherche des paramètres et sélection. |
| [codes/evaluation.py](codes/evaluation.py) | Scores du test, exemples et importance par permutation. |
| [codes/__init__.py](codes/__init__.py) | Initialisation du package `codes`. |
| [requirements.txt](requirements.txt) | Dépendances et versions. |

## Interprétation des résultats

- **Classes déséquilibrées** : le macro-F1 donne le même poids aux quatre classes, contrairement à l’exactitude globale.
- **Instantané des dépôts** : le modèle estime la classe de popularité observée ; l’évaluation ne valide pas une prévision de popularité future.
- **Importance par permutation** : une forte baisse de score indique une dépendance du modèle à une variable. Les variables corrélées peuvent se partager l’importance ; ces résultats ne démontrent pas une causalité.
- **Écarts chronologiques** : les cas repérés sont affichés pour examen et conservés sans correction arbitraire.

## Auteur

**Foumba Cisse**

Les suggestions et les signalements de problèmes peuvent être déposés dans les issues du dépôt.
