# =============================================================================
# CONFIGURATION DU PROJET
# Définition des classes, des variables, des modèles et des mesures d’évaluation
# =============================================================================

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.tree import DecisionTreeClassifier


# Classes - Les catégories de popularité à prédire
CLASSES: list[str] = [
    "Emerging (<100)",
    "Established (100-1k)",
    "High (1k-10k)",
    "Mega (10k+)",
]


# Numériques - Les colonnes numériques à transformer et standardiser
NUMERIQUES: list[str] = [
    "forks", "open_issues", "size_kb", "repo_age_days", "days_since_last_push",
]


# Catégories - Les colonnes catégorielles à encoder
CATEGORIES: list[str] = [
    "language", "maintenance_status", "ai_category", "license_family",
]


# Variables - Les onze colonnes utilisées pour la prédiction
VARIABLES: list[str] = NUMERIQUES + ["archived"] + CATEGORIES + ["framework_stack"]


# Modèles - Les trois algorithmes et leurs paramètres à comparer
MODELES = {
    "Régression logistique": (
        LogisticRegression(max_iter=2000),
        {"modele__C": [0.1, 1, 10]},
    ),
    "Arbre de décision": (
        DecisionTreeClassifier(random_state=42),
        {"modele__max_depth": [5, 10, None]},
    ),
    "Forêt aléatoire": (
        RandomForestClassifier(random_state=42, n_jobs=-1),
        {
            "modele__n_estimators": [200, 500],
            "modele__max_depth": [10, None],
        },
    ),
}


# Mesures - Le macro-F1 et le rappel des classes High et Mega
MESURES = {
    "Macro_F1": "f1_macro",
    "Rappel_High": make_scorer(
        recall_score, labels=[CLASSES[2]], average="macro", zero_division=0,
    ),
    "Rappel_Mega": make_scorer(
        recall_score, labels=[CLASSES[3]], average="macro", zero_division=0,
    ),
}
