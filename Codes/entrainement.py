# =============================================================================
# ENTRAÎNEMENT ET SÉLECTION DES MODÈLES
# Préparation des variables, validation croisée et comparaison des configurations
# =============================================================================

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .affichage import afficher_comparaison
from .configuration import CATEGORIES, MESURES, MODELES, NUMERIQUES


# Entraînement - Construire le pipeline et comparer les paramètres
def entrainer(
    nom: str,
    colonnes: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: list[tuple[np.ndarray, np.ndarray]],
) -> GridSearchCV:
    transformations = [
        # Nombres - Imputer par la médiane, appliquer log1p et standardiser.
        (
            "nombres",
            make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                StandardScaler(),
            ),
            [c for c in NUMERIQUES if c in colonnes],
        ),

        # Archivage - Remplacer les absences par la valeur la plus fréquente.
        (
            "binaire",
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            ["archived"],
        ),

        # Catégories - Compléter les absences et encoder les modalités.
        (
            "categories",
            make_pipeline(
                SimpleImputer(
                    strategy="constant", fill_value="Non renseigné", keep_empty_features=True,
                ),
                OneHotEncoder(handle_unknown="ignore"),
            ),
            [c for c in CATEGORIES if c in colonnes],
        ),
    ]

    # Frameworks - Coder la présence de chaque framework.
    if "framework_stack" in colonnes:
        transformations.append(
            (
                "frameworks",
                CountVectorizer(token_pattern=r"[^;]+", lowercase=False, binary=True),
                "framework_stack",
            )
        )

    # Paramètres - Comparer aussi les pondérations des classes.
    modele, parametres = MODELES[nom]
    grille = parametres | {"modele__class_weight": [None, "balanced"]}

    # Pipeline - Associer la préparation des variables au modèle.
    pipeline = Pipeline([
        ("preparation", ColumnTransformer(transformations)),
        ("modele", modele),
    ])

    # Validation - Sélectionner au macro-F1 et réajuster sur tout l'entraînement.
    return GridSearchCV(
        pipeline,
        grille,
        scoring=MESURES,
        refit="Macro_F1",
        cv=cv,
        error_score="raise",
    ).fit(X_train[colonnes], y_train)


# Bilan - Extraire les mesures et les paramètres du candidat retenu
def bilan(recherche: GridSearchCV) -> dict[str, Any]:
    i = recherche.best_index_
    return {
        "Macro_F1_CV": recherche.best_score_,
        "Ecart_type_CV": recherche.cv_results_["std_test_Macro_F1"][i],
        "Rappel_High_CV": recherche.cv_results_["mean_test_Rappel_High"][i],
        "Rappel_Mega_CV": recherche.cv_results_["mean_test_Rappel_Mega"][i],
        "Parametres": recherche.best_params_,
    }


# Modèles - Comparer les trois familles sur les mêmes plis de validation
def comparer_modeles(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[str, dict[str, GridSearchCV]]:
    # Entraîner chaque famille et conserver sa recherche.
    resultats, recherches = [], {}
    for numero, nom in enumerate(MODELES, start=1):
        print(f"Modèle {numero}/{len(MODELES)} : {nom}", flush=True)
        recherche = entrainer(nom, X_train.columns.tolist(), X_train, y_train, cv)
        recherches[nom] = recherche
        resultats.append({"Modele": nom, **bilan(recherche)})

    # Classer les modèles selon le macro-F1 moyen de validation.
    comparaison = pd.DataFrame(resultats).sort_values(
        "Macro_F1_CV", ascending=False, kind="stable",
    )
    nom_final = comparaison.iloc[0]["Modele"]

    afficher_comparaison("COMPARAISON EN VALIDATION", comparaison)
    print("Les rappels High et Mega sont suivis ; la sélection reste fondée sur le macro-F1.")
    return nom_final, recherches


# Variables - Comparer les retraits séparément sur l'entraînement
def comparer_variables(
    nom_final: str,
    recherche_complete: GridSearchCV,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[Pipeline, list[str], str]:
    # Réutiliser la configuration complète comme référence.
    configurations = {
        "Toutes les variables": (recherche_complete, X_train.columns.tolist()),
    }

    # Retirer une variable à la fois et réajuster les paramètres.
    for variable in ["forks", "framework_stack", "maintenance_status"]:
        print(f"\nComparaison : sans {variable} ({nom_final})", flush=True)
        colonnes = X_train.columns.drop(variable).tolist()
        configurations[f"Sans {variable}"] = (
            entrainer(nom_final, colonnes, X_train, y_train, cv),
            colonnes,
        )

    # Mesurer l'écart de chaque configuration par rapport au modèle complet.
    complet = recherche_complete.best_score_
    comparaison_variables = pd.DataFrame([
        {
            "Configuration": nom,
            **bilan(recherche),
            "Delta_vs_complet": recherche.best_score_ - complet,
        }
        for nom, (recherche, colonnes) in configurations.items()
    ]).sort_values("Macro_F1_CV", ascending=False, kind="stable")
    afficher_comparaison("COMPARAISON DES VARIABLES", comparaison_variables)

    # Retenir le pipeline ajusté de la meilleure configuration.
    configuration_finale = comparaison_variables.iloc[0]["Configuration"]
    recherche_finale, colonnes_finales = configurations[configuration_finale]
    modele_final = recherche_finale.best_estimator_
    return modele_final, colonnes_finales, configuration_finale
