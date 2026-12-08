"""
========================================================================================
                      GITHUB AI — CLASSIFICATION DE POPULARITÉ
========================================================================================
SCI 1402 — Projet en science des données
Auteur : Foumba Cisse

Objectif : classer les dépôts GitHub d’intelligence artificielle
           en quatre niveaux de popularité.

Installation
    py -m pip install -r requirements.txt

Exécution avec un CSV local
    py main.py --csv "ai_engineering_ecosystem_intelligence.csv"

Exécution avec le téléchargement Kaggle (version 1)
    py main.py

Les résultats sont affichés dans la console, sans fichier de sortie.
========================================================================================
"""

import argparse
from pathlib import Path

from codes.affichage import afficher_titre
from codes.donnees import charger_et_controler, obtenir_csv, separer_donnees
from codes.entrainement import comparer_modeles, comparer_variables
from codes.evaluation import afficher_importances, evaluer_modele
from codes.exploration import explorer_donnees


# Programme principal - Enchaîner les sept étapes du projet
def main(argv: list[str] | None = None) -> None:
    # Arguments - Accepter un CSV local ou utiliser la source Kaggle.
    parser = argparse.ArgumentParser(description="SCI 1402 — Classification de popularité")
    parser.add_argument("--csv", type=Path, help="Chemin du CSV local")
    args = parser.parse_args(argv)

    # Présentation - Afficher la documentation placée en tête du fichier.
    print(__doc__, flush=True)

    # Chargement - Lire la source et appliquer les contrôles de qualité.
    afficher_titre("01 / 07 — CHARGEMENT ET CONTRÔLES", principal=True)
    df = charger_et_controler(obtenir_csv(args.csv))

    # Exploration - Présenter les distributions et les comparaisons descriptives.
    afficher_titre("02 / 07 — EXPLORATION DES DONNÉES", principal=True)
    explorer_donnees(df)

    # Séparation - Réserver le test et préparer les plis de validation.
    afficher_titre("03 / 07 — SÉPARATION ENTRAÎNEMENT / TEST", principal=True)
    X_train, X_test, y_train, y_test, cv = separer_donnees(df)

    # Modèles - Choisir la famille selon le macro-F1 en validation.
    afficher_titre("04 / 07 — COMPARAISON DES TROIS MODÈLES", principal=True)
    nom_final, recherches = comparer_modeles(X_train, y_train, cv)

    # Variables - Comparer les retraits et conserver les colonnes retenues.
    afficher_titre("05 / 07 — COMPARAISON DES VARIABLES", principal=True)
    modele_final, colonnes_finales, configuration_finale = comparer_variables(
        nom_final,
        recherches[nom_final],
        X_train,
        y_train,
        cv,
    )

    X_train_final = X_train[colonnes_finales]
    X_test_final = X_test[colonnes_finales]

    # Test - Évaluer le modèle retenu face à la référence majoritaire.
    afficher_titre("06 / 07 — ÉVALUATION SUR LE TEST RÉSERVÉ", principal=True)
    evaluer_modele(
        nom_final,
        configuration_finale,
        modele_final,
        X_train_final,
        X_test_final,
        y_train,
        y_test,
        df,
    )

    # Importance - Interpréter le modèle retenu par permutation.
    afficher_titre("07 / 07 — IMPORTANCE DES VARIABLES", principal=True)
    afficher_importances(modele_final, X_test_final, y_test)

    afficher_titre("TRAITEMENT TERMINÉ", principal=True)


# Lancement - Exécuter main() lorsque ce fichier est lancé directement
if __name__ == "__main__":
    main()
