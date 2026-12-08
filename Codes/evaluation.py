# =============================================================================
# ÉVALUATION DU MODÈLE
# Scores sur le test réservé, exemples et importance des variables
# =============================================================================

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline

from .affichage import afficher_tableau, afficher_titre
from .configuration import CLASSES


# Évaluation - Comparer le modèle retenu à la référence majoritaire
def evaluer_modele(
    nom_final: str,
    configuration_finale: str,
    modele_final: Pipeline,
    X_train_final: pd.DataFrame,
    X_test_final: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    df: pd.DataFrame,
) -> pd.DataFrame:
    # Référence - Toujours prédire la classe majoritaire de l'entraînement.
    reference = DummyClassifier(strategy="most_frequent").fit(X_train_final, y_train)

    # Scores - Évaluer les deux modèles sur le même ensemble de test.
    scores = []
    for nom, modele in [("Référence majoritaire", reference), (nom_final, modele_final)]:
        prediction = modele.predict(X_test_final)
        scores.append({
            "Modele": nom,
            "Exactitude": accuracy_score(y_test, prediction),
            "Macro_F1": f1_score(
                y_test, prediction, labels=CLASSES, average="macro", zero_division=0,
            ),
            "Rappel_High": recall_score(
                y_test, prediction, labels=[CLASSES[2]], average="macro", zero_division=0,
            ),
            "Rappel_Mega": recall_score(
                y_test, prediction, labels=[CLASSES[3]], average="macro", zero_division=0,
            ),
        })

    # Résultats - Afficher les scores et le modèle retenu.
    scores = pd.DataFrame(scores)
    afficher_tableau("SCORES SUR LE TEST RÉSERVÉ", scores, index=False)
    print("\nModèle retenu :", nom_final, "—", configuration_finale)

    # Classes - Détailler la précision, le rappel et le F1.
    prediction_finale = modele_final.predict(X_test_final)
    afficher_titre("PRÉCISION, RAPPEL ET F1 PAR CLASSE")
    print(classification_report(
        y_test, prediction_finale, labels=CLASSES, digits=4, zero_division=0,
    ))

    # Matrice - Présenter les classes réelles en lignes et prédites en colonnes.
    matrice = pd.DataFrame(
        confusion_matrix(y_test, prediction_finale, labels=CLASSES),
        index=CLASSES,
        columns=CLASSES,
    )
    matrice.index.name, matrice.columns.name = "Classe réelle", "Classe prédite"
    afficher_tableau("MATRICE DE CONFUSION — LIGNES RÉELLES, COLONNES PRÉDITES", matrice)
    print("Prédictions correctes :", int((prediction_finale == y_test).sum()), "/", len(y_test))

    # Exemples - Afficher un dépôt du test pour chaque classe réelle.
    exemples = y_test.groupby(y_test).head(1).index
    print("\nUn exemple par classe :\n", pd.DataFrame({
        "Depot": df.loc[exemples, "full_name"],
        "Réel": y_test.loc[exemples],
        "Prédit": modele_final.predict(X_test_final.loc[exemples]),
    }).to_string(index=False))

    # Hypothèse H5 - Calculer le gain de macro-F1 face à la référence.
    gain = scores.iloc[1]["Macro_F1"] - scores.iloc[0]["Macro_F1"]
    print("\nH5 — Gain de macro-F1 face à la référence :", round(gain, 4))
    print("H5 est soutenue sur ce test." if gain > 0 else "H5 n'est pas soutenue sur ce test.")
    return scores


# Importance - Mesurer l'effet des permutations après la sélection du modèle
def afficher_importances(
    modele_final: Pipeline,
    X_test_final: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    # Permutations - Mesurer la baisse de macro-F1 en mélangeant chaque variable.
    importance = permutation_importance(
        modele_final,
        X_test_final,
        y_test,
        scoring="f1_macro",
        n_repeats=5,
        random_state=42,
    )

    # Classement - Trier les variables par baisse moyenne du macro-F1.
    influence = pd.DataFrame({
        "Variable": X_test_final.columns.tolist(),
        "Baisse_macro_F1": importance.importances_mean,
        "Ecart_type": importance.importances_std,
    }).sort_values("Baisse_macro_F1", ascending=False)

    afficher_tableau("IMPORTANCE DES VARIABLES PAR PERMUTATION", influence, index=False)
    return influence
