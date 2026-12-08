# =============================================================================
# EXPLORATION DES DONNÉES
# Répartition des classes, comparaisons descriptives et médianes
# =============================================================================

import pandas as pd

from .affichage import afficher_tableau
from .configuration import CLASSES


# Exploration - Présenter les données utiles aux hypothèses H1 à H4
def explorer_donnees(df: pd.DataFrame) -> None:
    # Classes - Afficher le nombre de dépôts et leur proportion.
    y = df["popularity_tier"]
    effectifs = y.value_counts().reindex(CLASSES, fill_value=0)
    proportions = y.value_counts(normalize=True).reindex(CLASSES, fill_value=0).mul(100)

    repartition = pd.DataFrame({
        "Nombre de dépôts": effectifs,
        "Proportion (%)": proportions.map("{:.2f}".format),
    })
    repartition.index.name = "Classe de popularité"
    afficher_tableau("RÉPARTITION DES CLASSES DE POPULARITÉ", repartition)

    # Comparaisons - Utiliser des titres français et des colonnes courtes.
    comparaisons = {
        "maintenance_status": "État de maintenance",
        "ai_category": "Catégorie d’IA",
        "language": "Langage",
    }
    noms_classes = {classe: classe.split(" (", 1)[0] for classe in CLASSES}

    for colonne, libelle in comparaisons.items():
        groupes = df[colonne].fillna("Non renseigné")

        # Langages rares - Regrouper les effectifs de moins de 30 dépôts pour l'affichage.
        if colonne == "language":
            effectifs_langages = groupes.value_counts()
            rares = effectifs_langages[effectifs_langages < 30].index
            groupes = groupes.where(~groupes.isin(rares), "Autres (moins de 30 dépôts)")

        tableau = pd.crosstab(groupes, y, normalize="index")
        tableau = (
            tableau.reindex(columns=CLASSES, fill_value=0)
            .mul(100)
            .rename(columns=noms_classes)
            .map("{:.2f}".format)
        )

        # Effectifs - Donner le nombre de dépôts derrière chaque répartition.
        tableau.insert(0, "Dépôts", groupes.value_counts().reindex(tableau.index))
        tableau.index.name = libelle
        tableau.columns.name = None

        afficher_tableau(f"POPULARITÉ PAR {libelle.upper()} (%)", tableau)
        print("Lecture : les pourcentages décrivent la répartition des classes sur chaque ligne.")

    # Médianes - Comparer les forks et le délai depuis le dernier push.
    medianes = (
        df.groupby("popularity_tier")[["forks", "days_since_last_push"]]
        .median()
        .reindex(CLASSES)
        .rename(columns={
            "forks": "Forks (médiane)",
            "days_since_last_push": "Jours depuis le dernier push (médiane)",
        })
    )
    medianes.index.name = "Classe de popularité"
    afficher_tableau("MÉDIANES PAR CLASSE DE POPULARITÉ", medianes)
