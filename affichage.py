# =============================================================================
# AFFICHAGE DES RÉSULTATS
# Présentation des titres, des tableaux et des comparaisons
# =============================================================================

import pandas as pd

# Titre - Encadrer un titre avec des séparateurs
def afficher_titre(titre: str, *, principal: bool = False) -> None:
    ligne = ("=" if principal else "-") * 88
    print(f"\n{ligne}\n{titre}\n{ligne}", flush=True)


# Tableau - Afficher toutes les lignes
def afficher_tableau(
    titre: str, donnees: pd.DataFrame | pd.Series, *, index: bool = True
) -> None:
    afficher_titre(titre)
    print(donnees.to_string(index=index), flush=True)


# Comparaison - Afficher les scores et les paramètres séparément
def afficher_comparaison(titre: str, tableau: pd.DataFrame) -> None:
    afficher_tableau(titre, tableau.drop(columns="Parametres"), index=False)
    afficher_titre("PARAMÈTRES RETENUS")
    colonne_nom = tableau.columns[0]
    for ligne in tableau.to_dict("records"):
        print(f"{ligne[colonne_nom]} : {ligne['Parametres']}")
