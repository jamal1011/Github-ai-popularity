# =============================================================================
# GESTION DES DONNÉES
# Chargement, contrôles et séparation des ensembles d'entraînement et de test
# =============================================================================

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .affichage import afficher_titre
from .configuration import CATEGORIES, CLASSES, NUMERIQUES, VARIABLES

# Source - Utiliser le CSV local ou télécharger la version 1 de Kaggle
def obtenir_csv(csv_path: Path | None) -> Path:
    if csv_path is not None:
        return csv_path

    import kagglehub

    dossier = kagglehub.dataset_download("mansiaggarwal88/ai-engineering-github-repositories/versions/1")
    return Path(dossier) / "ai_engineering_ecosystem_intelligence.csv"


# Frameworks - Nettoyer les noms séparés par des points-virgules
def normaliser_frameworks(valeur: object) -> str | float:
    if pd.isna(valeur):
        return np.nan
    noms = [nom.strip() for nom in str(valeur).split(";") if nom.strip()]
    return ";".join(noms) if noms else np.nan


# Libellés - Nettoyer les textes et vérifier les colonnes et les classes
def normaliser_libelles(df: pd.DataFrame) -> None:
    # Vérifier les noms et la présence des colonnes requises.
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any():
        raise ValueError("Des noms de colonnes sont identiques après normalisation.")
    requises = VARIABLES + ["full_name", "popularity_tier"]
    absentes = [c for c in requises if c not in df.columns]
    if absentes:
        raise ValueError(f"Colonnes requises absentes : {absentes}")

    # Nettoyer les espaces et représenter les textes absents par np.nan.
    afficher_titre("NORMALISATION DES LIBELLÉS")
    for colonne in ["full_name", "popularity_tier"] + CATEGORIES + ["framework_stack", "html_url"]:
        if colonne not in df:
            continue
        avant = df[colonne].astype("string")
        apres = avant.str.strip().replace("", pd.NA)
        if colonne == "framework_stack":
            apres = apres.map(normaliser_frameworks).astype("string")
        nombre = (avant.fillna("<MANQUANT>") != apres.fillna("<MANQUANT>")).sum()
        print(f"{colonne} : {nombre} valeur(s) modifiée(s)")
        df[colonne] = apres.to_numpy(dtype=object, na_value=np.nan)

    # Vérifier les identifiants et les étiquettes de popularité.
    if df["full_name"].isna().any():
        raise ValueError("Des dépôts n'ont pas de full_name : vérifier le CSV.")
    if df["popularity_tier"].isna().any():
        raise ValueError("Des étiquettes de popularité sont manquantes.")
    inconnues = set(df["popularity_tier"].unique()) - set(CLASSES)
    if inconnues:
        raise ValueError(f"Classes de popularité inconnues : {sorted(inconnues)}")


# Nombres - Repérer les valeurs invalides et coder le statut d’archivage
def controler_nombres(df: pd.DataFrame) -> None:
    # Remplacer les valeurs numériques impossibles par des valeurs manquantes.
    controles = []
    for colonne in NUMERIQUES:
        valeurs = pd.to_numeric(df[colonne], errors="coerce").astype(float)
        non_numeriques = df[colonne].notna() & valeurs.isna()
        negatives = valeurs.lt(0)
        infinies = valeurs.notna() & ~np.isfinite(valeurs)
        df[colonne] = valeurs.mask(negatives | infinies, np.nan)
        controles.append(
            {
                "Variable": colonne,
                "Non_numeriques": int(non_numeriques.sum()),
                "Negatives": int(negatives.sum()),
                "Infinies": int(infinies.sum()),
            }
        )
    print("\nContrôles numériques :\n", pd.DataFrame(controles).to_string(index=False))
    print("Les valeurs non numériques, négatives ou infinies deviennent manquantes.")

    # Convertir les valeurs reconnues de archived en 0 ou 1.
    archive = df["archived"].astype("string").str.strip().str.lower()
    archive = archive.map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
    invalides = df["archived"].notna() & archive.isna()
    print("Valeurs archived non reconnues :", invalides.sum())
    df["archived"] = archive.astype(float)
    print("archived est codée 0/1 ; ses absences seront imputées par le mode d'entraînement.")


# Dates - Vérifier les conversions et les écarts chronologiques
def controler_dates(df: pd.DataFrame) -> None:
    # Convertir les dates en UTC et compter les valeurs non convertibles.
    dates = {}
    bilan_dates = []
    for colonne in ["created_at", "updated_at", "pushed_at", "latest_release_date"]:
        if colonne in df:
            dates[colonne] = pd.to_datetime(df[colonne], errors="coerce", utc=True, format="mixed")
            bilan_dates.append(
                {
                    "Date": colonne,
                    "Manquantes": int(df[colonne].isna().sum()),
                    "Non_convertibles": int((df[colonne].notna() & dates[colonne].isna()).sum()),
                }
            )
    if bilan_dates:
        print("\nContrôles des dates :\n", pd.DataFrame(bilan_dates).to_string(index=False))

    # Comparer les dates d’activité et de publication à la création.
    if "created_at" in dates:
        for colonne in ["updated_at", "pushed_at", "latest_release_date"]:
            if colonne in dates:
                print(f"{colonne} antérieure à created_at :", (dates[colonne] < dates["created_at"]).sum())
    print(
        "Délais depuis le dernier push supérieurs à l'âge du dépôt :",
        (df["days_since_last_push"] > df["repo_age_days"]).sum(),
    )
    print("Ces écarts chronologiques sont signalés, sans suppression automatique.")
    print("Un push peut notamment précéder la création d'un fork ; examiner les cas concernés.")

    # Identifier les dépôts concernés et afficher les contrôles déclenchés.
    signaux = pd.DataFrame(index=df.index)
    if "created_at" in dates:
        for colonne in ["updated_at", "pushed_at", "latest_release_date"]:
            if colonne in dates:
                signaux[f"{colonne}_avant_creation"] = dates[colonne] < dates["created_at"]
    signaux["Delai_superieur_age"] = df["days_since_last_push"] > df["repo_age_days"]
    concernees = signaux.any(axis=1)
    print("\nNombre de dépôts distincts avec un écart chronologique :", concernees.sum())
    if concernees.any():
        colonnes = [
            c
            for c in [
                "full_name",
                "created_at",
                "updated_at",
                "pushed_at",
                "latest_release_date",
                "repo_age_days",
                "days_since_last_push",
                "html_url",
            ]
            if c in df
        ]
        details = df.loc[concernees, colonnes].join(signaux.loc[concernees])
        print("\nDépôts à examiner :\n", details.to_string(index=False))
        print("Les indicateurs True identifient les contrôles déclenchés pour chaque dépôt.")
        print("La cause de ces écarts n'est pas établie par ce contrôle ; vérifier la provenance.")


# Chargement - Lire le CSV et appliquer les contrôles de qualité
def charger_et_controler(csv_path: Path) -> pd.DataFrame:
    # Lire le fichier et normaliser ses libellés.
    df = pd.read_csv(csv_path)
    print("Dimensions avant préparation :", df.shape)

    normaliser_libelles(df)

    # Contrôler les doublons et les classes contradictoires avant déduplication.
    afficher_titre("CONTRÔLE DES DOUBLONS")
    print("Lignes entièrement identiques :", df.duplicated().sum())
    print("Doublons de full_name :", df["full_name"].duplicated().sum())
    if "html_url" in df:
        print("Doublons d'URL renseignées :", df["html_url"].dropna().duplicated().sum())
    conflits = df.groupby("full_name")["popularity_tier"].nunique().gt(1)
    if conflits.any():
        raise ValueError("Un même dépôt possède plusieurs classes : vérifier les doublons.")
    avant = len(df)
    df = df.drop_duplicates(subset="full_name").copy()
    print("Lignes retirées par full_name :", avant - len(df))

    # Appliquer les contrôles numériques et chronologiques.
    controler_nombres(df)
    controler_dates(df)

    # Repérer les valeurs extrêmes avec les bornes interquartiles.
    quartiles = df[NUMERIQUES].quantile([0.25, 0.75])
    iqr = quartiles.loc[0.75] - quartiles.loc[0.25]
    bas, haut = quartiles.loc[0.25] - 1.5 * iqr, quartiles.loc[0.75] + 1.5 * iqr
    atypiques = ((df[NUMERIQUES] < bas) | (df[NUMERIQUES] > haut)).sum()
    extremes = pd.DataFrame(
        {
            "Minimum": df[NUMERIQUES].min(),
            "Mediane": df[NUMERIQUES].median(),
            "Maximum": df[NUMERIQUES].max(),
            "Hors_bornes_IQR": atypiques,
        }
    )
    print("\nExamen des valeurs extrêmes :\n", extremes.to_string())
    print("Les valeurs extrêmes non négatives sont conservées ; elles peuvent être plausibles.")
    print("log1p réduira leur échelle sans les supprimer.")

    # Vérifier toutes les classes, y compris aux seuils de 1 000 et 10 000 étoiles.
    if "stars" in df:
        stars = pd.to_numeric(df["stars"], errors="coerce").astype(float)
        valides = stars.notna() & np.isfinite(stars) & stars.ge(0)
        frontieres = stars.isin([1000, 10000])

        # Convention du projet : 1 000 appartient à High, 10 000 à Mega.
        # Aucun dépôt du CSV Kaggle version 1 ne possède exactement ces valeurs.
        attendues = pd.Series(
            np.select([stars.lt(100), stars.lt(1000), stars.lt(10000)], CLASSES[:3], default=CLASSES[3]),
            index=df.index,
        )
        incoherentes = valides & df["popularity_tier"].ne(attendues)
        print("\nContrôle descriptif de la cible selon les étoiles :")
        print("Étoiles absentes ou invalides :", (~valides).sum())
        print("Classes incohérentes, seuils compris :", incoherentes.sum())
        print("Dépôts aux frontières 1 000 ou 10 000 :", frontieres.sum())
        print("Convention aux seuils : 1 000 étoiles = High ; 10 000 étoiles = Mega.")
        if incoherentes.any():
            details = df.loc[incoherentes, ["full_name", "stars", "popularity_tier"]].copy()
            details["Classe_attendue"] = attendues.loc[incoherentes]
            print("\nDépôts dont la classe est incohérente :\n", details.to_string(index=False))
            raise ValueError("Des classes ne respectent pas la convention de popularité : vérifier la source.")
    else:
        print("\nstars absente : contrôle de cohérence étoiles/classes non réalisé.")

    # Afficher le bilan des dimensions et des valeurs manquantes.
    print("\nDimensions après préparation :", df.shape)
    manquants = pd.DataFrame({"Nombre": df.isna().sum(), "Pourcentage": df.isna().mean().mul(100).round(2)})
    print(
        "\nValeurs manquantes avant imputation :\n",
        manquants.loc[manquants["Nombre"] > 0].sort_values("Nombre", ascending=False).to_string(),
    )
    return df


# Séparation - Réserver le test et préparer les cinq plis de validation
def separer_donnees(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, list[tuple[np.ndarray, np.ndarray]]]:
    # Construire la cible et les onze variables explicatives.
    y = df["popularity_tier"]
    df["framework_stack"] = df["framework_stack"].fillna("Non renseigné")

    # Exclure les étoiles, les identifiants et les champs d’enrichissement.
    X = df[VARIABLES].copy()
    effectifs = y.value_counts().reindex(CLASSES, fill_value=0)
    if (effectifs < 2).any():
        raise ValueError("Chaque classe doit avoir au moins deux observations pour la séparation.")

    # Réserver 20 % pour le test en conservant les proportions des classes.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    # Vérifier les effectifs nécessaires à la validation à cinq plis.
    if (y_train.value_counts().reindex(CLASSES, fill_value=0) < 5).any():
        raise ValueError(
            "Chaque classe doit avoir au moins cinq observations d'entraînement pour les cinq plis."
        )

    # Afficher les dimensions et la répartition après séparation.
    print("\nVariables explicatives :", X.columns.tolist())
    print("Dimensions entraînement :", X_train.shape, "— test :", X_test.shape)
    print(
        "\nEffectifs par classe après séparation :\n",
        pd.DataFrame({"Entrainement": y_train.value_counts(), "Test": y_test.value_counts()})
        .reindex(CLASSES)
        .to_string(),
    )

    # Construire les cinq plis uniquement sur les données d’entraînement.
    cv = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_train, y_train))
    return X_train, X_test, y_train, y_test, cv
