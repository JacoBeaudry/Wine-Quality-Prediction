
"""
Fonctions de base pour préparer les données Wine Quality.
"""

import pandas as pd

CHEMIN_ROUGE = "../data/winequality-red.csv"
CHEMIN_BLANC = "../data/winequality-white.csv"


def charger_donnees(chemin_rouge=CHEMIN_ROUGE, chemin_blanc=CHEMIN_BLANC):
    """Charge et combine les données des vins rouges et blancs."""

    rouge = pd.read_csv(chemin_rouge, sep=";")
    blanc = pd.read_csv(chemin_blanc, sep=";")

    rouge["wine_type"] = "red"
    blanc["wine_type"] = "white"

    return pd.concat([rouge, blanc], ignore_index=True)


def nettoyer_donnees(df, verbose=True):
    """Retire les doublons et vérifie les valeurs manquantes."""

    nb_avant = len(df)

    df = df.drop_duplicates().reset_index(drop=True)

    nb_manquantes = df.isnull().sum().sum()

    if nb_manquantes > 0:
        df = df.dropna().reset_index(drop=True)

    if verbose:
        print(f"Lignes avant nettoyage : {nb_avant}")
        print(f"Doublons retirés       : {nb_avant - len(df)}")
        print(f"Valeurs manquantes     : {nb_manquantes}")
        print(f"Lignes après nettoyage : {len(df)}")

    return df


def classer_qualite(note):
    """Transforme la note en trois catégories."""

    if note <= 4:
        return "faible"
    elif note <= 6:
        return "moyenne"
    else:
        return "elevee"


def compter_aberrantes(df, colonnes):
    """Compte les valeurs aberrantes avec la méthode IQR."""

    resultats = {}

    for col in colonnes:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1

        bas = q1 - 1.5 * iqr
        haut = q3 + 1.5 * iqr

        resultats[col] = int(
            ((df[col] < bas) | (df[col] > haut)).sum()
        )

    return pd.Series(resultats, name="nb_aberrantes").sort_values(
        ascending=False
    )
