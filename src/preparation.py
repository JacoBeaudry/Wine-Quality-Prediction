"""
Fonctions de préparation (nettoyage) des données Wine Quality.

Utilisation dans un notebook (depuis le dossier notebooks/) :

    import sys
    sys.path.append("..")
    from src.preparation import charger_donnees, nettoyer_donnees, preparer_jeux

Étapes :
    1. charger_donnees()   -> combine les vins rouges et blancs
    2. nettoyer_donnees()  -> retire les doublons et vérifie les valeurs manquantes
    3. preparer_jeux()     -> encode wine_type, sépare train/test (stratifié),
                              plafonne les valeurs aberrantes et standardise
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CHEMIN_ROUGE = "../data/winequality-red.csv"
CHEMIN_BLANC = "../data/winequality-white.csv"


def charger_donnees(chemin_rouge=CHEMIN_ROUGE, chemin_blanc=CHEMIN_BLANC):
    """Charge les deux fichiers CSV et les combine avec une colonne wine_type."""
    rouge = pd.read_csv(chemin_rouge, sep=";")
    blanc = pd.read_csv(chemin_blanc, sep=";")

    rouge["wine_type"] = "red"
    blanc["wine_type"] = "white"

    return pd.concat([rouge, blanc], ignore_index=True)


def nettoyer_donnees(df, verbose=True):
    """Retire les doublons et vérifie qu'il n'y a pas de valeurs manquantes."""
    nb_avant = len(df)

    # Un doublon = même composition chimique ET même type de vin.
    # Les garder ferait apparaître le même vin dans le train et le test
    # (fuite de données) et gonflerait les scores.
    df = df.drop_duplicates().reset_index(drop=True)

    manquantes = df.isnull().sum().sum()
    if manquantes > 0:
        # Le jeu de données original n'en contient pas, mais on reste prudent.
        df = df.dropna().reset_index(drop=True)

    if verbose:
        print(f"Lignes avant nettoyage : {nb_avant}")
        print(f"Doublons retirés       : {nb_avant - len(df)}")
        print(f"Valeurs manquantes     : {manquantes}")
        print(f"Lignes après nettoyage : {len(df)}")

    return df


def classer_qualite(note):
    """Transforme la note (3 à 9) en 3 classes : faible (<=4), moyenne (5-6), elevee (>=7)."""
    if note <= 4:
        return "faible"
    elif note <= 6:
        return "moyenne"
    else:
        return "elevee"


def compter_aberrantes(df, colonnes):
    """Compte les valeurs aberrantes de chaque colonne avec la règle de l'IQR (1.5 x IQR)."""
    resultats = {}
    for col in colonnes:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        bas, haut = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        resultats[col] = int(((df[col] < bas) | (df[col] > haut)).sum())
    return pd.Series(resultats, name="nb_aberrantes").sort_values(ascending=False)


def preparer_jeux(df, test_size=0.2, random_state=42, quantiles=(0.01, 0.99)):
    """
    Prépare X_train, X_test, y_train, y_test prêts pour les modèles.

    - Encode wine_type en colonne numérique (is_red : 1 = rouge, 0 = blanc)
    - Sépare train/test en gardant la même proportion de chaque note (stratify)
    - Plafonne les valeurs extrêmes aux 1er et 99e centiles du TRAIN
    - Standardise (moyenne 0, écart-type 1) avec un scaler appris sur le TRAIN

    Les bornes et le scaler sont calculés seulement sur le train pour
    éviter toute fuite d'information du jeu de test.

    Retourne : X_train, X_test, y_train, y_test, scaler
    """
    X = df.drop(columns=["quality"]).copy()
    y = df["quality"].copy()

    X["is_red"] = (X["wine_type"] == "red").astype(int)
    X = X.drop(columns=["wine_type"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    colonnes_chimiques = [c for c in X.columns if c != "is_red"]

    # Plafonnement des valeurs aberrantes (winsorisation)
    bas = X_train[colonnes_chimiques].quantile(quantiles[0])
    haut = X_train[colonnes_chimiques].quantile(quantiles[1])
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[colonnes_chimiques] = X_train[colonnes_chimiques].clip(bas, haut, axis=1)
    X_test[colonnes_chimiques] = X_test[colonnes_chimiques].clip(bas, haut, axis=1)

    # Standardisation (utile pour k-NN, SVM, régression logistique, K-Means...)
    scaler = StandardScaler()
    X_train[colonnes_chimiques] = scaler.fit_transform(X_train[colonnes_chimiques])
    X_test[colonnes_chimiques] = scaler.transform(X_test[colonnes_chimiques])

    return X_train, X_test, y_train, y_test, scaler
