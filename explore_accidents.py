import pandas as pd
df = pd.read_csv("accidents.csv", sep=";", dtype=str)

print("Nombre de lignes :", len(df))
print("Colonnes :", list(df.columns))
print()


# VMA (vitesse max autorisée) et An_Nais (année de naissance) sont des nombres.
# errors="coerce" : si une valeur n'est pas un nombre, elle devient vide (NaN)
df["VMA"] = pd.to_numeric(df["VMA"], errors="coerce")
df["An_Nais"] = pd.to_numeric(df["An_Nais"], errors="coerce")

df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")


def stats_numerique(nom_colonne):
    colonne = df[nom_colonne]
    nb_manquantes = colonne.isna().sum()
    valeurs = colonne.dropna()

    moyenne = valeurs.mean()
    mediane = valeurs.median()
    mode = valeurs.mode()[0]
    minimum = valeurs.min()
    maximum = valeurs.max()
    variance = valeurs.var()
    ecart_type = valeurs.std()

    ecart_moyen = (valeurs - moyenne).abs().mean()

    print("----- Colonne", nom_colonne, "-----")
    print("Nombre de valeurs :", len(valeurs))
    print("Valeurs manquantes :", nb_manquantes)
    print("Moyenne    :", round(moyenne, 2))
    print("Médiane    :", mediane)
    print("Mode       :", mode)
    print("Min        :", minimum)
    print("Max        :", maximum)
    print("Variance   :", round(variance, 2))
    print("Ecart-type :", round(ecart_type, 2))
    print("Ecart moyen:", round(ecart_moyen, 2))
    print()


print("===== COLONNES NUMERIQUES =====")
print()
stats_numerique("VMA")
stats_numerique("An_Nais")

covariance = df["VMA"].cov(df["An_Nais"])
print("Covariance entre VMA et An_Nais :", round(covariance, 2))
print()


# ---------------------------------------------------------------
# 5) Statistiques sur la date
# ---------------------------------------------------------------
# Pour une date on peut calculer moyenne, médiane, mode, min et max
# mais la variance n'a pas vraiment de sens.
print("===== DATE =====")
dates = df["date"].dropna()
print("Moyenne :", dates.mean())
print("Médiane :", dates.median())
print("Mode    :", dates.mode()[0])
print("Min     :", dates.min())
print("Max     :", dates.max())
print()


# ---------------------------------------------------------------
# 6) Colonnes qualitatives
# ---------------------------------------------------------------
# Adr = adresse, Com = commune, LUM = luminosité (code de 1 à 5).
# Ce sont des catégories, donc on calcule seulement le mode
# (la valeur la plus fréquente).
print("===== COLONNES QUALITATIVES (mode) =====")
for nom_colonne in ["Adr", "Com", "LUM"]:
    nb_manquantes = df[nom_colonne].isna().sum()
    valeurs = df[nom_colonne].dropna()

    mode = valeurs.mode()[0]
    nb_occurrences = (valeurs == mode).sum()

    print(nom_colonne, ": mode =", mode,
          "| apparaît", nb_occurrences, "fois",
          "| manquantes :", nb_manquantes)
