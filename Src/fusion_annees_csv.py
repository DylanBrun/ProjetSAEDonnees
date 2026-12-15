import pandas as pd

categories = {"Cara": "caract", "Lieu": "lieux", "Usagers": "usagers", "Vehicules": "vehicules"}

for dossier, prefixe in categories.items():
    sortie = f"Database/{dossier}/{prefixe}.csv"

    for annee in range(2014, 2025):
        df = pd.read_csv(f"Database/{dossier}/{prefixe}-{annee}.csv", sep=";", dtype=str)
        if annee == 2014:
            df.to_csv(sortie, sep=";", index=False)
        else:
            df.to_csv(sortie, sep=";", index=False, mode="a", header=False)