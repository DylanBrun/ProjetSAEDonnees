import pandas as pd

df = pd.read_csv("Database/accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")


accidents = df.drop_duplicates("Num_Acc")
print("Nombre d'accidents (Num_Acc différents) :", len(accidents))
print()


cara = pd.read_csv("Database/Cara/caract.csv", sep=";", dtype=str, usecols=["Num_Acc", "dep"])
cara = cara.drop_duplicates("Num_Acc")

cara["dep"] = cara["dep"].str.zfill(2)
accidents = accidents.merge(cara, on="Num_Acc", how="left")

accidents["jour"] = accidents["date"].dt.date
accidents["mois"] = accidents["date"].dt.to_period("M")
accidents["annee"] = accidents["date"].dt.year


par_jour = accidents["jour"].value_counts()
par_mois = accidents["mois"].value_counts()
par_annee = accidents["annee"].value_counts().sort_index()
par_dep = accidents["dep"].value_counts()


print("===== TABLEAU 1 : nombre moyen d'accidents =====")
print("Par jour        :", round(par_jour.mean(), 1), "(sur", len(par_jour), "jours)")
print("Par mois        :", round(par_mois.mean(), 1), "(sur", len(par_mois), "mois)")
print("Par année       :", round(par_annee.mean(), 1), "(sur", len(par_annee), "années)")
print("Par département :", round(par_dep.mean(), 1), "(sur", len(par_dep), "départements)")
print()

print("===== TABLEAU 2 : nombre d'accidents par jour =====")
print("Moyenne    :", round(par_jour.mean(), 2))
print("Médiane    :", par_jour.median())
print("Ecart-type :", round(par_jour.std(), 2))
print("Mode       :", par_jour.mode()[0])
