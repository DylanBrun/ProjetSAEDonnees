import pandas as pd

df = pd.read_csv("Database/accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")
accidents = accidents[accidents["date"].dt.year != 2020]
accidents["mois_jour"] = accidents["date"].dt.strftime("%m/%d")

par_jour = accidents["mois_jour"].value_counts().sort_index()
jours = [j[3:] + "/" + j[:2] for j in par_jour.index]

resultat = pd.DataFrame({"Jour_Annee": jours, "Nb_Acc": par_jour.values})
resultat.to_csv("Database/accidents_par_jour_annees.csv", sep=";", index=False)
