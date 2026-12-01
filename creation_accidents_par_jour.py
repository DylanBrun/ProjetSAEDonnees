import pandas as pd

df = pd.read_csv("accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")

accidents = accidents[accidents["date"].dt.year != 2020]

jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
par_jour = accidents["Jour_Semaine"].value_counts().reindex(jours)

resultat = pd.DataFrame({"Jour_Semaine": jours, "Nb_Acc": par_jour.values})
print(resultat.to_string(index=False))

resultat.to_csv("accidents_par_jour_semaine.csv", sep=";", index=False)
