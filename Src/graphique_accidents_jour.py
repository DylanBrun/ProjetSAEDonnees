import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Database/accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")

# On retire 2020 : année faussée par le confinement du Covid-19
accidents = accidents[accidents["date"].dt.year != 2020]

# dayofweek : 0 = lundi, 6 = dimanche
accidents["jour"] = accidents["date"].dt.dayofweek
par_jour = accidents["jour"].value_counts().sort_index()

noms_jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
nombres = list(par_jour.values)

for i in range(7):
    pourcentage = nombres[i] / sum(nombres) * 100
    print(noms_jours[i], ":", nombres[i], "accidents (", round(pourcentage, 1), "% )")

plt.figure(figsize=(10, 5))

plt.bar(noms_jours, nombres, color="steelblue")

# On affiche le nombre au-dessus de chaque barre
for i in range(7):
    plt.text(i, nombres[i] + 300, str(nombres[i]), ha="center")

plt.title("Nombre d'accidents par jour de la semaine (2014-2024, sans 2020)")
plt.xlabel("Jour de la semaine")
plt.ylabel("Nombre d'accidents")
plt.grid(axis="y", alpha=0.3)

plt.savefig("Images/accidents_par_jour.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans Images/accidents_par_jour.png")
plt.show()
