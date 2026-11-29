import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")

# On retire 2020 : année faussée par le confinement du Covid-19
accidents = accidents[accidents["date"].dt.year != 2020]

accidents["heure"] = accidents["date"].dt.hour
par_heure = accidents["heure"].value_counts().sort_index()
print(par_heure.to_string())

heures = list(par_heure.index)
nombres = list(par_heure.values)

plt.figure(figsize=(10, 5))

plt.bar(heures, nombres, color="steelblue")

plt.title("Nombre d'accidents par heure de la journée (2014-2024, sans 2020)")
plt.xlabel("Heure")
plt.ylabel("Nombre d'accidents")
plt.xticks(range(24))
plt.grid(axis="y", alpha=0.3)

plt.savefig("accidents_par_heure.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans accidents_par_heure.png")
plt.show()
