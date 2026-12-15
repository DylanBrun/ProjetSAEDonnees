import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Database/accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")

accidents["annee"] = accidents["date"].dt.year
par_annee = accidents["annee"].value_counts().sort_index()
print(par_annee.to_string())

annees = list(par_annee.index)
nombres = list(par_annee.values)

plt.figure(figsize=(10, 5))

plt.plot(annees, nombres, marker="o", color="steelblue")

nb_2020 = par_annee[2020]
plt.plot(2020, nb_2020, marker="o", color="red", markersize=10)

plt.annotate(
    "Confinement du Covid-19",
    xy=(2020, nb_2020),
    xytext=(2016.8, nb_2020 + 1000),
    arrowprops=dict(arrowstyle="->", color="red"),
    color="red",
)

plt.title("Nombre d'accidents par année (2014-2024)")
plt.xlabel("Année")
plt.ylabel("Nombre d'accidents")
plt.xticks(annees)
plt.ylim(40000, 62000)
plt.grid(alpha=0.3)

plt.savefig("Images/accidents_par_annee.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans Images/accidents_par_annee.png")
plt.show()
