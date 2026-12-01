import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("accidents.csv", sep=";", dtype=str)

df["VMA"] = pd.to_numeric(df["VMA"], errors="coerce")
df["Grav"] = pd.to_numeric(df["Grav"], errors="coerce")

d = df.dropna(subset=["VMA", "Grav"])
d = d[d["Grav"].isin([0, 1, 2, 3])]
d = d[d["VMA"].between(5, 130)]

d["VMA_classe"] = pd.cut(
    d["VMA"],
    bins=[0, 50, 80, 130],
    labels=["≤ 50 km/h", "51-80 km/h", "81-130 km/h"] )

# Grav est rendue ordinale dans join_all_csv.py : 0 indemne < 1 léger < 2 hospitalisé < 3 tué
labels = {0: "Indemne", 1: "Blessé léger", 2: "Blessé hospitalisé", 3: "Tué"}
ordre = ["Indemne", "Blessé léger", "Blessé hospitalisé", "Tué"]
d["Grav_label"] = d["Grav"].map(labels)

pd.crosstab(d["VMA_classe"], d["Grav_label"])[ordre].plot(kind="bar", figsize=(10, 6))
plt.xlabel("Classe de VMA")
plt.ylabel("Nombre de conducteurs")
plt.title("Gravité selon la classe de VMA")
plt.xticks(rotation=0)
plt.savefig("histogram_grav_vma.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans histogram_grav_vma.png")
plt.show()