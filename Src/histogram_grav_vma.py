import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Database/accidents.csv", sep=";", dtype=str)

df["VMA"] = pd.to_numeric(df["VMA"], errors="coerce")
df["Grav"] = pd.to_numeric(df["Grav"], errors="coerce")

d = df.dropna(subset=["VMA", "Grav"]).copy()
d = d[d["Grav"].isin([0, 1, 2, 3])]
d = d[d["VMA"].between(5, 130)].copy()

d["VMA_classe"] = pd.cut(
    d["VMA"],
    bins=[0, 50, 80, 130],
    labels=["≤ 50 km/h", "51-80 km/h", "81-130 km/h"]
)

labels = {0: "Indemne", 1: "Blessé léger", 2: "Blessé hospitalisé", 3: "Tué"}
ordre = ["Indemne", "Blessé léger", "Blessé hospitalisé", "Tué"]
d["Grav_label"] = d["Grav"].map(labels)

# Effectifs
effectifs = pd.crosstab(d["VMA_classe"], d["Grav_label"])[ordre]

# % dans chaque classe (chaque ligne = 100 %)
pct_classe = effectifs.div(effectifs.sum(axis=1), axis=0) * 100

# % de chaque classe sur le total
pct_total = effectifs.sum(axis=1) / effectifs.values.sum() * 100

ax = effectifs.plot(kind="bar", figsize=(12, 7))

# Sur chaque barre : % dans la classe uniquement
for i, container in enumerate(ax.containers):
    gravite = ordre[i]
    textes = [f"{pct_classe.loc[c, gravite]:.1f} %" for c in effectifs.index]
    ax.bar_label(container, labels=textes, fontsize=9, padding=2)

# Sous chaque classe : % du total
ax.set_xticks(range(len(effectifs.index))) 
ax.set_xticklabels(
    [f"{c}\n({pct_total[c]:.1f} % du total)" for c in effectifs.index],
    rotation=0
)

ax.set_xlabel("Classe de VMA")
ax.set_ylabel("Nombre de conducteurs")
ax.set_title("Gravité selon la classe de VMA")
ax.set_ylim(0, effectifs.values.max() * 1.1)
ax.legend(title="Gravité")
plt.tight_layout()
plt.savefig("Images/histogram_grav_vma.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans Images/histogram_grav_vma.png")
plt.show()