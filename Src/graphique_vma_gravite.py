import pandas as pd
import matplotlib.pyplot as plt

lieux = pd.read_csv("Database/Lieu/lieux.csv", sep=";", dtype=str, usecols=["Num_Acc", "vma"])
usagers = pd.read_csv("Database/Usagers/usagers.csv", sep=";", dtype=str, usecols=["Num_Acc", "grav"])

# La gravité n'est pas ordinale dans le CSV : 1 = Indemne, 2 = Tué, 3 = Hospitalisé, 4 = Blessé léger
# On la remet dans l'ordre : 0 = Indemne < 1 = Blessé léger < 2 = Hospitalisé < 3 = Tué
ordre_gravite = {"1": 0, "4": 1, "3": 2, "2": 3}
usagers["gravite"] = usagers["grav"].map(ordre_gravite)
usagers = usagers.dropna(subset=["gravite"])

# Gravité d'un accident = gravité de l'usager le plus touché
# (le fichier ne contient que des accidents corporels : il y a toujours au moins un blessé,
#  donc aucun accident n'a "Indemne" comme gravité maximale)
gravite_accident = usagers.groupby("Num_Acc")["gravite"].max().reset_index()

lieux = lieux.drop_duplicates("Num_Acc")
df = lieux.merge(gravite_accident, on="Num_Acc")

# La VMA n'est renseignée qu'à partir de 2019 (vide de 2014 à 2018)
df = df.dropna(subset=["vma"])

# On retire 2020 : année faussée par le confinement du Covid-19
df = df[df["Num_Acc"].str[:4] != "2020"]

# On garde seulement les vraies limitations de vitesse françaises
# (il y a des valeurs aberrantes comme 500, 900, 1, 2...)
vitesses = [30, 50, 70, 80, 90, 110, 130]
df["vma"] = df["vma"].astype(int)
df = df[df["vma"].isin(vitesses)]

print("Nombre d'accidents étudiés (2019-2024, sans 2020) :", len(df))
print()

# Tableau : pourcentage de chaque gravité pour chaque VMA
tableau = pd.crosstab(df["vma"], df["gravite"], normalize="index") * 100
noms_gravite = ["Blessé léger", "Hospitalisé", "Tué"]
tableau.columns = noms_gravite

nb_accidents = df["vma"].value_counts().sort_index()
tableau["Nb accidents"] = nb_accidents

print("===== Gravité des accidents selon la VMA (en %) =====")
print(tableau.round(1).to_string())

# ===== Graphique : barres empilées en pourcentage =====
couleurs = ["#f5d76e", "#f0a04b", "#d64545"]
positions = range(len(vitesses))

plt.figure(figsize=(10, 6))

bas = [0] * len(vitesses)
for i in range(3):
    valeurs = list(tableau[noms_gravite[i]])
    plt.bar(positions, valeurs, bottom=bas, color=couleurs[i], label=noms_gravite[i])

    # On affiche le pourcentage dans la barre s'il y a la place
    for j in range(len(vitesses)):
        if valeurs[j] > 2:
            plt.text(j, bas[j] + valeurs[j] / 2, str(round(valeurs[j], 1)) + "%", ha="center", va="center", fontsize=9)

    for j in range(len(vitesses)):
        bas[j] = bas[j] + valeurs[j]

# Nombre d'accidents sous chaque vitesse
etiquettes = []
for v in vitesses:
    etiquettes.append(str(v) + " km/h\n(" + str(nb_accidents[v]) + " acc.)")
plt.xticks(positions, etiquettes)

plt.title("Gravité des accidents selon la vitesse maximale autorisée (2019-2024, sans 2020)")
plt.xlabel("Vitesse maximale autorisée (VMA)")
plt.ylabel("Part des accidents (%)")
plt.ylim(0, 100)
plt.legend(title="Usager le plus touché", bbox_to_anchor=(1.01, 1), loc="upper left")

plt.savefig("Images/gravite_par_vma.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans Images/gravite_par_vma.png")
plt.show()
