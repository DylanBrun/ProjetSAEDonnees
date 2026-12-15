import pandas as pd
import matplotlib.pyplot as plt

par_jour = pd.read_csv("Database/accidents_par_jour_annees.csv", sep=";")
par_jour = par_jour[par_jour["Jour_Annee"] != "29/02"]

jours = list(par_jour["Jour_Annee"])
nombres = list(par_jour["Nb_Acc"])
x = range(len(jours))

plt.figure(figsize=(12, 5))
plt.plot(x, nombres, color="steelblue")
premiers = [i for i, j in enumerate(jours) if j.startswith("01/")]
mois = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
plt.xticks(premiers, mois)
plt.title("Nombre d'accidents par jour de l'année (2014-2024, sans 2020)")
plt.xlabel("Jour de l'année")
plt.ylabel("Nombre d'accidents")
plt.grid(alpha=0.3)
plt.xlim(0, len(jours) - 1)
plt.savefig("Images/accidents_par_jour_annees.png", dpi=150, bbox_inches="tight")
