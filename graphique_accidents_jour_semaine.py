import pandas as pd
import matplotlib.pyplot as plt

par_jour = pd.read_csv("accidents_par_jour_semaine.csv", sep=";")
print(par_jour.to_string(index=False))

jours = list(par_jour["Jour_Semaine"])
nombres = list(par_jour["Nb_Acc"])

plt.figure(figsize=(10, 5))

plt.bar(jours, nombres, color="steelblue")

plt.title("Nombre d'accidents par jour de la semaine (2014-2024, sans 2020)")
plt.xlabel("Jour de la semaine")
plt.ylabel("Nombre d'accidents")
plt.grid(axis="y", alpha=0.3)

plt.savefig("accidents_par_jour_semaine.png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans accidents_par_jour_semaine.png")
plt.show()
