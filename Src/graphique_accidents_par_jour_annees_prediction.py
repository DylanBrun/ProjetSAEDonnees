import pandas as pd
import matplotlib.pyplot as plt
import torch

from reseau_accidents import FICHIER_MODELE, Modele, predire

par_jour = pd.read_csv("Database/accidents_par_jour_annees.csv", sep=";")
par_jour = par_jour[par_jour["Jour_Annee"] != "29/02"]

jours = list(par_jour["Jour_Annee"])
nombres = list(par_jour["Nb_Acc"])
x = range(len(jours))

sauvegarde = torch.load(FICHIER_MODELE)
modeles = []
for poids in sauvegarde["poids"]:
    modele = Modele(sauvegarde["nb_entrees_calendrier"])
    modele.load_state_dict(poids)
    modeles.append(modele)

dates = pd.date_range("2014-01-01", "2024-12-31")
dates = dates[dates.year != 2020]
predictions = pd.Series(predire(modeles, sauvegarde["mu"], sauvegarde["sd"], dates), index=dates)
par_jour_predit = predictions.groupby(dates.strftime("%d/%m")).sum()
predits = [par_jour_predit[j] for j in jours]

plt.figure(figsize=(12, 5))
plt.plot(x, nombres, color="steelblue", label="Réel")
plt.plot(x, predits, color="red", label="Prédit par le réseau de neurones")
premiers = [i for i, j in enumerate(jours) if j.startswith("01/")]
mois = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin", "Juil", "Août", "Sep", "Oct", "Nov", "Déc"]
plt.xticks(premiers, mois)
plt.title("Nombre d'accidents par jour de l'année, réel et prédit (2014-2024, sans 2020)")
plt.xlabel("Jour de l'année")
plt.ylabel("Nombre d'accidents")
plt.legend()
plt.grid(alpha=0.3)
plt.xlim(0, len(jours) - 1)
plt.savefig("Images/accidents_par_jour_annees_prediction.png", dpi=150, bbox_inches="tight")
