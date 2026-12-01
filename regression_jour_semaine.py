import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Jour de la semaine à prédire : 0 = lundi, 1 = mardi, ..., 4 = vendredi, 6 = dimanche
JOUR = 0
noms_jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]

df = pd.read_csv("accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")

# Nombre d'accidents pour chaque jour
par_jour = accidents["date"].dt.normalize().value_counts().sort_index()

# On retire 2020 : année faussée par le confinement du Covid-19
par_jour = par_jour[par_jour.index.year != 2020]

# On garde seulement le jour de la semaine choisi
par_jour = par_jour[par_jour.index.dayofweek == JOUR]

dates = par_jour.index
nombres = par_jour.to_numpy()
annees = dates.year.to_numpy()
mois = dates.month.to_numpy()


# Le mois n'est pas une valeur "linéaire" (décembre = 12 n'est pas 12 fois janvier),
# donc on le transforme en 12 colonnes de 0/1 (une par mois).
# Ligne d'entrée du modèle : [année, janvier?, février?, ..., décembre?]
def creer_ligne(annee, m):
    ligne = [annee]
    for k in range(1, 13):
        if m == k:
            ligne.append(1)
        else:
            ligne.append(0)
    return ligne


data = []
for i in range(len(dates)):
    data.append(creer_ligne(annees[i], mois[i]))
data = np.array(data)

# Apprentissage sur 2014-2023, test sur 2024 (le modèle n'a jamais vu 2024)
apprentissage = annees < 2024
test = annees == 2024

reg = LinearRegression()
reg.fit(data[apprentissage], nombres[apprentissage])

prediction_test = reg.predict(data[test])

print("===== Régression linéaire :", noms_jours[JOUR], "=====")
print("Tendance par année           :", round(reg.coef_[0], 2), "accidents")
print("Erreur moyenne sur 2024 (MAE) :", round(mean_absolute_error(nombres[test], prediction_test), 1), "accidents")
print("R² sur 2024                   :", round(r2_score(nombres[test], prediction_test), 2))
print()

# Exemple de prédiction : [année, mois]
t = [[2025, 1], [2025, 6], [2025, 8], [2025, 10]]
for annee, m in t:
    resultat = reg.predict([creer_ligne(annee, m)])[0]
    print("Prédiction pour un", noms_jours[JOUR].lower(), "de", str(m).zfill(2) + "/" + str(annee), ":", round(resultat), "accidents")

# ===== Graphique : 2023 et 2024 réels + prédiction 2025 =====
# Prédiction du modèle pour chaque jour choisi de 2023 à 2025
jours_a_predire = pd.date_range("2023-01-01", "2025-12-31")
jours_a_predire = jours_a_predire[jours_a_predire.dayofweek == JOUR]

data_predire = []
for d in jours_a_predire:
    data_predire.append(creer_ligne(d.year, d.month))
predictions = reg.predict(np.array(data_predire))

plt.figure(figsize=(12, 5))

recents = dates.year >= 2023
plt.scatter(dates[recents], nombres[recents], s=12, color="grey", label="Nombre réel d'accidents")

avant_2025 = jours_a_predire.year < 2025
plt.plot(jours_a_predire[avant_2025], predictions[avant_2025], color="steelblue", label="Modèle (2023 : appris, 2024 : test)")
plt.plot(jours_a_predire[~avant_2025], predictions[~avant_2025], color="red", linestyle="--", label="Prédiction 2025")

plt.axvline(pd.Timestamp("2024-01-01"), color="black", alpha=0.3)
plt.axvline(pd.Timestamp("2025-01-01"), color="black", alpha=0.3)

plt.title("Régression linéaire : nombre d'accidents par " + noms_jours[JOUR].lower() + " (appris sur 2014-2023, sans 2020)")
plt.xlabel("Date")
plt.ylabel("Nombre d'accidents")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("regression_" + noms_jours[JOUR].lower() + ".png", dpi=150, bbox_inches="tight")
print("Graphique enregistré dans regression_" + noms_jours[JOUR].lower() + ".png")
plt.show()
