import os
import sys

import numpy as np
import pandas as pd
import torch

from reseau_accidents import FICHIER_MODELE, Modele, accidents_par_jour, feries, predire, vacances

JOURS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

if len(sys.argv) != 5:
    sys.exit("Usage : python Src/predire_accidents.py jour mois annee nb_jours   (exemple : 18 6 2027 32)")
try:
    jour, mois, annee, nb_jours = (int(v) for v in sys.argv[1:])
    debut = pd.Timestamp(annee, mois, jour)
except ValueError:
    sys.exit("Date invalide : " + "/".join(sys.argv[1:4]))
if nb_jours < 1:
    sys.exit("nb_jours doit valoir au moins 1.")
if not vacances.index[0] <= debut <= vacances.index[-1]:
    sys.exit(f"Les vacances scolaires ne sont connues que du {vacances.index[0]:%d/%m/%Y} au {vacances.index[-1]:%d/%m/%Y}.")
if not os.path.exists(FICHIER_MODELE):
    sys.exit(f"{FICHIER_MODELE} introuvable : lancer d'abord python Src/reseau_accidents.py")

fin = min(debut + pd.Timedelta(days=nb_jours - 1), pd.Timestamp(annee, 12, 31))
dates = pd.date_range(debut, fin)

sauvegarde = torch.load(FICHIER_MODELE)
modeles = []
for poids in sauvegarde["poids"]:
    modele = Modele(sauvegarde["nb_entrees_calendrier"])
    modele.load_state_dict(poids)
    modeles.append(modele)
bas, haut = sauvegarde["fourchette"]
predictions = predire(modeles, sauvegarde["mu"], sauvegarde["sd"], dates)

if os.path.exists("Database/accidents.csv"):
    reel = accidents_par_jour().reindex(dates)
else:
    reel = pd.Series(np.nan, index=dates)

if len(dates) < nb_jours:
    print(f"Période coupée au 31/12/{annee} : {len(dates)} jours prédits au lieu de {nb_jours}.")
avec_reel = reel.notna().any()
entete = f"{'Date':<10}   {'Jour':<8}   {'Férié':^5}   {'Vacances':^8}   {'Prédiction':^10}   {'Fourchette 95 %':^15}"
if avec_reel:
    entete += f"   {'Réel':^5}"
print(entete)
print("-" * len(entete))
for d, p in zip(dates, predictions):
    ferie = "oui" if d in feries else "non"
    en_vacances = "oui" if vacances.loc[d, ["vacances_zone_a", "vacances_zone_b", "vacances_zone_c"]].any() else "non"
    fourchette = f"{p * bas:3.0f} - {p * haut:<3.0f}"
    ligne = f"{d:%d/%m/%Y}   {JOURS[d.day_of_week]:<8}   {ferie:^5}   {en_vacances:^8}   {p:^10.0f}   {fourchette:^15}"
    if avec_reel:
        vrai = "-" if np.isnan(reel[d]) else f"{reel[d]:.0f}"
        ligne += f"   {vrai:^5}"
    print(ligne)

print(f"\nTotal prévu : {predictions.sum():.0f} accidents")
