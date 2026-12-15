import copy
import os

import holidays
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

FICHIER_MODELE = "Reseau_neurones/modele_accidents.pt"
NB_GRAINES = 5
PATIENCE = 300

vacances = pd.read_csv("Database/Vacances/vacances_scolaires.csv", parse_dates=["date"]).set_index("date")
feries = holidays.France()


def accidents_par_jour():
    df = pd.read_csv("Database/accidents.csv", sep=";", usecols=["Num_Acc", "date"], dtype=str)
    # accidents.csv contient une ligne par conducteur : on garde une seule ligne par accident
    df = df.drop_duplicates("Num_Acc")
    jours = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M").dt.normalize()
    return jours.value_counts().sort_index()


def features_date(dates):
    annee = ((dates.year - 2014) / 10).to_numpy(dtype=np.float32).reshape(-1, 1)

    semaine = np.eye(7, dtype=np.float32)[dates.day_of_week]
    angle = 2 * np.pi * (dates.day_of_year - 1) / np.where(dates.is_leap_year, 366, 365)
    ferie = np.array([d in feries for d in dates], dtype=np.float32)
    zones = vacances.loc[dates, ["vacances_zone_a", "vacances_zone_b", "vacances_zone_c"]].sum(axis=1).to_numpy() / 3
    lendemain_ferie = np.array([(d - pd.Timedelta(days=1)) in feries and d not in feries for d in dates], dtype=np.float32)

    calendrier = np.column_stack([semaine, np.sin(angle), np.cos(angle), ferie, zones, lendemain_ferie]).astype(np.float32)
    return annee, calendrier


class Modele(nn.Module):
    def __init__(self, nb_entrees_calendrier):
        super().__init__()
        self.tendance = nn.Linear(1, 1)
        self.saison = nn.Sequential(
            nn.Linear(nb_entrees_calendrier, 32), nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, annee, calendrier):
        return self.tendance(annee) + self.saison(calendrier)


def predire(modeles, mu, sd, dates):
    annee, calendrier = features_date(dates)
    entrees = (torch.tensor(annee), torch.tensor(calendrier))
    with torch.no_grad():
        sorties = [modele(*entrees).numpy().ravel() for modele in modeles]
    return np.exp(np.mean(sorties, axis=0) * sd + mu)


def entrainer(graine, x_train, y_train, x_val=None, y_val=None, nb_epoques=5000):
    torch.manual_seed(graine)
    modele = Modele(x_train[1].shape[1])
    optimiseur = torch.optim.Adam(modele.parameters(), lr=0.01)
    perte = nn.MSELoss()

    meilleure_erreur_val, meilleurs_poids, meilleure_epoque = float("inf"), None, 0
    for epoque in range(1, nb_epoques + 1):
        optimiseur.zero_grad()
        erreur = perte(modele(*x_train), y_train)
        erreur.backward()
        optimiseur.step()

        if x_val is None:
            continue
        with torch.no_grad():
            erreur_val = perte(modele(*x_val), y_val).item()
        if erreur_val < meilleure_erreur_val:
            meilleure_erreur_val, meilleurs_poids, meilleure_epoque = erreur_val, copy.deepcopy(modele.state_dict()), epoque
        elif epoque - meilleure_epoque == PATIENCE:
            break

    if x_val is not None:
        modele.load_state_dict(meilleurs_poids)
    return modele, meilleure_epoque


if __name__ == "__main__":
    _, cal = features_date(pd.DatetimeIndex(["2027-06-18", "2027-07-14", "2027-07-03", "2027-07-15"]))
    assert cal[0, 4] == 1, "le 18/06/2027 doit être un vendredi"
    assert cal[1, 9] == 1, "le 14/07/2027 doit être férié"
    assert cal[2, 10] == 1, "le 03/07/2027, les 3 zones doivent être en vacances"
    assert cal[3, 11] == 1 and cal[1, 11] == 0, "le 15/07/2027 doit être un lendemain de férié, pas le 14/07"

    par_jour = accidents_par_jour()
    # 2020 retirée : année faussée par le confinement
    par_jour = par_jour[par_jour.index.year != 2020]
    dates = par_jour.index
    reel = par_jour.to_numpy()
    y_log = np.log(reel)
    annee, calendrier = features_date(dates)

    train = dates.year <= 2022
    val = dates.year == 2023
    test = dates.year == 2024
    tout = np.ones(len(dates), dtype=bool)

    def tenseurs(masque, mu, sd):
        entrees = (torch.tensor(annee[masque]), torch.tensor(calendrier[masque]))
        # unsqueeze(1) : forme (n, 1), comme la sortie du réseau
        cible = torch.tensor((y_log[masque] - mu) / sd, dtype=torch.float32).unsqueeze(1)
        return entrees, cible

    # Étape 1 : évaluation (apprentissage 2014-2022, arrêt sur 2023, note sur 2024)
    mu, sd = float(y_log[train].mean()), float(y_log[train].std())
    x_train, y_train = tenseurs(train, mu, sd)
    x_val, y_val = tenseurs(val, mu, sd)
    modeles, epoques = [], []
    for graine in range(NB_GRAINES):
        modele, epoque = entrainer(graine, x_train, y_train, x_val, y_val)
        modeles.append(modele)
        epoques.append(epoque)

    appris = par_jour[train]
    moyennes = appris.groupby([appris.index.day_of_week, appris.index.month]).mean()
    p_moyenne = np.array([moyennes[(d.day_of_week, d.month)] for d in dates[test]])
    entrees = np.column_stack([annee, calendrier])
    regression = LinearRegression().fit(entrees[train], y_log[train])
    p_lineaire = np.exp(regression.predict(entrees[test]))
    p_reseaux = predire(modeles, mu, sd, dates[test])

    print("Résultats sur 2024 (jamais vu pendant l'apprentissage) :")
    for nom, p in [("Moyenne jour x mois", p_moyenne), ("Régression linéaire", p_lineaire), ("Moyenne des 5 réseaux", p_reseaux)]:
        print(f"  {nom:22}  MAE {mean_absolute_error(reel[test], p):5.1f}  "
              f"RMSE {root_mean_squared_error(reel[test], p):5.1f}  R² {r2_score(reel[test], p):5.2f}  "
              f"MAPE {np.mean(np.abs(p - reel[test]) / reel[test]) * 100:4.1f} %")

    # Fourchette 95 % : 95 % des jours réels de 2023-2024 (non appris à l'étape 1) sont entre bas et haut fois la prédiction
    non_appris = val | test
    rapport = reel[non_appris] / predire(modeles, mu, sd, dates[non_appris])
    bas, haut = np.quantile(rapport, [0.025, 0.975])
    print(f"Fourchette 95 % : de x{bas:.2f} à x{haut:.2f} la prédiction")

    # Étape 2 : modèle final réentraîné sur 2014-2024 ; plus de validation, donc nombre d'époques repris de l'étape 1
    mu, sd = float(y_log.mean()), float(y_log.std())
    x_tout, y_tout = tenseurs(tout, mu, sd)
    modeles_finaux = [entrainer(graine, x_tout, y_tout, nb_epoques=epoque)[0] for graine, epoque in enumerate(epoques)]

    os.makedirs(os.path.dirname(FICHIER_MODELE), exist_ok=True)
    torch.save({"poids": [m.state_dict() for m in modeles_finaux], "nb_entrees_calendrier": calendrier.shape[1],
                "mu": mu, "sd": sd, "fourchette": (float(bas), float(haut))}, FICHIER_MODELE)
    print("Modèle enregistré dans", FICHIER_MODELE)
