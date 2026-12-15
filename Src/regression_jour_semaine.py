"""
Régression linéaire du nombre d'accidents par jour.

Variables explicatives :
    - année (tendance linéaire)
    - jour de la semaine (encodage one-hot, référence : lundi)
    - mois (encodage one-hot, référence : janvier)

Protocole :
    - apprentissage sur 2014-2023 (2020 exclue : année faussée par le Covid-19)
    - test sur 2024 (année jamais vue par le modèle)
    - comparaison avec un modèle de référence naïf (moyenne d'apprentissage)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FICHIER = "Database/accidents.csv"
ANNEE_EXCLUE = 2020
ANNEE_TEST = 2024
GRAPHIQUE_COURBE = "Images/regression_tous_jours.png"
GRAPHIQUE_MOYENNES = "Images/regression_moyenne_jour_semaine.png"

NOMS_JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
NOMS_MOIS = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin",
             "Juillet", "Août", "Septembre", "Octobre", "Novembre", "Décembre"]


def charger_donnees(fichier):
    """Renvoie un DataFrame avec une ligne par jour : date, année, mois, jour, nb_accidents."""
    # On ne lit que les deux colonnes utiles, ce qui accélère le chargement du gros fichier
    df = pd.read_csv(fichier, sep=";", dtype=str, usecols=["Num_Acc", "date"])
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

    # Le fichier contient une ligne par usager : on ne garde qu'une ligne par accident
    accidents = df.drop_duplicates("Num_Acc")

    # normalize() remet l'heure à 00:00 : tous les accidents d'une même journée ont alors la même date,
    # et value_counts() compte combien il y en a pour chaque journée
    par_jour = accidents["date"].dt.normalize().value_counts().sort_index()
    jours = pd.DataFrame({"date": par_jour.index, "nb_accidents": par_jour.to_numpy()})
    jours["annee"] = jours["date"].dt.year
    jours["mois"] = jours["date"].dt.month
    jours["jour"] = jours["date"].dt.dayofweek  # 0 = lundi, ..., 6 = dimanche

    return jours[jours["annee"] != ANNEE_EXCLUE].reset_index(drop=True)


def creer_modele():
    """Pipeline : one-hot sur jour et mois (première modalité retirée), année laissée telle quelle."""
    # Le jour et le mois sont des catégories (vendredi n'est pas "4 fois plus" que lundi) :
    # OneHotEncoder crée une colonne 0/1 par modalité. drop="first" retire lundi et janvier,
    # qui servent de référence : chaque coefficient se lit donc comme un écart par rapport à eux.
    # L'année est une vraie quantité, elle est transmise sans transformation ("passthrough").
    # Le Pipeline enchaîne cette préparation puis la régression, en un seul objet à entraîner.
    preparation = ColumnTransformer([
        ("categories", OneHotEncoder(drop="first"), ["jour", "mois"]),
        ("tendance", "passthrough", ["annee"]),
    ])
    return Pipeline([("preparation", preparation), ("regression", LinearRegression())])


def evaluer(nom, y_reel, y_predit):
    """Affiche MAE, RMSE et R² sur une même ligne."""
    mae = mean_absolute_error(y_reel, y_predit)
    # MAE : erreur moyenne en nombre d'accidents ; RMSE : pénalise davantage les grosses erreurs ;
    # R² : part de la variation expliquée (1 = parfait, 0 = pas mieux que la moyenne)
    rmse = np.sqrt(mean_squared_error(y_reel, y_predit))
    r2 = r2_score(y_reel, y_predit)
    print(f"{nom:<22} MAE = {mae:5.1f}   RMSE = {rmse:5.1f}   R² = {r2:5.2f}")


def afficher_coefficients(modele):
    """Affiche l'effet de chaque variable, lu par rapport au lundi et à janvier."""
    # scikit-learn nomme les colonnes créées "étape__variable_valeur", par exemple "categories__jour_4" pour vendredi
    noms = modele.named_steps["preparation"].get_feature_names_out()
    coefs = pd.Series(modele.named_steps["regression"].coef_, index=noms)

    print(f"\nTendance par année : {coefs['tendance__annee']:+.2f} accidents par jour")

    print("\nEffet du jour de la semaine (par rapport au lundi) :")
    for j in range(1, 7):
        print(f"   {NOMS_JOURS[j]:<10} {coefs[f'categories__jour_{j}']:+6.1f} accidents")

    print("\nEffet du mois (par rapport à janvier) :")
    for m in range(2, 13):
        print(f"   {NOMS_MOIS[m - 1]:<10} {coefs[f'categories__mois_{m}']:+6.1f} accidents")


def tracer_moyennes(test, prediction):
    """Diagramme en barres : moyenne réelle et prédite d'accidents par jour de la semaine sur l'année de test."""
    resultats = test.assign(prediction=prediction).groupby("jour")[["nb_accidents", "prediction"]].mean()

    x = np.arange(7)
    largeur = 0.4

    fig, ax = plt.subplots(figsize=(10, 5))
    barres_reel = ax.bar(x - largeur / 2, resultats["nb_accidents"], largeur, color="grey", label=f"Réel {ANNEE_TEST}")
    barres_pred = ax.bar(x + largeur / 2, resultats["prediction"], largeur, color="steelblue", label="Prédit par le modèle")
    ax.bar_label(barres_reel, fmt="%.0f", padding=2)
    ax.bar_label(barres_pred, fmt="%.0f", padding=2)

    ax.set_xticks(x, NOMS_JOURS)
    ax.set_ylabel("Nombre moyen d'accidents par jour")
    ax.set_title(f"Moyenne d'accidents par jour de la semaine en {ANNEE_TEST} : réel vs régression linéaire")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(GRAPHIQUE_MOYENNES, dpi=150, bbox_inches="tight")
    print(f"Graphique enregistré dans {GRAPHIQUE_MOYENNES}")


def tracer_courbe(modele, jours):
    """Courbe dans le temps : réel de l'année précédant le test, puis modèle sur l'année de test et prédiction de l'année suivante."""
    debut, fin = ANNEE_TEST - 1, ANNEE_TEST + 1
    # On fabrique un calendrier complet : le modèle peut ainsi prédire aussi des jours futurs, sans données réelles
    calendrier = pd.DataFrame({"date": pd.date_range(f"{debut}-01-01", f"{fin}-12-31")})
    calendrier["annee"] = calendrier["date"].dt.year
    calendrier["mois"] = calendrier["date"].dt.month
    calendrier["jour"] = calendrier["date"].dt.dayofweek
    calendrier["prediction"] = modele.predict(calendrier[["annee", "jour", "mois"]])

    recents = jours[jours["annee"] >= debut]
    avant_futur = calendrier["annee"] <= ANNEE_TEST

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(recents["date"], recents["nb_accidents"], s=6, color="grey", label="Nombre réel d'accidents")
    ax.plot(calendrier.loc[avant_futur, "date"], calendrier.loc[avant_futur, "prediction"],
            color="steelblue", linewidth=0.8, label=f"Modèle ({debut} : appris, {ANNEE_TEST} : test)")
    ax.plot(calendrier.loc[~avant_futur, "date"], calendrier.loc[~avant_futur, "prediction"],
            color="red", linewidth=0.8, label=f"Prédiction {fin}")

    for annee in (ANNEE_TEST, fin):
        ax.axvline(pd.Timestamp(f"{annee}-01-01"), color="black", alpha=0.3)

    ax.set_title(f"Régression linéaire : nombre d'accidents par jour (appris sur 2014-{ANNEE_TEST - 1}, sans {ANNEE_EXCLUE})")
    ax.set_xlabel("Date")
    ax.set_ylabel("Nombre d'accidents")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.savefig(GRAPHIQUE_COURBE, dpi=150, bbox_inches="tight")
    print(f"\nGraphique enregistré dans {GRAPHIQUE_COURBE}")


def predire_date(modele, jours, texte):
    """Prédit le nombre d'accidents pour une date au format JJ-MM-AAAA (le jour de la semaine est déduit de la date)."""
    try:
        date = pd.to_datetime(texte.strip(), format="%d-%m-%Y")
    except ValueError:
        print("   Format invalide : utilisez JJ-MM-AAAA, par exemple 14-08-2025")
        return

    ligne = pd.DataFrame({"annee": [date.year], "jour": [date.dayofweek], "mois": [date.month]})
    prediction = modele.predict(ligne)[0]
    print(f"   {NOMS_JOURS[date.dayofweek]} {date:%d/%m/%Y} : {prediction:.0f} accidents prédits")

    # Si la date existe dans les données, on affiche aussi la valeur réelle pour comparer
    reel = jours.loc[jours["date"] == date, "nb_accidents"]
    if not reel.empty:
        print(f"   Valeur réelle : {reel.iloc[0]} accidents (écart : {prediction - reel.iloc[0]:+.0f})")
    elif date.year == ANNEE_EXCLUE:
        print(f"   Attention : {ANNEE_EXCLUE} a été retirée des données (Covid-19), la prédiction ignore le confinement")


def demander_oui_non(question):
    """Pose une question fermée et renvoie True pour oui, False pour non."""
    while True:
        try:
            reponse = input(f"{question} (o/n) : ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if reponse in ("o", "oui"):
            return True
        if reponse in ("n", "non"):
            return False
        print("   Répondez par o (oui) ou n (non)")


def mode_interactif(modele, jours):
    """Demande des dates à l'utilisateur jusqu'à ce qu'il valide une ligne vide."""
    print("\n===== Prédiction pour une date =====")
    while True:
        try:
            texte = input("Date (JJ-MM-AAAA), ou Entrée pour quitter : ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not texte.strip():
            break
        predire_date(modele, jours, texte)


def main():
    try:
        jours = charger_donnees(FICHIER)
    except FileNotFoundError:
        print(f"Erreur : le fichier {FICHIER} est introuvable dans le dossier courant.")
        print("Générez-le d'abord avec join_all_csv.py, puis lancez ce script depuis le dossier du projet.")
        return
    variables = ["annee", "jour", "mois"]

    apprentissage = jours[jours["annee"] < ANNEE_TEST]
    test = jours[jours["annee"] == ANNEE_TEST]

    modele = creer_modele()
    modele.fit(apprentissage[variables], apprentissage["nb_accidents"])
    prediction = modele.predict(test[variables])

    # Modèle de référence : prédit toujours la moyenne d'apprentissage
    reference = DummyRegressor(strategy="mean")
    reference.fit(apprentissage[variables], apprentissage["nb_accidents"])

    print(f"===== Régression linéaire : test sur {ANNEE_TEST} ({len(test)} jours) =====")
    evaluer("Modèle de référence", test["nb_accidents"], reference.predict(test[variables]))
    evaluer("Régression linéaire", test["nb_accidents"], prediction)

    afficher_coefficients(modele)

    print()
    if demander_oui_non("Voulez-vous générer et afficher les graphiques ?"):
        tracer_courbe(modele, jours)
        tracer_moyennes(test, prediction)
        # Les graphiques s'affichent sans bloquer, pour pouvoir saisir des dates en même temps
        plt.show(block=False)
        plt.pause(0.1)

    mode_interactif(modele, jours)
    plt.close("all")


if __name__ == "__main__":
    main()
