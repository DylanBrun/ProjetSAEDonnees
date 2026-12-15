import pandas as pd

# Jours de changement d'heure en France (dernier dimanche de mars et d'octobre)
# Règle européenne : voir vie-publique.fr et service-public.fr
# 2020 est retirée (confinement du Covid-19)
# Retirés aussi car le lundi suivant est un jour férié :
#   2016-03-27 -> lundi 28/03/2016 = lundi de Pâques
#   2021-10-31 -> lundi 01/11/2021 = Toussaint
#   2024-03-31 -> lundi 01/04/2024 = lundi de Pâques
jours_changement = [
    "2014-03-30", "2014-10-26",
    "2015-03-29", "2015-10-25",
    "2016-10-30",
    "2017-03-26", "2017-10-29",
    "2018-03-25", "2018-10-28",
    "2019-03-31", "2019-10-27",
    "2021-03-28",
    "2022-03-27", "2022-10-30",
    "2023-03-26", "2023-10-29",
    "2024-10-27",
]

df = pd.read_csv("Database/accidents.csv", sep=";", dtype=str)
df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")

accidents = df.drop_duplicates("Num_Acc")

# On retire 2020 : année faussée par le confinement du Covid-19
accidents = accidents[accidents["date"].dt.year != 2020]

accidents["jour"] = accidents["date"].dt.normalize()
par_jour = accidents["jour"].value_counts().sort_index()

# On regarde le lundi qui suit le changement d'heure (manque de sommeil)
lundis = par_jour[par_jour.index.dayofweek == 0]
moyenne_lundi = lundis.mean()

print("===== Accidents le lundi après un changement d'heure =====")
print("Changement  | Lundi suivant")
total_lundi = 0
for jour in jours_changement:
    lundi = pd.Timestamp(jour) + pd.Timedelta(days=1)
    nb_lundi = par_jour.get(lundi, 0)
    total_lundi += nb_lundi
    print(jour, " |", nb_lundi)

print()
print("Moyenne des lundis après changement :", round(total_lundi / len(jours_changement), 1))
print("Moyenne de tous les lundis          :", round(moyenne_lundi, 1))

moyenne_changement = total_lundi / len(jours_changement)
ecart = (moyenne_changement - moyenne_lundi) / moyenne_lundi * 100
print("Ecart avec tous les lundis          :", round(ecart, 1), "%")

# ===== Seulement le passage à l'heure d'hiver (octobre) =====
jours_hiver = []
for jour in jours_changement:
    if jour[5:7] == "10":
        jours_hiver.append(jour)

# Moyenne des lundis d'octobre (pour comparer à la même saison)
lundis_octobre = lundis[lundis.index.month == 10]

print()
print("===== Passage à l'heure d'hiver uniquement =====")
print("Changement  | Lundi suivant")
total_lundi_hiver = 0
for jour in jours_hiver:
    lundi = pd.Timestamp(jour) + pd.Timedelta(days=1)
    nb_lundi = par_jour.get(lundi, 0)
    total_lundi_hiver += nb_lundi
    print(jour, " |", nb_lundi)

print()
print("Moyenne des lundis après changement d'hiver :", round(total_lundi_hiver / len(jours_hiver), 1))
print("Moyenne de tous les lundis                  :", round(moyenne_lundi, 1))
print("Moyenne des lundis d'octobre                :", round(lundis_octobre.mean(), 1))

moyenne_hiver = total_lundi_hiver / len(jours_hiver)
ecart_tous = (moyenne_hiver - moyenne_lundi) / moyenne_lundi * 100
ecart_octobre = (moyenne_hiver - lundis_octobre.mean()) / lundis_octobre.mean() * 100
print("Ecart avec tous les lundis                  :", round(ecart_tous, 1), "%")
print("Ecart avec les lundis d'octobre             :", round(ecart_octobre, 1), "%")

# ===== Seulement le passage à l'heure d'été (mars) =====
jours_ete = []
for jour in jours_changement:
    if jour[5:7] == "03":
        jours_ete.append(jour)

# Moyenne des lundis de mars (pour comparer à la même saison)
lundis_mars = lundis[lundis.index.month == 3]

print()
print("===== Passage à l'heure d'été uniquement =====")
print("Changement  | Lundi suivant")
total_lundi_ete = 0
for jour in jours_ete:
    lundi = pd.Timestamp(jour) + pd.Timedelta(days=1)
    nb_lundi = par_jour.get(lundi, 0)
    total_lundi_ete += nb_lundi
    print(jour, " |", nb_lundi)

print()
print("Moyenne des lundis après changement d'été :", round(total_lundi_ete / len(jours_ete), 1))
print("Moyenne de tous les lundis                :", round(moyenne_lundi, 1))
print("Moyenne des lundis de mars                :", round(lundis_mars.mean(), 1))

moyenne_ete = total_lundi_ete / len(jours_ete)
ecart_tous = (moyenne_ete - moyenne_lundi) / moyenne_lundi * 100
ecart_mars = (moyenne_ete - lundis_mars.mean()) / lundis_mars.mean() * 100
print("Ecart avec tous les lundis                :", round(ecart_tous, 1), "%")
print("Ecart avec les lundis de mars             :", round(ecart_mars, 1), "%")
