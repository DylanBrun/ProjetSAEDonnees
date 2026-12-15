import pandas as pd

cara = pd.read_csv("Database/Cara/caract.csv", sep=";", dtype=str)
lieux = pd.read_csv("Database/Lieu/lieux.csv", sep=";", dtype=str)
usagers = pd.read_csv("Database/Usagers/usagers.csv", sep=";", dtype=str)
ville = pd.read_csv("Database/Ville/019HexaSmal.csv", sep=";", dtype=str, encoding="latin-1")

cara["date"] = pd.to_datetime(cara["an"] + "-" + cara["mois"] + "-" + cara["jour"] + " " + cara["hrmn"])

lieux = lieux.drop_duplicates("Num_Acc")

conducteurs = usagers[usagers["catu"] == "1"]

ville = ville.drop_duplicates("#Code_commune_INSEE")

df = cara.merge(lieux, on="Num_Acc")
df = df.merge(conducteurs, on="Num_Acc")
df = df.merge(ville, left_on="com", right_on="#Code_commune_INSEE", how="left")

df = df[["Num_Acc", "date", "adr", "Nom_de_la_commune", "vma", "lum", "an_nais", "grav"]]
df.columns = ["Num_Acc", "date", "Adr", "Com", "VMA", "LUM", "An_Nais", "Grav"]

df["Grav"] = df["Grav"].map({"1": "0", "4": "1", "3": "2", "2": "3"})

df["Jour_Semaine"] = df["date"].dt.day_of_week.map({0: "Lundi", 1: "Mardi", 2: "Mercredi", 3: "Jeudi", 4: "Vendredi", 5: "Samedi", 6: "Dimanche"})

df.to_csv("Database/accidents.csv", sep=";", index=False, date_format="%d/%m/%Y %H:%M")
