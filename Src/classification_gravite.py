import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report , accuracy_score

# 1 : chargement
def lire(chemin):
    df = pd.read_csv(chemin, sep=";", dtype=str)
    df = df.rename(columns={"Accident_Id": "Num_Acc"})
    return df.apply(lambda c: c.str.strip())  

cara = lire("Database/Cara/caract.csv")
lieux = lire("Database/Lieu/lieux.csv")
usagers = lire("Database/Usagers/usagers.csv")
vehicules = lire("Database/Vehicules/vehicules.csv")

# 2 : préparation et fusion 
cara["date"] = pd.to_datetime(
    cara["an"] + "-" + cara["mois"] + "-" + cara["jour"] + " " + cara["hrmn"],
    format="%Y-%m-%d %H:%M", errors="coerce")
cara = cara[["Num_Acc", "date", "lum", "col", "agg"]]
lieux = lieux.drop_duplicates("Num_Acc")[["Num_Acc", "vma", "catr"]]
nb_pers = usagers.groupby("Num_Acc").size().rename("nb_pers").reset_index()
conducteurs = usagers[usagers["catu"] == "1"][
    ["Num_Acc", "num_veh", "grav", "an_nais", "secu1"]]

vehicules = vehicules.drop_duplicates(["Num_Acc", "num_veh"])[
    ["Num_Acc", "num_veh", "catv", "choc", "manv", "obs", "obsm", "senc"]]
nb_veh = vehicules.groupby("Num_Acc").size().rename("nb_veh").reset_index()

df = cara.merge(lieux, on="Num_Acc")
df = df.merge(conducteurs, on="Num_Acc")
df = df.merge(vehicules, on=["Num_Acc", "num_veh"], how="left")
df = df.merge(nb_veh, on="Num_Acc", how="left")
df = df.merge(nb_pers, on="Num_Acc", how="left")

print(df.shape)
df.to_csv("Database/accidents_vehicules1.csv", sep=";", index=False)

# 3 : nouvelles variables
num = ["vma", "age", "heure", "nb_veh", "nb_pers"]
cat = ["mois", "jour", "lum", "col", "agg", "catr", "secu1",
       "catv", "choc", "manv", "obs", "obsm", "senc"]

df["heure"] = df["date"].dt.hour
df["mois"] = df["date"].dt.month
df["jour"] = df["date"].dt.dayofweek
df["age"] = df["date"].dt.year - pd.to_numeric(df["an_nais"], errors="coerce")
df["vma"] = pd.to_numeric(df["vma"], errors="coerce")
df["vma"] = df["vma"].where(df["vma"].between(10, 130))
df["grav"] = pd.to_numeric(df["grav"], errors="coerce")
df = df[df["grav"].isin([1, 2, 3, 4])]

X = df[num + cat].apply(pd.to_numeric, errors="coerce")
y = df["grav"].astype(int)

# 4 : modèle
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train, test = next(split.split(X, y, groups=df["Num_Acc"]))

model = HistGradientBoostingClassifier(
    categorical_features=cat, learning_rate=0.05, max_iter=500, random_state=42)
model.fit(X.iloc[train], y.iloc[train])

y_test = y.iloc[test]
pred = model.predict(X.iloc[test])
print("Accuracy :", round(accuracy_score(y_test, pred) * 100, 2), "%")
print(classification_report(y.iloc[test], model.predict(X.iloc[test])))