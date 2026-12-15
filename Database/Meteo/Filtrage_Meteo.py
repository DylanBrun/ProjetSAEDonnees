import pandas as pd
import numpy as np

df = pd.read_csv('Database/Meteo/Q_01_previous-1950-2024_RR-T-Vent.csv.gz', delimiter=';')

print(df.head())

df2 = df[["NOM_USUEL", "AAAAMMJJ", "RR"]][df["AAAAMMJJ"] >= 20050000]

df2.to_csv('Database/Meteo_Needed.csv', index=False)