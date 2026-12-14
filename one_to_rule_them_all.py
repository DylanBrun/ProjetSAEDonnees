import os
import subprocess
import sys

scripts = [
    "fusion_annees_csv.py",
    "join_all_csv.py",
    "creation_accidents_par_jour.py",
    "creation_accidents_jour_annees.py",
    "graphique_accidents_annee.py",
    "graphique_accidents_heure.py",
    "graphique_accidents_jour_semaine.py",
    "graphique_accidents_par_jour_annees.py",
    "explore_accidents.py",
    "changement_heure.py",
    "reseau_accidents.py",
    "graphique_accidents_par_jour_annees_prediction.py"
]
env = dict(os.environ, MPLBACKEND="Agg")
largeur = max(len(s) for s in scripts) + 15

for script in scripts:
    print(script.center(largeur, "-") + ">")
    subprocess.run([sys.executable, script], check=True, env=env, stdout=subprocess.DEVNULL)
    print()