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
    "graphique_accidents_jour.py",
    "graphique_accidents_jour_semaine.py",
    "graphique_accidents_par_jour_annees.py",
    "graphique_vma_gravite.py",
    "histogram_grav_vma.py",
    "explore_accidents.py",
    "changement_heure.py",
    "regression_jour_semaine.py",
    "classification_gravite.py",
    "reseau_accidents.py",
    "graphique_accidents_par_jour_annees_prediction.py"
]
env = dict(os.environ, MPLBACKEND="Agg")
largeur = max(len(s) for s in scripts) + 15

echecs = []
for script in scripts:
    print(script.center(largeur, "-") + ">")
    resultat = subprocess.run([sys.executable, os.path.join("Src", script)], env=env, stdout=subprocess.DEVNULL, input="o\n", text=True)
    if resultat.returncode != 0:
        echecs.append(script)
    print()

if echecs:
    print(f"{len(echecs)} script(s) en échec :")
    for script in echecs:
        print("  -", script)
else:
    print("Tous les scripts se sont exécutés sans erreur.")
