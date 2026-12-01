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
    "changement_heure.py"
]
env = dict(os.environ, MPLBACKEND="Agg")
largeur = max(len(s) for s in scripts) + 15

for script in scripts:
    print(script.center(largeur, "-") + ">")
    # stdout masqué (les print) ; stderr reste affiché, c'est là que vont les erreurs et warnings
    # check=True : on s'arrête si un script plante, pour ne pas continuer avec des fichiers faux
    subprocess.run([sys.executable, script], check=True, env=env, stdout=subprocess.DEVNULL)
    print()