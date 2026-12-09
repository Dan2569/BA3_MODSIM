# INFOF305 — Modélisation et simulation : Stratégies de suivi de véhicules

Simulation microscopique de trafic (*car-following*) sur circuit fermé comparant trois stratégies de conduite (`dampStopNGo`, `minBreaks` et `smoothMaxFlow`) selon le débit, la sécurité, la décélération et la convergence vers l'équilibre.

## Structure du dépôt

* **`src/`** : code source de la simulation et de l'analyse
  * `circuit_template.py` : géométrie des circuits (`circle`, `stadium`), placement des véhicules, lois de conduite et intégration temporelle (`v_integrer` et `solve_ivp`)
  * `metric.py` : classe `Trajectory` et calcul des indicateurs (`Q`, `C`, `D_max`, `D_99`, `E(t)`, `t_eps`)
  * `scenario.py` : configuration des scénarios (`S1`, `S2`, `S3`), gestion du retard de perception `tau`, parallélisation et mise en cache (`.pkl`)
  * `analitics.py` : génération des courbes (avec IC à 95 %), fronts de Pareto et tableaux comparatifs
* **`notebooks/`** : expérimentations et visualisation
  * `Template.ipynb` : notebook reproduisant les simulations, les figures et les animations (`FuncAnimation`)
  * `cache/` : résultats simulés mis en cache
* **`report/`** : rédaction et compilation du rapport
  * `main.tex` / `bibliography.bib` / `ulb-template.sty` / `Makefile` : sources LaTeX, bibliographie et compilation
  * `figures/` : graphiques et tableaux exportés pour le rapport
* **`docs/`** : 
    * `INFOF305_projet_26_27-9.pdf` : énoncé et documentation de référence
    * `rapport_final` : rapport du projet de modélisation et simulation
* **`requirements.txt`** : dépendances Python du projet
## Installation 

1. Créer et activer un environnement virtuel :
   ```bash
   python -m venv .venv
   source .venv/bin/activate      # Linux / macOS
   # .venv\Scripts\activate         # Windows (PowerShell)
   ```

2. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

## Exécution

  ```bash
  jupyter notebook notebooks/Template.ipynb 
  ```

Ouvrir et exécuter les cellules de `Template.ipynb` (en veillant à ce que le dossier `cache/` soit accessible ou recalculable). Les figures générées sont enregistrées dans `report/figures/` et intégrées dans le rapport PDF.


## Remarque

**Temps d'exécution** : le dossier notebooks/cache/ est livré vide. Au premier lancement, toutes les simulations (20 graines par scénario) sont recalculées, ce qui peut prendre plusieurs minutes (jusqu'à 15 min selon la machine). Les exécutions suivantes sont quasi instantanées grâce au cache (.pkl).