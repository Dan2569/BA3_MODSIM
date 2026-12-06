### TODO

## URGENT (avant ce weekend)
- Chose Strategies, and its values[ ]
  - maxVelocity ? YES - NO
  - minBreakes (Stéphane) ? YES
  - dampStopNGo (Stéphane) ? YES

- Edit the Scenarios[ ]
  - S1 allouer mettre un boolén pour choisir entre 1 et 4 voies (regarder le masque) (Stéphane) : YES
  - S2 & S3 (Daniel) : YES - NO

- Fonction simulate pour que ça prenne 1 et 4 voies (Stéphane) : YES


## IMPORTANT (mardi)
- Overtakes [ ]
  - Update the simulation loop [ ]
  - Update the metric functions to work on 2 lanes [ ]
  - Update the step method to work with overtakes [ ]
    - the circuit template already looks for neighbors on other lane
- Cleanup [ ]

## MEHH (a determiner)
- Template.ipynb [ ]
- Extension [ ]  
  - Reaction time [ ]
  - Optimisation [ ]
    - Front de Pareto [ ]
  - Mixed traffic [ ]
  - Curvature [ ]
- Report [ ]
  - Modelisation [ ]
  - Results [ ]
    - Front de Pareto [ ]
  - Discussion [ ]
  - Limits [ ]

## Current tasks
- Stéphane
  - Implémenter la 3ᵉ stratégie
  - Trouver les paramètres physiques des 3 stratégies
  - Justifier les paramètres physiques des 3 stratégies pour le rapport
  - Calculer v_e pour S3 en fonction de la stratégie

- Daniel
  - Corriger les bugs restants dans scenario.py / metric.py
  - Optimiser l'exécution sur 20 seeds

- Pietro
  - ajouter le temps de réaction dans les stratégies. 
  - Coder les scripts de graphiques :
    - courbes S2 + IC
    - front de Pareto (askip des graphs où l'on doit trouver une zone qui correspond au meilleur compromis qu'on peut avoir)
    - tableaux qui compare les stratégies S1/S3 (S2 retiré vu qu'il est déjà big mdr)