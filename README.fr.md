# obstacle-marginals

[English](README.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · **Français**

Code, vérifications numériques et scripts de rejeu routier hors ligne pour « *When Can a Robot Trust Obstacle Marginals after a New Range Measurement?* »

## Présentation

Nous prenons comme cadre de conception une chaîne de perception qui maintient une croyance jointe sur les objets proches mais ne transmet au planificateur que les marginales de présence de chaque objet, et nous étudions ce qui se passe à l'arrivée d'un nouveau retour de télémétrie lidar. Un faisceau lidar renvoie la distance du premier objet occupé le long du rayon ; les occultations passées couplent donc les états des objets même lorsque leurs a priori sont indépendants. Mettre à jour le produit des marginales stockées peut alors conduire, au seuil de risque $\tau$, à une décision de passage ou d'attente sur un corridor différente de celle obtenue en mettant à jour la loi a posteriori jointe.

Le dépôt contient :

- des tests exacts de dépendance pour un faisceau et des bornes de risque dans le pire cas, fondés sur la géométrie du premier retour ;
- des certificats de transfert pour un menu de faisceaux déclaré (exposition structurelle et deux seuils d'enveloppe convexe), ainsi que la compilation exacte de tables de scores pour des séquences d'arrivée fixées ;
- l'élimination de variables, en arithmétique rationnelle exacte et en binary64, sur les modes des objets et les accumulateurs de profondeur du premier retour pour les scènes denses (jusqu'à 39 objets candidats) ;
- les rejeux routiers hors ligne, les mesures de taille de paquets et de TCP en boucle locale, la vérification de l'origine des deux lidars, et les scripts qui tracent toutes les figures de l'article.

## Prérequis

Python 3.10 ou plus récent avec NumPy, SciPy et Matplotlib. Les résultats ont été reproduits avec Python 3.13, NumPy 2.5, SciPy 1.18 et Matplotlib 3.11.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

La vérification de l'origine des deux lidars (`planning_lidar/origins.py`) lit les scans bruts Argoverse 2 au format `.feather` et nécessite en plus `pyarrow` et `pandas`.

## Vérifications et figures sans données externes

Ces commandes s'exécutent directement après clonage :

```sh
# Vérifications exactes (rationnelles) et aléatoires des propositions, exemples et constantes
python incidence_and_theory/final_check.py

# Élimination de variables et seuils d'enveloppe comparés à l'énumération exhaustive sur des fenêtres aléatoires
python dense_replay/tests/test_bruteforce.py
python dense_replay/tests/test_signature.py

# Figures 1, 2, 3 et 7
python planning_lidar/plot.py results/figures
python incidence_and_theory/plot_forest_gate.py results/figures/fig2_forest_gate.pdf
python incidence_and_theory/plot_score_hull.py results/figures/fig3_score_hull.pdf
python interaction_figure/three_way.py results/figures
```

## Structure du dépôt

| Répertoire | Archive de données | Contenu |
| --- | --- | --- |
| [`calibrated_forest/`](calibrated_forest/) | `calibrated_forest_data.zip` | Sélection de la loi de télémétrie sur KITTI, rejeu de transfert sur 32 journaux Argoverse 2, vérification entière des certificats d'enveloppe et figure 5. |
| [`reachable_domain/`](reachable_domain/) | `reachable_domain_data.zip` | Compilateur de scores atteignables, tables de décision exactes à séquence fixée et contre-exemples finis. |
| [`deployment_scaling/`](deployment_scaling/) | `deployment_scaling_data.zip` | Lecteurs à projection répétée et unique, rejeu du coût de transmission en TCP local, créneaux sautés et énumération plafonnée. |
| [`planning_lidar/`](planning_lidar/) | `planning_lidar_data.zip` | Politiques de perception active, réassociation selon l'origine des deux lidars, téléchargement des scans AV2, figures 1 et 4. |
| [`interaction_figure/`](interaction_figure/) | — | Table de 48 cellules occultation × loi de télémétrie × seuil (`three_way_counts.csv`) et figure 7. |
| [`prospective/`](prospective/) | `prospective_data.zip` | Désaccords, complétude des arrivées, couverture des certificats et occupation terminale par les boîtes de véhicules sur la cohorte de confirmation de 64 journaux. |
| [`incidence_and_theory/`](incidence_and_theory/) | `prospective_data.zip` (pour `significance.py` et la figure 6) | Vérification des propositions, incidence par journal et balayage des seuils, figures 2, 3 et 6. |
| [`budget_elimination/`](budget_elimination/) | `budget_elimination_data.zip` | Sensibilité à la loi de télémétrie, budgets d'information à une sonde, ordre des profondeurs, élimination au premier retour et fenêtre à 38 candidats. |
| [`dense_replay/`](dense_replay/) | `dense_replay_data.zip` | Élimination exacte de variables, certificats d'enveloppe, comptage des supports atteignables et effet sur l'itinéraire à 20 m sur les 288 fenêtres tous candidats. |

## Reproduire les rejeux routiers

Les entrées dérivées sont distribuées sous forme de sept archives de données jointes à la release [`v1.0`](https://github.com/Viakaze/obstacle-marginals/releases/tag/v1.0). Chaque archive se décompresse dans `data/<module>/` et contient un fichier `DATA_LICENSE.txt` qui liste ses fichiers et la licence source. Téléchargez les archives nécessaires, décompressez-les dans `data/` et donnez à chaque commande un nouveau chemin de sortie :

```sh
python calibrated_forest/replay.py data/calibrated_forest results/calibrated_forest
python reachable_domain/replay.py data/reachable_domain results/reachable_domain
# Ajouter --skip-tcp pour omettre le chronométrage en boucle locale
python deployment_scaling/replay.py data/deployment_scaling results/deployment_scaling
python planning_lidar/plot.py results/figures --scene data/planning_lidar/scene.json
python prospective/recount.py data/prospective results/prospective.json
python incidence_and_theory/plot_prospective_case.py data/prospective results/figures/fig6_prospective_case.pdf
python budget_elimination/replay.py data/budget_elimination results/budget_elimination
python dense_replay/replay.py data/dense_replay results/dense_replay --workers 4
```

Autres analyses sur les mêmes archives :

```sh
# Politiques de perception active à une observation sur la cohorte de 32 journaux
python planning_lidar/policy.py data/planning_lidar data/planning_lidar/fitted_prefixes.jsonl.gz results/policy

# Incidence par journal et balayage des seuils sur la cohorte de 64 journaux
python incidence_and_theory/significance.py data/prospective/prefixes data/prospective/geometry results/significance data/prospective/box_labels.json

# Vérification entière des 1 358 inégalités de droites d'appui et des actions sous la loi ajustée sur la cohorte de 64 journaux
python calibrated_forest/verify_primary.py data/prospective data/prospective/prefixes results/prospective_integer
```

La vérification de l'origine des deux lidars part des scans Argoverse 2 d'origine (nécessite `pyarrow` et `pandas`) :

```sh
python planning_lidar/fetch_scans.py data/planning_lidar data/av2_raw
python planning_lidar/origins.py data/planning_lidar data/av2_raw results/two_lidar
```

## Jeux de données

Le dépôt contient le code source, la configuration du modèle (`calibrated_forest/design.json`) et une table de comptes agrégés (`interaction_figure/three_way_counts.csv`) ; il ne contient aucun scan de capteur. Les archives de la release sont dérivées des jeux de données suivants et conservent leurs licences non commerciales avec partage dans les mêmes conditions :

- **Argoverse 2 Sensor Dataset** — © 2018–2022 Argo AI, LLC, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) ([jeu de données](https://argoverse.github.io/user-guide/datasets/sensor.html), [conditions](https://argoverse.github.io/user-guide/terms_and_conditions.html)).
- **KITTI Tracking Benchmark** — [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) ([benchmark](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)).

## Licence

Le code source est publié sous [licence MIT](LICENSE). Les archives de données de la release restent soumises aux licences de leurs jeux de données d'origine.
