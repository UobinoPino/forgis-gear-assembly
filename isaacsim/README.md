# Environnement Isaac Sim — UR12e + Robotiq 2F-140

Ce dossier contient l'environnement NVIDIA Isaac Sim dédié à la cellule **UR12e + Robotiq 2F-140**.

## Géométrie et repère monde

Repère cartésien droit, **Z vers le haut**, unités en **mètres** :

| Élément | Prim USD | Dimensions `(X, Y, Z)` | Position du centre `(X, Y, Z)` | Bornes |
| --- | --- | --- | --- | --- |
| **Robot UR12e + Robotiq 2F-140** | `/World/UR12e` | UR12e (cinématique identique à l'UR10e, portée 1,30 m) + pince Robotiq 2F-140 | Base du robot à `(0, 0, 0)` | Face inférieure de la base à `Z = 0,000 m` |
| **Carré de base** | `/World/Environment/BasePlate` | `0,40 × 0,40 × 0,020 m` (20 mm) | `(0,000, 0,000, -0,010)` | `X ∈ [-0,20, +0,20]`, `Y ∈ [-0,20, +0,20]`, `Z ∈ [-0,020, 0,000]` |
| **Plateau (+Y)** | `/World/Environment/Plateau` | `2,00 × 2,00 × 0,025 m` | `(0,000, +1,200, -0,0075)` | `X ∈ [-1,00, +1,00]`, `Y ∈ [+0,20, +2,20]`, `Z ∈ [-0,020, +0,005]` |
| **Sol de référence** | `/World/Environment/GroundPlane` | Plan infini | `Z = -0,020 m` | Affleurant sous le carré de base et le plateau |

> **Note sur le modèle UR12e** : Universal Robots a renommé l'UR10e 12,5 kg en **UR12e** avec des dimensions, une portée (1300 mm), une embase (Ø190 mm) et des paramètres DH strictement identiques. Par défaut, le script recherche `ur12e.usd` puis bascule automatiquement sur l'asset officiel Isaac Sim `UniversalRobots/ur10e/ur10e.usd`. Vous pouvez fournir un USD personnalisé via `--ur-usd`.

### Vue de dessus (plan X-Y) et coupe latérale (plan Y-Z)

```text
Vue de dessus (+Y vers le haut) :                Coupe latérale (Y-Z) :

    X=-1.0            X=0            X=+1.0          Z=+0.005 m  ______________________ (Plateau)
      +--------------------------------+             Z= 0.000 m |____| (Base UR12e à 0,0,0)
      |                                |             Z=-0.020 m ======----------------- (Sol)
      |        PLATEAU 2m x 2m         |                        Y=-0.2  +0.2          +2.2
      |       (surface Z=+5 mm)        |
      |                                |
      +------------+------+------------+  Y=+0.20 m
                   | 0.4m |  <- Robot UR12e au centre (0,0,0)
                   | base |     sur carré 0.4 x 0.4 m (ép. 20 mm)
                   +------+               Y=-0.20 m
```

## Fichiers

- `env_config.py` : constantes géométriques, dataclasses (`BasePlateSpec`, `PlateauSpec`, `RobotSpec`, `EnvConfig`) et validation mathématique (sans dépendance Isaac Sim).
- `ur12e_env.py` : constructeur de scène Isaac Sim (`UR12eRobotiqEnv`), compatible Isaac Sim 4.5 / 5.x (et fallback 4.2), montage automatique de la pince Robotiq 2F-140 sur `wrist_3_link` / `tool0` via `RobotAssembler` (ou `PhysicsFixedJoint` en fallback).
- `launch_env.py` : point d'entrée CLI pour lancer la simulation (GUI ou headless) et exporter un fichier `.usd`.
- `test_geometry.py` : tests unitaires hors-ligne vérifiant toutes les cotes et contraintes géométriques.

## Utilisation

### 1. Vérifier la configuration hors-ligne (sans Isaac Sim)

```bash
python3 isaacsim/launch_env.py --print-config-only
pytest isaacsim/test_geometry.py
```

### 2. Lancer dans Isaac Sim (avec interface graphique)

Depuis l'interpréteur Python d'Isaac Sim (ex. `/isaac-sim/python.sh` ou votre venv Isaac Sim) :

```bash
/path/to/isaac-sim/python.sh isaacsim/launch_env.py
```

### 3. Générer et sauvegarder la scène en `.usd` (ex. sur instance GPU Brev en headless)

```bash
/path/to/isaac-sim/python.sh isaacsim/launch_env.py \
  --headless \
  --steps 60 \
  --save-usd isaacsim/scenes/ur12e_robotiq_2f140_env.usd
```

### Options utiles

- `--plateau-y-gap 0.0` : espace optionnel (en mètres) en `+Y` entre le bord du carré de base (`y = +0.20 m`) et le plateau.
- `--plateau-thickness 0.025` : épaisseur du plateau (sa surface supérieure reste toujours exactement à `z = +0.005 m`).
- `--robot-yaw-deg 0.0` : orientation de la base du robot autour de `+Z` (en degrés).
- `--ur-usd <chemin>` / `--gripper-usd <chemin>` : surcharge des assets USD locaux ou Nucleus.
- `--gripper-offset X Y Z` / `--gripper-euler-deg R P Y` : ajustement fin du montage de la pince sur la bride `tool0`.
