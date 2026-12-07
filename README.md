# IA Snake

![L'IA en train de jouer](Snake_cpt_ecran.png)

Une IA qui apprend **seule** à jouer au Snake grâce au **Deep Q-Learning** (apprentissage par renforcement).

Personne ne lui explique qu'il faut manger les pommes ou éviter les murs. Au début, elle se cogne partout. Ensuite, partie après partie, elle découvre ce qui lui rapporte des points et ce qui la fait perdre.

C'est mon premier projet d'intelligence artificielle. Je l'ai réalisé en suivant un tutoriel, puis je l'ai modifié pour comprendre le rôle de chaque partie du modèle. J'ai ensuite réutilisé la même méthode pour mon [IA Morpion](https://github.com/martin68872/IA-morpion).

## Ce que j'ai ajouté

Dans le tutoriel, il n'y a qu'une seule pomme sur le plateau. J'ai ajouté **plusieurs pommes**, avec une difficulté qui augmente :

| Taille du serpent | Pommes sur le plateau |
|---|---|
| moins de 20 cases | **3** |
| de 20 à 59 cases | **2** |
| 60 cases et plus | **1** |

Avec plusieurs pommes, l'IA doit aussi **choisir où aller**. J'ai donc fait en sorte qu'elle repère la **pomme la plus proche** de sa tête et qu'elle base ses décisions sur celle-ci.

## Lancer le projet

**Prérequis :** Python 3.10 ou plus récent

```bash
cd snake-deep-learning
pip install -r requirements.txt
python game_AI.py
```

> Lance le programme depuis le dossier du projet, sinon il ne trouvera pas le dossier `src/` ni le modèle sauvegardé.

## Commandes

| Touche | Effet |
|---|---|
| **M** | accélérer l'entraînement |
| **L** | ralentir l'entraînement |
| **Fermer la fenêtre** | arrêter et afficher la courbe des scores |

## Ce qu'affiche le jeu

- **Score** : nombre de pommes mangées dans la partie en cours
- **Games** : nombre de parties jouées
- **Record** : meilleur score atteint

À la fermeture, un graphique montre le score de chaque partie et l'évolution du score moyen.

## Comment fonctionne l'IA

### 1. Ce qu'elle voit : 11 informations (oui / non)
| Informations | Détail |
|---|---|
| 3 dangers | un mur ou le corps du serpent juste **devant**, **à droite**, **à gauche** ? |
| 4 directions | le serpent va-t-il à gauche, à droite, en haut, en bas ? |
| 4 positions de pomme | la pomme la plus proche est-elle à gauche, à droite, en haut, en bas ? |

On ne lui donne pas toute la grille (900 cases). Avec peu d'informations bien choisies, elle apprend beaucoup plus vite.

### 2. Ce qu'elle décide : 3 actions
**Tout droit**, **tourner à droite** ou **tourner à gauche**. Les actions sont relatives à la direction du serpent, donc il ne peut jamais faire demi-tour sur lui-même.

Un réseau de neurones (**11 → 256 → 3**) donne une note à chaque action, et l'IA choisit la meilleure.

### 3. Comment elle apprend
| Événement | Récompense |
|---|---|
| Manger une pomme | **+1000** |
| Se cogner (mur ou corps) | **−1000** |
| Jouer trop longtemps sans manger (pour qu'elle ne tourne pas en rond) | **−1000** |

- **Formule de Bellman** : la valeur d'un coup = sa récompense immédiate + 0,9 × la meilleure valeur possible au coup suivant. C'est ce qui lui permet de comprendre qu'un coup sans récompense peut être bon s'il la rapproche d'une pomme.
- **Mémoire courte** : après chaque coup, elle apprend de ce qu'elle vient de faire.
- **Mémoire longue** : à la fin de chaque partie, elle réapprend sur 64 souvenirs tirés au hasard parmi les 100 000 derniers.
- **Exploration** : au début, elle joue 100 % de ses coups au hasard. Cette part descend à 1 % au bout de 200 parties.

## Structure du projet

```
snake-deep-learning/
├── game_AI.py         # le jeu (plateau, déplacements, collisions, affichage) + boucle d'entraînement
├── requirements.txt   # bibliothèques à installer
├── src/
│   └── agent.py       # le cerveau : réseau de neurones, entraîneur, mémoire, choix des actions
└── model/
    └── model.pth      # cerveau sauvegardé
```

Le cerveau est **sauvegardé à chaque nouveau record** et **rechargé automatiquement** au lancement suivant. Pour repartir de zéro, il suffit de supprimer `model/model.pth`.

## Technologies

| Outil | Rôle |
|---|---|
| **Python** | langage du projet |
| **PyTorch** | réseau de neurones et apprentissage |
| **NumPy** | préparation des données pour l'IA |
| **Pygame** | jeu et affichage |
| **Matplotlib** | courbe de progression |

## Pistes d'amélioration

- Donner à l'IA une vision plus large, pour qu'elle évite de s'enfermer dans son propre corps
- Afficher la courbe de progression en direct pendant l'entraînement
