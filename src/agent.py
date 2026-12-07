import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
import os

# Hyperparametre --> permettent de controler l'apprentissage de notre IA
# Vitesse du reseau de neurone a apprendre | grosse valeur va faire apprendre plus vite mais aussi plus instable donc petite plus sure
LR = 0.001
# Importance des recompenses futures (entre 0 et 1)
# 0.9 = une pomme dans 1 coup vaut 90% d'une pomme tout de suite, dans 2 coups 81%, etc.
# L'IA prefere donc les pommes proches, mais pense quand meme a la suite
GAMMA = 0.9
# Nombre de données pouvant etre stocké
MEMORY_SIZE = 100_000
# Nombre de données qu'on prend pour aller dans le reseau neuronal
BATCH_SIZE = 64

# Fait jouer l'intelligence au hasard pour avoir des données : au debut 100% de hasard,
# puis ca baisse petit a petit (en ligne droite) jusqu'a 1% au bout de EPSILON_PARTIES parties
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_PARTIES = 200

# Donne le gain esperer d'une action dans un état donné, ici la classe defini un reseau de neurones
# __init__ = initialise mon reseau  
# nn.Linear(a, b) cree une couche entierement connecter input → hidden (entrée vers la couche cachée) et hidden → output (couche cachée vers sortie)
# input_size = données en entré  hidden_size = neurones  output_size = neurones de sortie
class LinearQNet(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LinearQNet, self).__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear( hidden_size, output_size)


    def forward(self, x):
        # Applique la première couche linéaire
        # input -> hidden
        # 'x' est ton vecteur d'entrée (l'état actuel du jeu)
        x = F.relu(self.linear1(x))  # applique ReLU pour ajouter de la non-linéarité

        # Applique la deuxième couche linéaire
        # hidden -> output
        # Cela calcule le gain attendu pour chaque action possible
        x = self.linear2(x)

        # Retourne la sortie
        # C'est un vecteur de taille 'output_size', où chaque élément représente
        # le Q-value estimé pour l'action correspondante
        return x

    # Fonction qui permet de sauvegarder dans un dossier, si le dossier existe pas on le crée
    def save(self, file_name = 'model.pth'):
        model_folder_path = './model'
        if not os.path.exists(model_folder_path):
            os.makedirs(model_folder_path)

        file_name = os.path.join(model_folder_path, file_name)
        torch.save(self.state_dict(), file_name)

    # Charge le modele sauvegarde s'il existe. Renvoie True si ca a marche, False sinon
    def load(self, file_name='model.pth'):
        file_name = os.path.join('./model', file_name)
        if os.path.exists(file_name):
            self.load_state_dict(torch.load(file_name, weights_only=True))
            return True
        return False

class QTrainer:
    def __init__(self, model, lr, gamma):

        # 'model' = ton réseau de neurones (LinearQNet)
        # on le stocke dans l'objet pour l'utiliser plus tard
        self.model = model
        self.lr = lr
        
        # importance des récompenses futures
        self.gamma = gamma

        # optimizer = algorithme qui va modifier les poids du réseau
        # Adam est une méthode très utilisée pour entraîner les réseaux
        self.optimizer = optim.Adam( model.parameters(), lr=self.lr) 

        # criterion = fonction qui calcule l'erreur
        # ici MSE = Mean Squared Error (erreur quadratique)
        # elle mesure la différence entre :
        # - ce que le réseau prédit
        # - ce qu'il devrait prédire
        self.criterion = nn.MSELoss()

    
    # state        = état actuel
    # action       = action choisie
    # reward       = récompense reçue
    # next_state   = nouvel état
    # done         = partie terminée ou non
    
    def train_step(self, state, action, reward, next_state, done):
        # PyTorch travaille avec des tensors, pas avec des listes Python donc on convertit.
        state = torch.tensor(np.array(state), dtype = torch.float)
        next_state = torch.tensor(np.array(next_state), dtype = torch.float)
        action = torch.tensor(np.array(action), dtype = torch.long)
        reward = torch.tensor(np.array(reward), dtype = torch.float)


        # Si on a un seul echantillon il faut redimensionner et convertir en matrice
        if len(state.shape) == 1:
            # Le reseau attend un "paquet" d'exemples, donc on transforme 1 exemple en paquet de 1
            state = torch.unsqueeze(state, 0) # (11,) -> (1, 11)
            next_state = torch.unsqueeze(next_state, 0)
            action = torch.unsqueeze(action, 0)
            reward = torch.unsqueeze(reward, 0)
            done = (done, )

        # Predit la valeur Q avec le state actuel
        pred = self.model(state)
        
        # Compare la prediction a la valeur reel
        # .detach() "fige" la cible : le reseau doit se rapprocher d'elle, pas la modifier en meme temps
        target = pred.clone().detach() # tableau prediction cloner
        for idx in range(len(done)):
            # Partie finie : il n'y a pas de suite, la vraie valeur du coup = juste la recompense
            Q_new = reward[idx]

            # Partie pas finie : FORMULE DE BELLMAN
            # valeur du coup = recompense maintenant + gamma * (meilleure valeur possible au coup suivant)
            # C'est comme ca que l'IA apprend qu'un coup sans recompense peut etre bon s'il mene vers une pomme
            if not done[idx]:
                Q_new = reward[idx] + self.gamma * torch.max(self.model(next_state[idx])).item()

            # On ne corrige que la note de l'action vraiment jouee
            # argmax transforme l'action [0, 1, 0] en son numero (ici 1)
            target[idx][torch.argmax(action[idx]).item()] = Q_new

        # Gradient descent : on calcule l'erreur entre la cible et la prediction,
        # puis on modifie un peu les poids du reseau pour reduire cette erreur
        self.optimizer.zero_grad()
        loss = self.criterion(target, pred)
        loss.backward()
        self.optimizer.step()



#- observe le jeu
#- choisit une action
#- mémorise ce qui s'est passé
#- s'entraîne pour devenir meilleure
#- sauvegarde / charge son modèle
class Agent:
    def __init__(self):

        # Nombre total de parties jouées
        # utilisé pour réduire l'exploration avec le temps
        self.n_games = 0

        # Probabilité d'explorer (jouer au hasard)
        self.epsilon = EPSILON_START

        # gamma = importance des récompenses futures
        # proche de 1 → on pense au long terme
        # proche de 0 → on pense seulement à la récompense immédiate
        self.gamma = GAMMA

        # mémoire des expériences passées
        # deque = liste qui garde seulement les dernières expériences
        self.memory = deque(maxlen = MEMORY_SIZE)

        # le réseau de neurones (le cerveau de l'IA)
        # 11 = nombre d'informations sur l'état du jeu
        # 256 = neurones dans la couche cachée
        # 3 = nombre d'actions possibles
        self.model = LinearQNet(11, 256, 3)

        # l'entraîneur qui va ajuster les poids du modèle
        self.trainer = QTrainer(self.model, lr = LR, gamma=self.gamma)

    # Demande au jeu ce que l'IA voit (les 11 informations)
    def get_state(self, game):
        return game.get_state()
    
    # Stocker une expérience dans la mémoire
    def remember(self, state, action, reward, next_state, done):
        # Ajout des echantillons pour un etat, une action donne dans cet etat qui nous donne une recompense et qui nous amene a un etat suivant. done = action amene a la fin de la partie ? oui ou non
        self.memory.append((state, action, reward, next_state, done))


    # MEMOIRE LONGUE : appelee a la fin de chaque partie
    # On reapprend sur 64 souvenirs tires AU HASARD dans toute la memoire.
    # Pourquoi au hasard ? Des coups qui se suivent se ressemblent beaucoup : en melangeant
    # des souvenirs de parties differentes, l'IA apprend des regles generales et n'oublie pas le passe
    def train_long_memory(self):
        # Prendre un échantillon aléatoire d'expériences
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        # On utilise tout si la memoire est trop petite
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)



    # MEMOIRE COURTE : appelee apres chaque coup
    # L'IA apprend tout de suite de ce qu'elle vient de faire (un seul souvenir)
    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)


    # Choisit l'action : [1, 0, 0] tout droit | [0, 1, 0] droite | [0, 0, 1] gauche
    # Plus on va jouer moins il y aura d'action au hasard (epsilon diminue)
    def get_action(self, state):
        self.epsilon = max(EPSILON_END, EPSILON_START - self.n_games / EPSILON_PARTIES)
        final_move = [0, 0, 0]
        # Action au hasard
        if random.random() < self.epsilon:
            move = random.randint(0, 2)
        else:
            # Le modèle prédit la meilleure action
            state0 = torch.tensor (state, dtype = torch.float)
            prediction = self.model(state0)

            # Prendre l'action avec la valeur la plus grande
            move = torch.argmax(prediction).item()
        
        final_move[move] = 1
        return final_move

