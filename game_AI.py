# Projet en deep Q learning pour un snake
# Importation necessaire
import pygame
import random
import sys
import numpy as np
import matplotlib.pyplot as plt
from src.agent import Agent, EPSILON_PARTIES

# Initialise pygame
pygame.init()

# Definition des constantes
SCREEN_WIDTH = 750
SCREEN_HEIGHT = 750
CELL_SIZE = 25
GRID_SIZE = SCREEN_WIDTH // CELL_SIZE
SPEED = 500

# clock
clock = pygame.time.Clock()


# couleurs
# BACKGROUND_COLOR = (30, 30, 30)
BACKGROUND_GRID_COLOR_1 = (0, 170, 0)  
BACKGROUND_GRID_COLOR_2 = (0, 140, 0)
SNAKE_COLOR =(255, 215, 0)       
APPLE_COLOR = (200, 0, 0)      
BORDER_COLOR = (0, 80, 0)      
SCORE_COLOR = (20, 20, 20)   

# Creer l'interface graphique
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Jean-Pascal le serpent")

font = pygame.font.Font(None, 36)

# Fonction qui permet d'afficher le score
def plot(scores, mean_scores):

    plt.plot(scores, label = 'Score ')  # trace la courbe des scores
    plt.plot(mean_scores, label = 'Score Moyen')  # trace la courbe des scores moyens
    plt.legend()  # affiche la boîte qui dit quelle courbe est la quelle
    plt.show()  # montre le graphique

class SnakeGameAI:
    def __init__(self):

        # Snake at the center
        # Liste qui contient les carres du serpent au depart, le premier element est la tete
        self.snake = [(GRID_SIZE// 2, GRID_SIZE // 2 ), (GRID_SIZE// 2 - 1, GRID_SIZE // 2 ), (GRID_SIZE// 2 - 2, GRID_SIZE // 2 ) ]

        # Variable contenant une direction (1, 0) = droite || (0, 1) = bas || (-1, 0) = gauche || (0, -1) = haut
        self.direction = (1, 0)

        self.apple = self._place_apple()
        self.score = 0

        # Compteur de tours de jeu : si le serpent joue trop longtemps sans manger, on arrete la partie
        # (sinon l'IA pourrait apprendre a tourner en rond a l'infini pour ne jamais mourir)
        self.frame_iteration = 0
        self.clock_wise = [(-1, 0), (0, -1), (1, 0), (0, 1)] # gauche, haut, droite, bas


    # Fonction qui renvoie une LISTE de pommes placees au hasard (ni sur le serpent, ni sur les bords, ni l'une sur l'autre)
    # Le nombre de pommes depend de la taille du serpent :
    #   - moins de 20 cases : 3 pommes (facile, pour que l'IA trouve vite des pommes au debut)
    #   - moins de 60 cases : 2 pommes
    #   - sinon             : 1 seule pomme (plus difficile)
    def _place_apple(self):
        if len(self.snake) < 20:
            while True:
                # randint retourne une valeur entre (a, b), on met random devant car c'est une fonction de sa bibliotheque
                position = [(random.randint(1, GRID_SIZE - 2), random.randint(1, GRID_SIZE - 2)), (random.randint(1, GRID_SIZE - 2), random.randint(1, GRID_SIZE - 2)), (random.randint(1, GRID_SIZE - 2), random.randint(1, GRID_SIZE - 2))]
                if position[0] not in self.snake and position[1] not in self.snake and position[2] not in self.snake :
                    if position[0] != position[1] and position[0] != position[2] and position[2] != position[1]:
                        return position
                    
        elif len(self.snake) < 60:
            while True:
                # randint retourne une valeur entre (a, b), on met random devant car c'est une fonction de sa bibliotheque
                position = [(random.randint(1, GRID_SIZE - 2), random.randint(1, GRID_SIZE - 2)), (random.randint(1, GRID_SIZE - 2), random.randint(1, GRID_SIZE - 2))]
                if position[0] not in self.snake and position[1] not in self.snake:
                    if position[0] != position[1]:
                        return position
                    
        while True:
            # randint retourne une valeur entre (a, b), on met random devant car c'est une fonction de sa bibliotheque
            position = [(random.randint(1, GRID_SIZE - 2), random.randint(1, GRID_SIZE - 2))]
            if position[0] not in self.snake:
                return position

    # Fonction qui reinitialise tout
    def reset(self):
        self.snake = [(GRID_SIZE// 2, GRID_SIZE // 2 ), (GRID_SIZE// 2 - 1, GRID_SIZE // 2 ), (GRID_SIZE// 2 - 2, GRID_SIZE // 2 ) ]
        self.direction = (1, 0)
        self.apple = self._place_apple()
        self.score = 0
        self.frame_iteration = 0

    # Renvoie la pomme la plus proche de la tete (c'est celle que l'IA va viser)
    def _get_closest_apple(self):
        # Récupère la position de la tête du serpent
        head_x, head_y = self.snake[0]

        # Utilise la fonction min() pour trouver la pomme la plus proche
        # self.apple est une liste contenant toutes les pommes présentes sur la grille
        # key=lambda a: ... calcule la distance de chaque pomme à la tête du serpent
        # Ici, la distance est la distance de Manhattan : |x1 - x2| + |y1 - y2|
        closest = min(
            self.apple,
            key=lambda a: abs(a[0] - head_x) + abs(a[1] - head_y)
        )

        # Renvoie la pomme la plus proche sous forme d'un tuple (x, y)
        return closest
    

    # Ce que "voit" l'IA : 11 informations qui valent chacune 0 (non) ou 1 (oui)
    #   - 3 dangers : devant, a droite, a gauche
    #   - 4 directions : gauche, droite, haut, bas (une seule vaut 1)
    #   - 4 positions de la pomme : a gauche, a droite, en haut, en bas
    # On ne lui donne pas toute la grille (900 cases) : avec peu d'informations bien choisies, elle apprend beaucoup plus vite
    def get_state(self):
        # Recupere la tete
        head_x, head_y = self.snake[0]

        # Récupère la pomme la plus proche
        apple_x, apple_y = self._get_closest_apple()

        # dir_gauche = True si le serpent va a gauche (-1, 0) pareil pour les 3 autres directions
        dir_gauche = self.direction == (-1, 0)
        dir_droite = self.direction == (1, 0)
        dir_haut = self.direction == (0, -1)
        dir_bas = self.direction == (0, 1)


        # Liste des 11 informations (True / False). Chaque element est une information separee.
        # Pour les dangers, on utilise "or" : une seule des 4 lignes correspond a la direction actuelle,
        # c'est elle qui decide si l'information vaut True ou False
        state = [

            # DANGER DEVANT : la case juste devant la tete est-elle un mur ou le corps du serpent ?
            # (.....) je vais a droite   (.....)  et la on applique le bloc ! ici on prend donc la ligne dir_droite vu qu'on vient de faire le mouvement droite
            # (..D.X)                    (..DX.)
            # (.....)                    (.....)
            (dir_droite and self._is_collision((head_x +1, head_y))[0]) or
            (dir_gauche and self._is_collision((head_x -1, head_y))[0]) or
            (dir_haut and self._is_collision((head_x, head_y -1))[0]) or
            (dir_bas and self._is_collision((head_x, head_y +1))[0]),


            # DANGER A DROITE (droite du serpent, pas de l'ecran) : mur ou corps ?
            # ex : si le serpent va vers le haut, sa droite est a x + 1
            (dir_haut and self._is_collision((head_x +1, head_y))[0]) or
            (dir_bas and self._is_collision((head_x -1, head_y))[0]) or
            (dir_gauche and self._is_collision((head_x, head_y -1))[0]) or
            (dir_droite and self._is_collision((head_x, head_y +1))[0]),


            # DANGER A GAUCHE (gauche du serpent) : mur ou corps ?
            # ex : si le serpent va vers le bas, sa gauche est a x + 1
            (dir_bas and self._is_collision((head_x +1, head_y))[0]) or
            (dir_haut and self._is_collision((head_x -1, head_y))[0]) or
            (dir_droite and self._is_collision((head_x, head_y -1))[0]) or
            (dir_gauche and self._is_collision((head_x, head_y +1))[0]),

            # Direction du mouvement
            dir_gauche, dir_droite, dir_haut, dir_bas,

            # Position de la pomme par rapport à la tête
            apple_x < head_x,  # Pomme à gauche
            apple_x > head_x,  # Pomme à droite
            apple_y < head_y,  # Pomme en haut
            apple_y > head_y,  # Pomme en bas

        ]

        # Cette ligne renvoie state sous forme d'un array (tableau fait pour les calculs) grace a np.array  et le dtype=int transforme ce qu'il y a dedans en int
        # Donc on passe de ca --> state = [True, False, True] a array([1, 0, 1])
        return np.array(state, dtype=int)
    
    # Fonction qui va gerer les collisions
    # Renvoie (True, -1000) s'il y a collision a cette position, sinon (False, 0)
    # On l'utilise pour la tete (vraie collision) et pour les cases voisines (detecter les dangers dans get_state)
    def _is_collision(self, position=None):
        
        # Si la position = None alors on prend la tete du serpent
        if position is None:
            position = self.snake[0]

        # Check si le serpent entre en collision avec le bord
        # Si le serpent n'est pas entre 1 et la grille -1 (donc le bord) alors on lui donne - 1000
        if not (1 <= position[0] < GRID_SIZE - 1 and 1 <= position[1] < GRID_SIZE - 1 ):
            return True, -1000
        
        # Check si le serpent entre en collision avec son corps
        # self.snake[1:] c'est toutes les valeurs du tableau self.snake a partir de l'indice 1
        if position in self.snake[1:]:
            return True, -1000
        
        return False, 0
    

    # Joue UN tour de jeu avec l'action choisie par l'IA
    # action = [1, 0, 0] tout droit | [0, 1, 0] tourner a droite | [0, 0, 1] tourner a gauche
    # plot_scores / plot_mean_scores servent seulement a afficher la courbe si on ferme la fenetre
    # Renvoie : (recompense, partie_finie, score)
    def play_step(self, action, plot_scores, plot_mean_scores):
        # Boucle sur tous les événements générés par Pygame
        for event in pygame.event.get():

            # Vérifie si l'utilisateur ferme la fenêtre
            if event.type == pygame.QUIT:

                pygame.quit()
                plot(plot_scores, plot_mean_scores)
                sys.exit()

            if event.type == pygame.KEYDOWN:
                global SPEED

                if event.key == pygame.K_m:
                    SPEED += 50
                    print(SPEED)

                elif event.key == pygame.K_l:
                    SPEED = max(10, SPEED - 50)
                    print(SPEED)

        # Compte les tours de jeu (en dehors de la boucle des evenements, sinon il ne compte que les touches pressees)
        self.frame_iteration += 1

        # Trouve l'indice de la direction actuelle dans la liste "des directions" donc clock_wise, dans le sens horaire
        idx = self.clock_wise.index(self.direction)

        # Si l'action est [1, 0, 0], on garde la même direction (pas de rotation)
        if np.array_equal(action, [1, 0, 0]):
            new_dir = self.clock_wise[idx]  # Pas de changement
        
        # Si l'action est [0, 1, 0], on tourne à droite
        elif np.array_equal(action, [0, 1, 0]):
            new_idx = (idx + 1) % 4 # On incrémente l'indice pour tourner à droite, modulo 4 pour rester dans la liste
            new_dir = self.clock_wise[new_idx]

        else : # [0, 0, 1]
            new_idx = (idx - 1) % 4 # On décrémente l'indice pour tourner à gauche, modulo 4 pour rester dans la liste
            new_dir = self.clock_wise[new_idx]

        self.direction = new_dir


        # Code qui permet de deplacer le snake
        head_x, head_y = self.snake[0]
        delta_x, delta_y = self.direction

        # On cree la nouvelle tete en additionnant l'emplacement de la tete actuel et la direction
        new_head = (head_x + delta_x, head_y + delta_y,)

        # Insert la tete a l'indice zero || insert() ne remplace pas il rajoute et decale le reste donc ici la tete est mise tout devant de la liste
        self.snake.insert(0, new_head)

        done = False

        # On recupere ce que renvoie la fonction collision
        collision, reward = self._is_collision()

        # Partie finie si :
        #   - il y a une collision (mur ou corps) -> -1000
        #   - OU le serpent joue depuis trop longtemps (plus de 100 tours par case de serpent) -> -1000
        #     La limite grandit avec le serpent, car un long serpent a besoin de plus de temps pour atteindre une pomme
        if collision or self.frame_iteration > 100*len(self.snake):
            if self.frame_iteration > 100*len(self.snake):
                reward = -1000
            done = True
            return reward, done, self.score
        

        # Check si le serpent mange une pomme -> +1000
        # (on ne retire pas la queue : le serpent grandit d'une case)
        if new_head in self.apple:
            self.score += 1
            reward = 1000
            # On enlève seulement la pomme mangée
            self.apple.remove(new_head)

            # Si toutes les pommes ont été mangées → on respawn
            if len(self.apple) == 0:
                self.apple = self._place_apple()
                
        # Pas de pomme mangee : recompense 0, et on retire la queue pour que le serpent garde la meme taille
        # self.snake.pop() supprime le dernier element de la liste "self.snake"
        else:
            reward = 0
            self.snake.pop()
        
        return reward, done, self.score


    # Dessiner l'interface graphique " TOUT S'EMPILE ! Attention a l'ordre !"
    def draw(self, n_games, record):
        # Fond en damier : on parcourt toutes les cases de l'ecran
        # Si (colonne + ligne) est pair -> couleur 1, sinon couleur 2 : ca alterne comme un echiquier
        for y in range(0, SCREEN_HEIGHT, CELL_SIZE):
            for x in range(0, SCREEN_WIDTH, CELL_SIZE):

                if (x // CELL_SIZE + y // CELL_SIZE) % 2 == 0:
                    color = BACKGROUND_GRID_COLOR_1
                else:
                    color = BACKGROUND_GRID_COLOR_2

                pygame.draw.rect(
                    screen,
                    color,
                    (x, y, CELL_SIZE, CELL_SIZE)
                )

        # Bordure (les murs) : un rectangle vide dont l'epaisseur fait une case
        pygame.draw.rect(screen, BORDER_COLOR, pygame.Rect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT), CELL_SIZE)    



        # Dessine le serpent 
        for x, y in self.snake:
            rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, SNAKE_COLOR, rect)

        # Dessine la pomme
        for apple in self.apple:
            rect = pygame.Rect(apple[0] * CELL_SIZE, apple[1] * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(screen, APPLE_COLOR, rect)

        # Score
        text = font.render(f"Score : {self.score}", True, SCORE_COLOR)
        screen.blit(text, (50,50))

        # Parties et record
        text = font.render(f"Games : {n_games} Record: {record}", True, SCORE_COLOR)
        screen.blit(text, (450,50))
        
        pygame.display.flip()
        

# Boucle principale : l'IA joue et apprend en continu
def train():
    plot_scores = []       # score de chaque partie (pour la courbe)
    plot_mean_scores = []  # score moyen apres chaque partie (pour la courbe)
    total_score = 0
    record = 0
    agent = Agent()        # le cerveau
    game = SnakeGameAI()   # le jeu

    # Si un cerveau est deja sauvegarde, on le recharge pour continuer son entrainement
    # (et on saute la phase ou il joue beaucoup au hasard, il a deja appris)
    if agent.model.load():
        print("Modele charge !")
        agent.n_games = EPSILON_PARTIES

    run = True
    while run :

        # 1) L'IA observe le jeu (les 11 informations)
        state_old = agent.get_state(game)

        # 2) Elle choisit une action (au hasard ou avec son reseau de neurones)
        final_move = agent.get_action(state_old)

        # 3) On joue l'action : le jeu renvoie la recompense et si la partie est finie
        reward, done, score = game.play_step(final_move, plot_scores, plot_mean_scores)

        # 4) L'IA observe le nouvel etat du jeu, apres son action
        state_new = agent.get_state(game)

        # 5) Apprentissage immediat sur ce seul coup (memoire courte)
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # 6) On garde ce coup en memoire pour le reutiliser plus tard
        agent.remember(state_old, final_move, reward, state_new, done)

        # 7) Affichage, et on limite la vitesse a SPEED images par seconde
        game.draw(agent.n_games, record)
        clock.tick(SPEED)

        # Fin de partie
        if done:
            game.reset()
            agent.n_games += 1

            # Apprentissage sur un paquet de souvenirs pris au hasard (memoire longue)
            agent.train_long_memory()

            # Nouveau record -> on sauvegarde le cerveau
            if score > record:
                record = score
                agent.model.save()

            print('Game ', agent.n_games, 'Score ', score, 'Record: ', record)

            # Mise a jour des donnees de la courbe
            plot_scores.append(score)
            total_score += score
            mean_score = total_score / len(plot_scores)
            plot_mean_scores.append(mean_score)

if __name__ == '__main__':
    train()
        

