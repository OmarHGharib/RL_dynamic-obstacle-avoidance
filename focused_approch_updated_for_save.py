import gymnasium as gym
import minigrid
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time
import pickle

# ==============================================================================
# 1. GESTION DE L'ÉTAT : GPS + CAPTEURS (La clé du succès)
# ==============================================================================
def get_state_key(env, obs):
    """
    Transforme l'observation en un état compact et intelligent.
    Au lieu de millions d'images possibles, on réduit à quelques milliers d'états.
    """
    # A. GPS (Position Globale X,Y) -> Pour trouver le chemin du but
    if hasattr(env, 'agent_pos'):
        pos = env.agent_pos
    else:
        pos = env.unwrapped.agent_pos
        
    # B. Direction (0=Est, 1=Sud, 2=Ouest, 3=Nord)
    direction = obs['direction']
    
    # C. CAPTEURS DE DANGER (Vision Locale Simplifiée)
    # L'image est une grille 7x7. L'agent est toujours en bas au centre (x=3, y=6).
    image = obs['image'] 
    
    # Fonction pour dire si une case locale contient un danger (Mur ou Obstacle)
    def is_dangerous(x, y):
        if x < 0 or x >= 7 or y < 0 or y >= 7: return True # Hors map = Mur
        obj_type = image[x][y][0]
        # Dans MiniGrid : 1=Vide, 8=Goal (Vert), 2=Mur, Autres=Obstacles
        if obj_type == 1: return False # Vide = OK
        if obj_type == 8: return False # But = OK (on veut y aller)
        return True # Tout le reste (Mur, Boule, Lave) = DANGER

    # On crée 3 booléens simples
    danger_front = is_dangerous(3, 5) # Case juste devant
    danger_left  = is_dangerous(2, 6) # Case à gauche
    danger_right = is_dangerous(4, 6) # Case à droite
    
    # L'état est un tuple compact
    return (pos, direction, danger_front, danger_left, danger_right)

# ==============================================================================
# 2. FONCTIONS COMMUNES
# ==============================================================================
def choose_action(state, q_table, action_space_n, epsilon):
    """Epsilon-Greedy standard"""
    if np.random.rand() < epsilon:
        return np.random.randint(action_space_n)
    
    state_actions = [q_table.get((state, a), 0.0) for a in range(action_space_n)]
    
    # Si état inconnu, hasard
    if all(v == 0 for v in state_actions):
        return np.random.randint(action_space_n)
        
    # Sinon Argmax (avec gestion des égalités aléatoire)
    max_val = np.max(state_actions)
    best_actions = [i for i, val in enumerate(state_actions) if val == max_val]
    return np.random.choice(best_actions)

def get_shaped_reward(reward, state, action):
    """
    Reward Shaping : On modifie la récompense POUR L'APPRENTISSAGE seulement.
    Cela n'affecte pas le graphique de performance réelle.
    """
    # Si collision (-1), on punit très fort (-10) pour créer un réflexe de peur
    if reward == -1:
        return -10.0 
    
    # Living Penalty : Si on ne fait rien, petite punition pour forcer à avancer
    if reward == 0:
        return -0.05
        
    return reward # Si victoire, on garde le positif

# ==============================================================================
# 3. ALGORITHME Q-LEARNING
# ==============================================================================
def train_q_learning(env_name, episodes, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.9997, min_epsilon=0.01):
    env = gym.make(env_name)
    q_table = defaultdict(float)
    rewards_history = []
    action_space_n = 3

    for episode in range(episodes):
        obs, _ = env.reset()
        state = get_state_key(env, obs)
        total_real_reward = 0
        terminated = False; truncated = False
        
        while not (terminated or truncated):
            action = choose_action(state, q_table, action_space_n, epsilon)
            
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = get_state_key(env, next_obs)
            
            # Récompense modifiée pour l'update
            learn_reward = get_shaped_reward(reward, state, action)
            
            # UPDATE Q-LEARNING : On prend le MAX des actions futures
            next_max = max([q_table.get((next_state, a), 0.0) for a in range(action_space_n)])
            current_q = q_table.get((state, action), 0.0)
            
            q_table[(state, action)] = current_q + alpha * (learn_reward + gamma * next_max - current_q)
            
            state = next_state
            total_real_reward += reward # On stocke la VRAIE reward pour le graph

        rewards_history.append(total_real_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        if (episode+1) % 2000 == 0:
            print(f"Q-LEARNING | Ep {episode+1} | Eps: {epsilon:.2f} | Avg: {np.mean(rewards_history[-100:]):.4f}")

    env.close()
    return rewards_history, q_table

# ==============================================================================
# 4. ALGORITHME SARSA
# ==============================================================================
def train_sarsa(env_name, episodes, alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.9997, min_epsilon=0.01):
    env = gym.make(env_name)
    q_table = defaultdict(float)
    rewards_history = []
    action_space_n = 3

    for episode in range(episodes):
        obs, _ = env.reset()
        state = get_state_key(env, obs)
        action = choose_action(state, q_table, action_space_n, epsilon) # Action choisie AVANT
        
        total_real_reward = 0
        terminated = False; truncated = False
        
        while not (terminated or truncated):
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = get_state_key(env, next_obs)
            next_action = choose_action(next_state, q_table, action_space_n, epsilon) # Action suivante
            
            learn_reward = get_shaped_reward(reward, state, action)
            
            # UPDATE SARSA : On utilise la valeur de l'action SUIVANTE réelle
            next_q = q_table.get((next_state, next_action), 0.0)
            current_q = q_table.get((state, action), 0.0)
            
            q_table[(state, action)] = current_q + alpha * (learn_reward + gamma * next_q - current_q)
            
            state = next_state
            action = next_action
            total_real_reward += reward

        rewards_history.append(total_real_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        if (episode+1) % 2000 == 0:
            print(f"SARSA      | Ep {episode+1} | Eps: {epsilon:.2f} | Avg: {np.mean(rewards_history[-100:]):.4f}")

    env.close()
    return rewards_history, q_table

# ==============================================================================
# 5. VISUALISATION
# ==============================================================================
def plot_comparison(q_rewards, sarsa_rewards, window=500):
    def smooth(data): return np.convolve(data, np.ones(window)/window, mode='valid')
    
    plt.figure(figsize=(12, 6))
    # On trace la ligne Zéro
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5, label="Zone de Succès (>0)")
    
    plt.plot(smooth(q_rewards), label='Q-Learning', color='blue', alpha=0.6)
    plt.plot(smooth(sarsa_rewards), label='SARSA', color='green', linewidth=2)
    
    plt.title(f"Comparaison Q-Learning vs SARSA (Lissée sur {window} épisodes)")
    plt.xlabel("Épisodes")
    plt.ylabel("Récompense Moyenne (Vraie)")
    plt.legend()
    plt.grid(True)
    plt.show()

def run_infinite_demo(env_name, q_table):
    env = gym.make(env_name, render_mode="human")
    print("\n" + "="*40)
    print("DEMO EN COURS (Ctrl+C pour arrêter)")
    print("="*40)
    try:
        while True:
            obs, _ = env.reset()
            state = get_state_key(env, obs)
            terminated = False; truncated = False
            while not (terminated or truncated):
                q_vals = [q_table.get((state, a), 0.0) for a in range(3)]
                
                # SÉCURITÉ : Si le capteur (index 2 du state) dit "Danger Devant"
                # On force l'agent à ne pas avancer (Action 2 interdite)
                if state[2]: # Danger Front is True
                    q_vals[2] = -99999
                
                action = np.argmax(q_vals)
                
                # Déblocage si tout est à 0
                if all(v <= -9999 for v in q_vals): action = 0 # Tourne si coincé
                elif all(v == 0 for v in q_vals): action = 2
                
                obs, _, terminated, truncated, _ = env.step(action)
                state = get_state_key(env, obs)
                time.sleep(0.08) # Vitesse de la démo
            time.sleep(0.5)
    except KeyboardInterrupt:
        env.close()

# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    ENV_NAME = "MiniGrid-Dynamic-Obstacles-8x8-v0"
    EPISODES = 25000 
    
    print(f"--- 1. Entraînement Q-Learning ({EPISODES} ép.) ---")
    q_rewards, q_table = train_q_learning(ENV_NAME, EPISODES)

    print("Sauvegarde Q-Learning...")
    with open("qlearning_brain_8x8.pkl", "wb") as f:
        pickle.dump(dict(q_table), f)
    
    print(f"\n--- 2. Entraînement SARSA ({EPISODES} ép.) ---")
    sarsa_rewards, sarsa_q_table = train_sarsa(ENV_NAME, EPISODES)
    
    print("Sauvegarde SARSA...")
    with open("sarsa_brain_8x8.pkl", "wb") as f:
        pickle.dump(dict(sarsa_q_table), f)

    print("\nTout est sauvegarde")
    print("\n--- 3. Affichage Comparatif ---")
    plot_comparison(q_rewards, sarsa_rewards)
    
    print("\n--- 4. Lancement Démo (SARSA) ---")
    run_infinite_demo(ENV_NAME, sarsa_q_table)