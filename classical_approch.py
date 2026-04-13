import gymnasium as gym
import minigrid
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import time

# ==============================================================================
# 1. GESTION DE L'ÉTAT (GPS + VISION)
# ==============================================================================
def get_state_key(env, obs):
    """
    État composite pour réussir le 8x8 :
    1. Image (7x7) : Pour voir les obstacles dynamiques (Locaux).
    2. Position (X,Y) : Pour savoir où est le but dans la grande salle (Global).
    3. Direction : Pour savoir vers quel mur on regarde.
    """
    # 1. Image aplatie (Vision locale)
    image_tuple = tuple(obs['image'].flatten())
    
    # 2. Direction (0=Est, 1=Sud, 2=Ouest, 3=Nord)
    direction = obs['direction']
    
    # 3. Position GPS (X, Y)
    # L'agent a besoin de savoir où il est pour naviguer vers le but caché
    if hasattr(env, 'agent_pos'):
        pos = env.agent_pos
    else:
        pos = env.unwrapped.agent_pos 
        
    return (image_tuple, pos, direction)

# ==============================================================================
# 2. STRATÉGIE EPSILON-GREEDY
# ==============================================================================
def choose_action(state, q_table, action_space_n, epsilon):
    if np.random.rand() < epsilon:
        return np.random.randint(action_space_n) # Exploration
    else:
        # Exploitation
        state_actions = [q_table.get((state, a), 0.0) for a in range(action_space_n)]
        
        # Si l'état est inconnu (tous 0), on choisit au hasard pour éviter le blocage
        if all(v == 0 for v in state_actions):
            return np.random.randint(action_space_n)
            
        # Argmax avec gestion des égalités (pour ne pas toujours prendre l'action 0)
        max_val = np.max(state_actions)
        best_actions = [i for i, val in enumerate(state_actions) if val == max_val]
        return np.random.choice(best_actions)

# ==============================================================================
# 3. CALCUL DES RÉCOMPENSES (SHAPING)
# ==============================================================================
def calculate_shaped_reward(reward, state, action, state_action_counts):
    """Calcule la récompense modifiée pour aider l'apprentissage."""
    shaped_reward = reward
    
    # A. Survival Penalty (Si collision, grosse punition)
    if reward == -1:
        shaped_reward = -5.0
    
    # B. Living Penalty (Si rien, petite punition pour forcer le mouvement)
    elif reward == 0:
        shaped_reward = -0.01
        
    # C. Curiosity Bonus (Exploration)
    # On encourage l'agent à visiter des états inconnus
    state_action_counts[(state, action)] += 1
    count = state_action_counts[(state, action)]
    curiosity_bonus = 0.1 / np.sqrt(count)
    
    return shaped_reward + curiosity_bonus

# ==============================================================================
# 4. ALGORITHME SARSA
# ==============================================================================
def train_sarsa(env_name, episodes, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.9998, min_epsilon=0.01):
    env = gym.make(env_name)
    q_table = defaultdict(float)
    state_action_counts = defaultdict(int)
    rewards_history = []
    action_space_n = 3

    for episode in range(episodes):
        obs, _ = env.reset()
        state = get_state_key(env, obs)
        action = choose_action(state, q_table, action_space_n, epsilon) # Action choisie AVANT
        
        total_reward = 0
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = get_state_key(env, next_obs)
            
            # SARSA : On choisit l'action suivante MAINTENANT
            next_action = choose_action(next_state, q_table, action_space_n, epsilon)
            
            # Reward Shaping
            final_reward = calculate_shaped_reward(reward, state, action, state_action_counts)
            
            # Mise à jour SARSA : On utilise Q(S', A')
            next_q = q_table.get((next_state, next_action), 0.0)
            current_q = q_table.get((state, action), 0.0)
            
            q_table[(state, action)] = current_q + alpha * (final_reward + gamma * next_q - current_q)
            
            state = next_state
            action = next_action
            total_reward += reward # On stocke la vraie reward pour le graphique

        rewards_history.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        if (episode + 1) % 1000 == 0:
            print(f"SARSA      | Ep {episode+1} | Eps: {epsilon:.3f} | Avg: {np.mean(rewards_history[-100:]):.4f}")

    env.close()
    return rewards_history, q_table

# ==============================================================================
# 5. ALGORITHME Q-LEARNING
# ==============================================================================
def train_q_learning(env_name, episodes, alpha=0.1, gamma=0.99, epsilon=1.0, epsilon_decay=0.9998, min_epsilon=0.01):
    env = gym.make(env_name)
    q_table = defaultdict(float)
    state_action_counts = defaultdict(int)
    rewards_history = []
    action_space_n = 3

    for episode in range(episodes):
        obs, _ = env.reset()
        state = get_state_key(env, obs)
        
        total_reward = 0
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            action = choose_action(state, q_table, action_space_n, epsilon)
            
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = get_state_key(env, next_obs)
            
            # Reward Shaping
            final_reward = calculate_shaped_reward(reward, state, action, state_action_counts)
            
            # Q-Learning : On prend le MAX des actions futures possibles
            next_max = max([q_table.get((next_state, a), 0.0) for a in range(action_space_n)])
            current_q = q_table.get((state, action), 0.0)
            
            q_table[(state, action)] = current_q + alpha * (final_reward + gamma * next_max - current_q)
            
            state = next_state
            total_reward += reward

        rewards_history.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        if (episode + 1) % 1000 == 0:
            print(f"Q-LEARNING | Ep {episode+1} | Eps: {epsilon:.3f} | Avg: {np.mean(rewards_history[-100:]):.4f}")

    env.close()
    return rewards_history, q_table

# ==============================================================================
# 6. VISUALISATION
# ==============================================================================
def plot_comparison(q_rewards, sarsa_rewards, window=500):
    def smooth(data): return np.convolve(data, np.ones(window)/window, mode='valid')
    
    plt.figure(figsize=(12, 6))
    plt.plot(smooth(q_rewards), label='Q-Learning', color='blue', alpha=0.8)
    plt.plot(smooth(sarsa_rewards), label='SARSA', color='orange', alpha=0.8)
    plt.title(f"Comparaison Q-Learning vs SARSA (Lissé sur {window} épisodes)")
    plt.xlabel("Épisodes")
    plt.ylabel("Récompense Moyenne")
    plt.legend()
    plt.grid(True)
    plt.show()

def run_infinite_demo(env_name, q_table):
    env = gym.make(env_name, render_mode="human")
    print("\nDEMO LANCEE (Ctrl+C pour arrêter)...")
    try:
        while True:
            obs, _ = env.reset()
            state = get_state_key(env, obs)
            terminated = False; truncated = False
            while not (terminated or truncated):
                q_vals = [q_table.get((state, a), 0.0) for a in range(3)]
                action = np.argmax(q_vals)
                if sum(q_vals) == 0: action = 2 # Avancer si inconnu
                
                obs, _, terminated, truncated, _ = env.step(action)
                state = get_state_key(env, obs)
                time.sleep(0.1)
            time.sleep(0.5)
    except KeyboardInterrupt:
        env.close()

# ==============================================================================
# MAIN
# ==============================================================================
if __name__ == "__main__":
    ENV_NAME = "MiniGrid-Dynamic-Obstacles-8x8-v0"
    EPISODES = 25000 # Nécessaire pour 8x8 avec GPS
    
    print(f"--- 1. Entraînement Q-Learning ({EPISODES} épisodes) ---")
    q_rewards, q_table = train_q_learning(ENV_NAME, EPISODES)
    
    print(f"\n--- 2. Entraînement SARSA ({EPISODES} épisodes) ---")
    sarsa_rewards, sarsa_q_table = train_sarsa(ENV_NAME, EPISODES)
    
    print("\n--- 3. Affichage des courbes ---")
    plot_comparison(q_rewards, sarsa_rewards)
    
    print("\n--- 4. Lancement de la démo (SARSA) ---")
    run_infinite_demo(ENV_NAME, sarsa_q_table)