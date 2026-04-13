import gymnasium as gym
import minigrid
import numpy as np
import pickle
import time
from collections import defaultdict


def get_state_key(env, obs):
    
    if hasattr(env, 'agent_pos'): pos = env.agent_pos
    else: pos = env.unwrapped.agent_pos
        
    direction = obs['direction']
    
    image = obs['image'] 
    
    def is_dangerous(x, y):
        if x < 0 or x >= 7 or y < 0 or y >= 7: return True 
        obj_type = image[x][y][0]
        if obj_type == 1: return False 
        if obj_type == 8: return False 
        return True

    danger_front = is_dangerous(3, 5)
    danger_left  = is_dangerous(2, 6)
    danger_right = is_dangerous(4, 6)
    
    return (pos, direction, danger_front, danger_left, danger_right)

def run_loaded_demo(env_name, filename):
    print(f"Chargement du fichier '{filename}'...")
    try:
        with open(filename, "rb") as f:
            q_table = pickle.load(f)
        print(f"Succes ! {len(q_table)} etats connus chargés.")
    except FileNotFoundError:
        print("ERREUR : Fichier non trouve. Lancez l'entrainement d'abord !")
        return

    env = gym.make(env_name, render_mode="human")
    print("\n" + "="*40)
    print("DEMO EN LECTURE SEULE (Ctrl+C pour quitter)")
    print("="*40)

    try:
        while True:
            obs, _ = env.reset()
            state = get_state_key(env, obs)
            terminated = False; truncated = False
            step = 0
            
            while not (terminated or truncated):
                q_vals = [q_table.get((state, a), 0.0) for a in range(3)]
                
                if state[2]: 
                    q_vals[2] = -99999
                
                action = np.argmax(q_vals)
                
                if all(v <= -9999 for v in q_vals): action = 0 
                elif all(v == 0 for v in q_vals): action = 2
                
                obs, _, terminated, truncated, _ = env.step(action)
                state = get_state_key(env, obs)
                
                time.sleep(0.1)  
                step += 1
            
            print(f"Fin episode - Pas: {step}")
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nFermeture...")
        env.close()

if __name__ == "__main__":
    ENV_NAME = "MiniGrid-Dynamic-Obstacles-8x8-v0"
    FILE_TO_LOAD = "qlearning_brain_8x8.pkl"
    
    run_loaded_demo(ENV_NAME, FILE_TO_LOAD)