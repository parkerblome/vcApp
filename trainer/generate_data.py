import os
import json
import torch
from simulator import GameState, validate_hand, Card

def generate_expert_data(num_games=1000):
    env = GameState()
    dataset = []
    
    print(f"Generating synthetic expert data for {num_games} games...")
    
    for game_idx in range(num_games):
        obs = env.reset()
        done = False
        
        while not done:
            player_idx = env.current_player
            # Use the "Expert" logic to decide the move
            expert_move = env.get_expert_move(player_idx)
            
            # Record state and action
            # The action we record is the card IDs played, or a special ID for pass
            if not expert_move:
                action_id = 52 # Pass
            else:
                # For supervised learning, we might want to record multiple actions or 
                # just the most important card. But since our model outputs 53 classes,
                # let's record all cards played.
                # Actually, simpler: record the state and the target action vector.
                pass
            
            # Store observations and expert move
            # Convert cards to IDs
            card_ids = [c.to_id() for c in expert_move]
            dataset.append({
                'obs': obs,
                'expert_move': card_ids,
                'is_pass': not expert_move
            })
            
            obs, rewards, done = env.step(expert_move)
            
        if (game_idx + 1) % 100 == 0:
            print(f"Processed {game_idx + 1}/{num_games} games...")

    # Save to file
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "expert_data.json")
    with open(output_path, "w") as f:
        json.dump(dataset, f)
    
    print(f"Dataset generated with {len(dataset)} state-action pairs.")
    print(f"Saved to {output_path}")

if __name__ == "__main__":
    generate_expert_data(5000) # Increased for better pre-training
