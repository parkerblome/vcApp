import torch
import torch.nn as nn
import torch.optim as optim
import os
import subprocess
import random
from simulator import GameState, Rank, Suit

# Simple Policy Network (State + Move Scoring)
class PolicyNet(nn.Module):
    def __init__(self, state_size=167, move_size=113):
        super(PolicyNet, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_size + move_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1) # Output a single score for the state-move pair
        )

    def forward(self, state, move):
        x = torch.cat([state, move], dim=1)
        return self.fc(x)

def export_to_tflite(model, path):
    print(f"Exporting to TFLite to {path}...")
    
    # Set model to evaluation mode for export
    was_training = model.training
    model.eval()
    
    onnx_path = "vcpoker_expert.onnx"
    dummy_state = torch.randn(1, 167)
    dummy_move = torch.randn(1, 113)
    torch.onnx.export(model, (dummy_state, dummy_move), onnx_path, 
                      input_names=['state', 'move'], output_names=['output'],
                      dynamic_axes={'state': {0: 'batch_size'}, 'move': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    
    # Use onnx2tf for conversion
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # We use python3 -m onnx2tf to ensure it uses the current python environment's entry point
        # Some environments might fail to find the 'onnx2tf' executable directly in subprocess
        python_cmd = "python3" if os.name != 'nt' else "py"
        try:
            # Corrected flag from --skip_onnx_sim to -nuo
            subprocess.run([python_cmd, "-m", "onnx2tf", "-i", onnx_path, "-o", "saved_model", "-ow", "-nuo"], check=True)
        except subprocess.CalledProcessError as e:
            print(f"onnx2tf failed, but let's check if saved_model was created: {e}")
        
        # Convert saved_model to tflite using tensorflow
        import tensorflow as tf
        converter = tf.lite.TFLiteConverter.from_saved_model("saved_model")
        tflite_model = converter.convert()
        with open(path, "wb") as f:
            f.write(tflite_model)
        print(f"Model exported successfully to {path}")
    except Exception as e:
        print(f"Export failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Restore original training mode
        if was_training:
            model.train()

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    env = GameState()
    model = PolicyNet().to(device)
    
    # Get the directory where train.py is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "vcpoker_expert.pth")
    
    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path}")
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
        except Exception as e:
            print(f"Failed to load existing model (architecture might have changed): {e}")
            print("Starting with a fresh model.")
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Move to script directory to ensure relative paths for onnx/saved_model work correctly
    os.chdir(script_dir)
    
    # Define asset path relative to project root (one level up from trainer/)
    project_root = os.path.dirname(script_dir)
    asset_path = os.path.join(project_root, "VietnamesePokerApp", "app", "src", "main", "assets", "vcpoker_expert.tflite")
    
    # SETTINGS: Toggle Pre-training
    USE_PRETRAINING = False
    
    # NEW: Supervised Learning Pre-training
    expert_data_path = os.path.join(script_dir, "expert_data.json")
    user_data_path = os.path.join(script_dir, "user_recorded_games.json")
    
    training_files = []
    if os.path.exists(expert_data_path): training_files.append(expert_data_path)
    if os.path.exists(user_data_path): training_files.append(user_data_path)

    if USE_PRETRAINING and training_files:
        print(f"Found pre-training data: {training_files}. Running supervised learning...")
        import json
        all_data = []
        for file in training_files:
            with open(file, "r") as f:
                all_data.extend(json.load(f))
        
        # Train for a few epochs
        model.train()
        for epoch in range(5):
            total_loss = 0
            # Shuffle data
            random.shuffle(all_data)
            # Simple batching (size 64)
            for i in range(0, len(all_data), 64):
                batch = all_data[i:i+64]
                states = torch.FloatTensor([item['obs'] for item in batch]).to(device)
                
                # Target: 1 for cards played, 1 for pass if it was a pass
                targets = torch.zeros(len(batch), 53).to(device)
                for b_idx, item in enumerate(batch):
                    if item.get('is_pass', False):
                        targets[b_idx, 52] = 1.0
                    else:
                        for c_id in item.get('expert_move', item.get('action', [])):
                            targets[b_idx, c_id] = 1.0
                
                optimizer.zero_grad()
                outputs = model(states)
                # Binary Cross Entropy as we can have multiple cards
                loss = nn.BCELoss()(outputs, targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Supervised Epoch {epoch+1} - Loss: {total_loss/(max(1, len(all_data)/64)):.4f}")
        print("Supervised pre-training complete.")

    import time
    num_episodes = 1000000
    moving_avg_reward = 0
    
    # Stats counters
    total_plays = 0
    total_singles = 0
    pass_opportunities = 0
    actual_passes = 0
    start_time = time.time()
    
    # Learning rate scheduler for fine-tuning during long runs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_episodes, eta_min=1e-5)
    
    batch_size = 16 # Batching updates
    accumulated_loss = []
    
    for episode in range(1, num_episodes + 1):
        obs = env.reset()
        done = False
        episode_log_probs = [[] for _ in range(4)]
        
        while not done:
            current_player = env.current_player
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            
            # Masking illegal moves
            legal_moves = env.get_legal_moves(current_player)
            if not legal_moves:
                move = [] 
            else:
                # Encode all legal moves
                move_vectors = [env.encode_move(m) for m in legal_moves]
                move_t = torch.FloatTensor(move_vectors).to(device)
                
                # Expand state to match number of moves
                state_expanded = obs_t.expand(len(legal_moves), -1)
                
                # Get scores for each move
                scores = model(state_expanded, move_t).squeeze(1)
                
                # Nudge selection away from singles if patterns are available
                has_patterns = any(len(m) > 1 for m in legal_moves)
                if has_patterns:
                    for i, m in enumerate(legal_moves):
                        if len(m) == 1:
                            scores[i] = scores[i] - 5.0
                
                # In Reinforcement Learning, we sample to explore
                temp_multiplier = 2.0 + (5.0 * (episode / num_episodes))
                move_probs = torch.softmax(scores * temp_multiplier, dim=0) 
                m_dist = torch.distributions.Categorical(move_probs)
                move_idx = m_dist.sample()
                
                move = legal_moves[move_idx.item()]
                
                # 1. State before move
                hand_value_before = env.get_hand_value(current_player)
                
                if not move: # AI passed
                    if any(m for m in legal_moves): # Had other options
                        pass_opportunities += 1
                        actual_passes += 1
                else:
                    total_plays += 1
                    if len(move) == 1:
                        total_singles += 1
                    
                    if any(not m for m in legal_moves): # Could have passed
                        pass_opportunities += 1
                
                # Step environment
                obs, rewards, done = env.step(move)
                
                # 2. Reward calculation after move
                shaping_reward = 0
                if move:
                    hand_value_after = env.get_hand_value(current_player)
                    # "Value of cards removed" - simple heuristic
                    cards_removed_value = sum([((c.rank - 3) / 12.0) ** 2 for c in move])
                    
                    # Hand value change adjusted for cards played
                    # Playing cards SHOULD increase value unless we break patterns.
                    value_diff = hand_value_after - (hand_value_before - cards_removed_value)
                    
                    shaping_reward = value_diff * 2.0 # Scale it
                    
                    # Pattern bonus: higher reward for playing patterns
                    if len(move) > 1:
                        shaping_reward += len(move) * 0.5
                    
                    # Conservation of high cards nudge
                    if len(move) == 1:
                        card = move[0]
                        hand_size = len(env.hands[current_player]) + 1 # size before step
                        if card.rank == Rank.TWO and hand_size > 6:
                            shaping_reward -= 1.0
                        elif card.rank == Rank.ACE and hand_size > 10:
                            shaping_reward -= 0.5
                
                episode_log_probs[current_player].append([m_dist.log_prob(move_idx), shaping_reward])
            
        # Collect loss for this episode
        rewards_t = torch.FloatTensor(rewards).to(device)
        for p_idx in range(4):
            if episode_log_probs[p_idx]:
                for log_prob, shaping in episode_log_probs[p_idx]:
                    accumulated_loss.append(-log_prob * (rewards_t[p_idx] + shaping))
        
        # Actual RL Update every 'batch_size' episodes
        if episode % batch_size == 0 and accumulated_loss:
            optimizer.zero_grad()
            loss = torch.stack(accumulated_loss).mean() # Use mean to stabilize
            loss.backward()
            optimizer.step()
            accumulated_loss = []
            
            # Step the scheduler
            scheduler.step()
            
        moving_avg_reward = 0.99 * moving_avg_reward + 0.01 * rewards[0]
        
        if episode % 100 == 0:
            elapsed = time.time() - start_time
            singles_pct = (total_singles / total_plays * 100) if total_plays > 0 else 0
            pass_pct = (actual_passes / pass_opportunities * 100) if pass_opportunities > 0 else 0
            print(f"Episode {episode}/{num_episodes} - Reward: {moving_avg_reward:.2f} - Singles: {singles_pct:.1f}% - Strategic Pass: {pass_pct:.1f}% - Time: {elapsed:.1f}s")
            # Reset local stats
            total_plays = total_singles = pass_opportunities = actual_passes = 0
            start_time = time.time()

        # Periodic save every 5000 episodes
        if episode % 5000 == 0:
            # Check if we are less than 2000 episodes away from the final episode
            if num_episodes - episode >= 2000:
                print(f"Periodic save at episode {episode}...")
                torch.save(model.state_dict(), model_path)
                # Export to Android (move to CPU and then back to device)
                model.cpu()
                export_to_tflite(model, asset_path)
                model.to(device)
                # Reset working directory after export just in case
                os.chdir(script_dir)

    # Save PyTorch weights
    torch.save(model.state_dict(), model_path)
    print(f"Weights saved to {model_path}")
    
    # Export to Android
    export_to_tflite(model.cpu(), asset_path) # Move to CPU before export

if __name__ == "__main__":
    train()
