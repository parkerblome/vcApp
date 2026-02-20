import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
import os
import subprocess
import random
import time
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
    
    onnx_path = "vcpoker_temp.onnx"
    dummy_state = torch.randn(1, 167)
    dummy_move = torch.randn(1, 113)
    torch.onnx.export(model, (dummy_state, dummy_move), onnx_path, 
                      input_names=['state', 'move'], output_names=['output'],
                      dynamic_axes={'state': {0: 'batch_size'}, 'move': {0: 'batch_size'}, 'output': {0: 'batch_size'}})
    
    # Use onnx2tf for conversion
    try:
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        python_cmd = "python3" if os.name != 'nt' else "py"
        try:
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
    finally:
        # Restore original training mode
        if was_training:
            model.train()

def play_episode(model_scratch, model_pretrain, episode_idx, num_episodes):
    # Workers always use CPU for simulation
    worker_device = torch.device("cpu")
    
    # Set unique seed for each worker/episode
    seed = (os.getpid() + int(time.time() * 1000) + episode_idx) % 4294967295
    random.seed(seed)
    torch.manual_seed(seed)
    
    env = GameState()
    obs = env.reset(use_shaping=False)
    done = False
    
    # [(player_idx, obs, move_vectors, move_idx, temp), ...]
    steps_data = []
    
    # Stats for this episode
    stats = {
        'total_plays_s': 0, 'total_singles_s': 0, 'pass_opp_s': 0, 'strat_passes_s': 0,
        'total_plays_p': 0, 'total_singles_p': 0, 'pass_opp_p': 0, 'strat_passes_p': 0,
        'total_tricks': 0, 'scratch_tricks_won': 0, 'pretrain_tricks_won': 0
    }
    
    temp = 2.0 + (5.0 * (episode_idx / num_episodes))
    
    while not done:
        current_player = env.current_player
        current_model = model_scratch if current_player < 2 else model_pretrain
        
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(worker_device)
        legal_moves = env.get_legal_moves(current_player)
        
        if not legal_moves:
            move = []
        else:
            move_vectors = [env.encode_move(m) for m in legal_moves]
            move_t = torch.FloatTensor(move_vectors).to(worker_device)
            state_expanded = obs_t.expand(len(legal_moves), -1)
            
            with torch.no_grad():
                scores = current_model(state_expanded, move_t).squeeze(1)
                move_probs = torch.softmax(scores * temp, dim=0)
                m_dist = torch.distributions.Categorical(move_probs)
                
                if random.random() < 0.05:
                    move_idx = torch.randint(0, len(legal_moves), ())
                else:
                    move_idx = m_dist.sample()
            
            move = legal_moves[move_idx.item()]
            
            # Record data for training re-run in main process
            steps_data.append((current_player, obs, move_vectors, move_idx.item(), temp))
            
            # Update Stats
            if current_player < 2: # Scratch
                if not move: # AI passed
                    if any(m for m in legal_moves): # Had other options
                        stats['pass_opp_s'] += 1
                        stats['strat_passes_s'] += 1
                else:
                    stats['total_plays_s'] += 1
                    if len(move) == 1:
                        stats['total_singles_s'] += 1
                    if any(not m for m in legal_moves): # Could have passed
                        stats['pass_opp_s'] += 1
            else: # Pretrain
                if not move: # AI passed
                    if any(m for m in legal_moves): # Had other options
                        stats['pass_opp_p'] += 1
                        stats['strat_passes_p'] += 1
                else:
                    stats['total_plays_p'] += 1
                    if len(move) == 1:
                        stats['total_singles_p'] += 1
                    if any(not m for m in legal_moves): # Could have passed
                        stats['pass_opp_p'] += 1
        
        # Step environment
        obs, rewards, done = env.step(move)
        
        # Check for trick winner
        if env.last_trick_winner != -1:
            stats['total_tricks'] += 1
            if env.last_trick_winner < 2:
                stats['scratch_tricks_won'] += 1
            else:
                stats['pretrain_tricks_won'] += 1
                
    return steps_data, rewards, stats, env.winners

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Paths for models
    medium_path = os.path.join(script_dir, "vcpoker_medium.pth")
    scratch_path = os.path.join(script_dir, "vcpoker_from_scratch.pth")
    pretrain_path = os.path.join(script_dir, "vcpoker_from_medium_pretrain.pth")
    
    model_scratch = PolicyNet().to(device)
    model_pretrain = PolicyNet().to(device)

    # Resume from previous checkpoints if available
    if os.path.exists(scratch_path):
        print(f"Resuming scratch model from {scratch_path}")
        model_scratch.load_state_dict(torch.load(scratch_path, map_location=device))
    else:
        print(f"No existing scratch model at {scratch_path}. Starting scratch model from random init.")

    if os.path.exists(pretrain_path):
        print(f"Resuming pretrain model from {pretrain_path}")
        model_pretrain.load_state_dict(torch.load(pretrain_path, map_location=device))
    elif os.path.exists(medium_path):
        print(f"Initializing pretrain model from medium baseline {medium_path}")
        model_pretrain.load_state_dict(torch.load(medium_path, map_location=device))
    else:
        print(f"WARNING: Neither {pretrain_path} nor {medium_path} found. Pretrain model will start from scratch.")

    # Shared models for workers (simulation always on CPU for parallel speed)
    if device.type == 'cuda':
        model_scratch_cpu = PolicyNet().to("cpu")
        model_pretrain_cpu = PolicyNet().to("cpu")
        model_scratch_cpu.load_state_dict(model_scratch.state_dict())
        model_pretrain_cpu.load_state_dict(model_pretrain.state_dict())
    else:
        model_scratch_cpu = model_scratch
        model_pretrain_cpu = model_pretrain
        
    model_scratch_cpu.share_memory()
    model_pretrain_cpu.share_memory()

    optimizer_scratch = optim.Adam(model_scratch.parameters(), lr=0.0001)
    optimizer_pretrain = optim.Adam(model_pretrain.parameters(), lr=0.0001)
    
    num_episodes = 200000
    batch_size = 500
    num_workers = max(1, mp.cpu_count() - 1)
    print(f"Using {num_workers} workers for parallel simulation")
    
    accumulated_loss_scratch = []
    accumulated_loss_pretrain = []
    
    # Stats
    start_time = time.time()
    total_rewards_scratch = 0
    total_rewards_pretrain = 0
    scratch_wins = 0
    
    total_plays_s = 0
    total_singles_s = 0
    pass_opp_s = 0
    strat_passes_s = 0
    scratch_tricks_won = 0
    total_tricks = 0
    
    total_plays_p = 0
    total_singles_p = 0
    pass_opp_p = 0
    strat_passes_p = 0
    pretrain_tricks_won = 0
    
    # Baseline for REINFORCE
    baseline_scratch = 0.0
    baseline_pretrain = 0.0
    baseline_alpha = 0.01 
    
    pool = mp.Pool(processes=num_workers)
    
    try:
        total_episodes_done = 0
        for batch_start in range(1, num_episodes + 1, batch_size):
            batch_indices = list(range(batch_start, min(batch_start + batch_size, num_episodes + 1)))
            
            # Map parameters for parallel episodes
            args = [(model_scratch_cpu, model_pretrain_cpu, idx, num_episodes) for idx in batch_indices]
            results = pool.starmap(play_episode, args)
            
            # Batch for training re-run
            scratch_data = [] # (obs, moves_list, move_idx, temp, advantage)
            pretrain_data = []

            for steps_data, rewards, ep_stats, winners in results:
                total_episodes_done += 1
                
                # Rewards and Baseline Advantage
                avg_reward_s = (rewards[0] + rewards[1]) / 2.0
                advantage_s = avg_reward_s - baseline_scratch
                
                avg_reward_p = (rewards[2] + rewards[3]) / 2.0
                advantage_p = avg_reward_p - baseline_pretrain
                
                # Collect data for vectorized update
                for p_idx, obs, move_vectors, move_idx, temp in steps_data:
                    if p_idx < 2:
                        scratch_data.append((obs, move_vectors, move_idx, temp, advantage_s))
                    else:
                        pretrain_data.append((obs, move_vectors, move_idx, temp, advantage_p))
                
                # Update Baselines
                baseline_scratch = (1 - baseline_alpha) * baseline_scratch + baseline_alpha * avg_reward_s
                baseline_pretrain = (1 - baseline_alpha) * baseline_pretrain + baseline_alpha * avg_reward_p

                total_rewards_scratch += avg_reward_s
                total_rewards_pretrain += avg_reward_p
                
                if winners and winners[0] in [0, 1]:
                    scratch_wins += 1
                    
                # Aggregate Stats
                total_plays_s += ep_stats['total_plays_s']
                total_singles_s += ep_stats['total_singles_s']
                pass_opp_s += ep_stats['pass_opp_s']
                strat_passes_s += ep_stats['strat_passes_s']
                scratch_tricks_won += ep_stats['scratch_tricks_won']
                
                total_plays_p += ep_stats['total_plays_p']
                total_singles_p += ep_stats['total_singles_p']
                pass_opp_p += ep_stats['pass_opp_p']
                strat_passes_p += ep_stats['strat_passes_p']
                pretrain_tricks_won += ep_stats['pretrain_tricks_won']
                total_tricks += ep_stats['total_tricks']

                # Periodic Logs
                if total_episodes_done % 500 == 0:
                    elapsed = time.time() - start_time
                    win_pct_s = (scratch_wins / 500) * 100
                    
                    singles_pct_s = (total_singles_s / total_plays_s * 100) if total_plays_s > 0 else 0
                    pass_pct_s = (strat_passes_s / pass_opp_s * 100) if pass_opp_s > 0 else 0
                    tricks_pct_s = (scratch_tricks_won / total_tricks * 100) if total_tricks > 0 else 0
                    
                    singles_pct_p = (total_singles_p / total_plays_p * 100) if total_plays_p > 0 else 0
                    pass_pct_p = (strat_passes_p / pass_opp_p * 100) if pass_opp_p > 0 else 0
                    tricks_pct_p = (pretrain_tricks_won / total_tricks * 100) if total_tricks > 0 else 0
                    
                    print(f"Ep {total_episodes_done} | Scratch Win: {win_pct_s:.1f}% | "
                          f"Scratch: Tricks {tricks_pct_s:.1f}%, Singles {singles_pct_s:.1f}%, Strat Pass {pass_pct_s:.1f}% | "
                          f"Pretrain: Tricks {tricks_pct_p:.1f}%, Singles {singles_pct_p:.1f}%, Strat Pass {pass_pct_p:.1f}% | "
                          f"Time: {elapsed:.1f}s")
                    
                    scratch_wins = 0
                    total_plays_s = total_singles_s = pass_opp_s = strat_passes_s = scratch_tricks_won = 0
                    total_plays_p = total_singles_p = pass_opp_p = strat_passes_p = pretrain_tricks_won = 0
                    total_tricks = 0
                    start_time = time.time()

                if total_episodes_done % 5000 == 0:
                    print(f"Saving models at episode {total_episodes_done}...")
                    torch.save(model_scratch.state_dict(), scratch_path)
                    torch.save(model_pretrain.state_dict(), pretrain_path)

            # Batch updates (Vectorized)
            for model, optimizer, data, model_cpu in [
                (model_scratch, optimizer_scratch, scratch_data, model_scratch_cpu),
                (model_pretrain, optimizer_pretrain, pretrain_data, model_pretrain_cpu)
            ]:
                if not data: continue
                
                optimizer.zero_grad()
                batch_loss = []
                
                # Group by number of legal moves to allow partial vectorization
                from collections import defaultdict
                groups = defaultdict(list)
                for item in data:
                    num_moves = len(item[1])
                    groups[num_moves].append(item)
                
                for num_moves, items in groups.items():
                    # items: [(obs, moves, idx, temp, adv), ...]
                    obs_batch = torch.FloatTensor([it[0] for it in items]).to(device)
                    moves_batch = torch.FloatTensor([m for it in items for m in it[1]]).to(device)
                    indices_batch = torch.LongTensor([it[2] for it in items]).to(device)
                    temps_batch = torch.FloatTensor([it[3] for it in items]).to(device).unsqueeze(1)
                    advs_batch = torch.FloatTensor([it[4] for it in items]).to(device)
                    
                    # Expand obs to match all moves in the group
                    obs_expanded = obs_batch.repeat_interleave(num_moves, dim=0)
                    
                    scores = model(obs_expanded, moves_batch).view(len(items), num_moves)
                    move_probs = torch.softmax(scores * temps_batch, dim=1)
                    
                    log_probs = torch.log(move_probs.gather(1, indices_batch.unsqueeze(1)).squeeze(1) + 1e-9)
                    loss = -(log_probs * advs_batch).sum()
                    batch_loss.append(loss)
                
                if batch_loss:
                    total_loss = torch.stack(batch_loss).sum() / len(data)
                    total_loss.backward()
                    optimizer.step()
                    if device.type == 'cuda':
                        model_cpu.load_state_dict(model.state_dict())
    finally:
        pool.close()
        pool.join()

    # Final Save
    torch.save(model_scratch.state_dict(), scratch_path)
    torch.save(model_pretrain.state_dict(), pretrain_path)
    print(f"Training complete. Models saved to {scratch_path} and {pretrain_path}")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    train()
