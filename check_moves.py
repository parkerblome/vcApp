
import torch
from simulator import GameState
import random

def check_avg_moves():
    env = GameState()
    total_strat_pass_opps = 0
    total_legal_moves_at_opp = 0
    
    for _ in range(1000):
        env.reset()
        done = False
        while not done:
            player = env.current_player
            legal_moves = env.get_legal_moves(player)
            
            # Check if this is a strategic pass opportunity
            # 1. Must be able to pass (not leading)
            # 2. Must be able to play (have at least one non-pass move)
            has_pass = any(not m for m in legal_moves)
            has_play = any(m for m in legal_moves)
            
            if has_pass and has_play:
                total_strat_pass_opps += 1
                total_legal_moves_at_opp += len(legal_moves)
                
            # Random move to keep game going
            move = random.choice(legal_moves)
            _, _, done = env.step(move)
            
    if total_strat_pass_opps > 0:
        avg_moves = total_legal_moves_at_opp / total_strat_pass_opps
        expected_pass_pct = (0.05 * (1/avg_moves)) * 100
        print(f"Total opportunities: {total_strat_pass_opps}")
        print(f"Average legal moves per opportunity: {avg_moves:.2f}")
        print(f"Expected contribution from 5% randomness: {expected_pass_pct:.2f}%")
    else:
        print("No opportunities found")

if __name__ == "__main__":
    check_avg_moves()
