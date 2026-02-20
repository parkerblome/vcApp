import random
from enum import IntEnum

class Suit(IntEnum):
    SPADES = 1
    CLUBS = 2
    DIAMONDS = 3
    HEARTS = 4

class Rank(IntEnum):
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14
    TWO = 15

class Card:
    def __init__(self, rank, suit):
        self.rank = rank
        self.suit = suit

    def __repr__(self):
        return f"{self.rank.name}_{self.suit.name}"

    def to_id(self):
        return (self.rank - 3) * 4 + (self.suit - 1)

    @staticmethod
    def from_id(card_id):
        rank = Rank((card_id // 4) + 3)
        suit = Suit((card_id % 4) + 1)
        return Card(rank, suit)

    def __lt__(self, other):
        if self.rank != other.rank:
            return self.rank < other.rank
        return self.suit < other.suit

class HandType(IntEnum):
    INVALID = 0
    SINGLE = 1
    PAIR = 2
    TRIPLE = 3
    STRAIGHT = 4
    FOUR_OF_A_KIND = 5
    THREE_PAIRS_STRAIGHT = 6
    FOUR_PAIRS_STRAIGHT = 7

class Hand:
    def __init__(self, cards, hand_type):
        self.cards = sorted(cards)
        self.type = hand_type
        self.high_card = self.cards[-1] if self.cards else None

    def beats(self, other):
        if other is None: return True
        if self.type == HandType.INVALID: return False

        # Chops
        if other.type == HandType.SINGLE and other.high_card.rank == Rank.TWO:
            if self.type in [HandType.FOUR_OF_A_KIND, HandType.THREE_PAIRS_STRAIGHT, HandType.FOUR_PAIRS_STRAIGHT]:
                return True
        if other.type == HandType.PAIR and other.high_card.rank == Rank.TWO:
            if self.type in [HandType.FOUR_OF_A_KIND, HandType.FOUR_PAIRS_STRAIGHT]:
                return True
        if other.type == HandType.THREE_PAIRS_STRAIGHT:
            if self.type in [HandType.FOUR_OF_A_KIND, HandType.FOUR_PAIRS_STRAIGHT]:
                return True
        if other.type == HandType.FOUR_OF_A_KIND:
            if self.type == HandType.FOUR_PAIRS_STRAIGHT:
                return True

        if self.type != other.type: return False
        if len(self.cards) != len(other.cards): return False

        return self.high_card > other.high_card

def validate_hand(cards):
    if not cards: return Hand([], HandType.INVALID)
    sorted_cards = sorted(cards)
    n = len(sorted_cards)

    if n == 1: return Hand(sorted_cards, HandType.SINGLE)
    
    if n == 2:
        if sorted_cards[0].rank == sorted_cards[1].rank:
            return Hand(sorted_cards, HandType.PAIR)
            
    if n == 3:
        if all(c.rank == sorted_cards[0].rank for c in sorted_cards):
            return Hand(sorted_cards, HandType.TRIPLE)
        if is_straight(sorted_cards):
            return Hand(sorted_cards, HandType.STRAIGHT)
            
    if n == 4:
        if all(c.rank == sorted_cards[0].rank for c in sorted_cards):
            return Hand(sorted_cards, HandType.FOUR_OF_A_KIND)
        if is_straight(sorted_cards):
            return Hand(sorted_cards, HandType.STRAIGHT)

    if n == 6:
        if is_consecutive_pairs(sorted_cards, 3):
            return Hand(sorted_cards, HandType.THREE_PAIRS_STRAIGHT)
        if is_straight(sorted_cards):
            return Hand(sorted_cards, HandType.STRAIGHT)
            
    if n == 8:
        if is_consecutive_pairs(sorted_cards, 4):
            return Hand(sorted_cards, HandType.FOUR_PAIRS_STRAIGHT)
        if is_straight(sorted_cards):
            return Hand(sorted_cards, HandType.STRAIGHT)

    if is_straight(sorted_cards):
        return Hand(sorted_cards, HandType.STRAIGHT)

    return Hand(cards, HandType.INVALID)

def is_straight(cards):
    if any(c.rank == Rank.TWO for c in cards): return False
    for i in range(len(cards) - 1):
        if cards[i+1].rank != cards[i].rank + 1: return False
    return True

def is_consecutive_pairs(cards, num_pairs):
    if len(cards) != num_pairs * 2: return False
    if any(c.rank == Rank.TWO for c in cards): return False
    for i in range(num_pairs):
        if cards[i*2].rank != cards[i*2+1].rank: return False
        if i > 0 and cards[i*2].rank != cards[(i-1)*2].rank + 1: return False
    return True

class GameState:
    def __init__(self):
        self.reset()

    def reset(self, use_shaping=True):
        deck = [Card.from_id(i) for i in range(52)]
        random.shuffle(deck)
        self.hands = [sorted(deck[i*13:(i+1)*13]) for i in range(4)]
        self.current_player = self.find_start_player()
        self.last_hand = None
        self.last_player = -1
        self.passed = [False] * 4
        self.winners = []
        self.history = [] # For state encoding
        self.strategic_passes = [0] * 4 # Track strategic passes per player
        self.last_trick_winner = -1
        self.use_shaping = use_shaping
        return self.get_obs(self.current_player)

    def find_start_player(self):
        for i, hand in enumerate(self.hands):
            for card in hand:
                if card.rank == Rank.THREE and card.suit == Suit.SPADES:
                    return i
        return 0

    def get_obs(self, player_idx):
        # [my_cards(52), played_cards(52), opponent_counts(3), last_hand_type(8), last_hand_high(52)]
        obs = [0] * (52 + 52 + 3 + 8 + 52)
        # My cards
        for c in self.hands[player_idx]:
            obs[c.to_id()] = 1
        # Played cards (from history)
        for h in self.history:
            for c in h.cards:
                obs[52 + c.to_id()] = 1
        # Opponent counts
        offset = 104
        j = 0
        for i in range(4):
            if i != player_idx:
                obs[offset + j] = len(self.hands[i]) / 13.0
                j += 1
        # Last hand
        if self.last_hand:
            obs[107 + int(self.last_hand.type)] = 1
            obs[115 + self.last_hand.high_card.to_id()] = 1
        return obs

    def encode_move(self, move_cards):
        # [played_cards(52), hand_type(8), high_card(52), length(1)]
        # Total: 52 + 8 + 52 + 1 = 113
        vec = [0] * 113
        if not move_cards: # Pass
            return vec
            
        h = validate_hand(move_cards)
        for c in move_cards:
            vec[c.to_id()] = 1
        vec[52 + int(h.type)] = 1
        if h.high_card:
            vec[60 + h.high_card.to_id()] = 1
        vec[112] = len(move_cards) / 13.0
        return vec

    def get_legal_moves(self, player_idx):
        hand = self.hands[player_idx]
        moves = []
        
        if self.last_hand is not None:
            moves.append([])

        is_first_move = len(self.history) == 0
        
        # Group by rank once
        by_rank = {}
        for card in hand:
            if card.rank not in by_rank: by_rank[card.rank] = []
            by_rank[card.rank].append(card)
        
        # Helper to check 3 of Spades
        def check_3s(c):
            if not is_first_move: return True
            return any(card.rank == Rank.THREE and card.suit == Suit.SPADES for card in c)

        # Singles
        if self.last_hand is None or self.last_hand.type == HandType.SINGLE:
            for card in hand:
                c = [card]
                if not check_3s(c): continue
                h = validate_hand(c)
                if h.beats(self.last_hand): moves.append(c)
        
        # Pairs
        if self.last_hand is None or self.last_hand.type == HandType.PAIR:
            for r, cs in by_rank.items():
                if len(cs) >= 2:
                    # Tiên Lên logic: usually just need the highest pair of this rank to beat last_hand
                    # But for full coverage, we take the best two
                    c = cs[-2:]
                    if not check_3s(c): continue
                    h = validate_hand(c)
                    if h.beats(self.last_hand): moves.append(c)

        # Triples
        if self.last_hand is None or self.last_hand.type == HandType.TRIPLE:
            for r, cs in by_rank.items():
                if len(cs) >= 3:
                    c = cs[-3:]
                    if not check_3s(c): continue
                    h = validate_hand(c)
                    if h.beats(self.last_hand): moves.append(c)

        # Straights
        if self.last_hand is None or self.last_hand.type == HandType.STRAIGHT:
            ranks = sorted([r for r in by_rank.keys() if r != Rank.TWO])
            target_len = len(self.last_hand.cards) if self.last_hand else 0
            
            for i in range(len(ranks)):
                for length in (range(3, len(ranks) - i + 1) if target_len == 0 else [target_len]):
                    if i + length > len(ranks): break
                    
                    is_consecutive = True
                    for l in range(length - 1):
                        if ranks[i+l+1] != ranks[i+l] + 1:
                            is_consecutive = False
                            break
                    if not is_consecutive: break
                    
                    # Optimization: just take the highest suit for each rank in the straight
                    c = []
                    for l in range(length):
                        r = ranks[i+l]
                        chosen = by_rank[r][-1]
                        if is_first_move and r == Rank.THREE:
                            ts = next((card for card in by_rank[r] if card.suit == Suit.SPADES), None)
                            if ts: chosen = ts
                        c.append(chosen)
                    
                    if not check_3s(c): continue
                    h = validate_hand(c)
                    if h.beats(self.last_hand): moves.append(c)

        # Special Patterns (Fours and Consecutive Pairs)
        pair_ranks = sorted([r for r, cs in by_rank.items() if len(cs) >= 2 and r != Rank.TWO])
        
        # 4 of a Kind
        can_play_four = self.last_hand is None or self.last_hand.type == HandType.FOUR_OF_A_KIND or \
                        (self.last_hand.type == HandType.SINGLE and self.last_hand.high_card.rank == Rank.TWO) or \
                        (self.last_hand.type == HandType.PAIR and self.last_hand.high_card.rank == Rank.TWO) or \
                        (self.last_hand.type == HandType.THREE_PAIRS_STRAIGHT)
        
        if can_play_four:
            for r, cs in by_rank.items():
                if len(cs) == 4:
                    if not check_3s(cs): continue
                    h = validate_hand(cs)
                    if h.beats(self.last_hand): moves.append(cs)

        # Consecutive Pairs (3 and 4)
        for num_pairs in [3, 4]:
            target_type = HandType.THREE_PAIRS_STRAIGHT if num_pairs == 3 else HandType.FOUR_PAIRS_STRAIGHT
            can_play_consecutive = self.last_hand is None or self.last_hand.type == target_type or \
                                   (self.last_hand.type == HandType.SINGLE and self.last_hand.high_card.rank == Rank.TWO) or \
                                   (num_pairs == 4 and self.last_hand.type == HandType.PAIR and self.last_hand.high_card.rank == Rank.TWO) or \
                                   (num_pairs == 4 and self.last_hand.type == HandType.FOUR_OF_A_KIND) or \
                                   (num_pairs == 4 and self.last_hand.type == HandType.THREE_PAIRS_STRAIGHT)

            if can_play_consecutive and len(pair_ranks) >= num_pairs:
                for i in range(len(pair_ranks) - num_pairs + 1):
                    if all(pair_ranks[i+l+1] == pair_ranks[i+l] + 1 for l in range(num_pairs - 1)):
                        c = []
                        for l in range(num_pairs):
                            c.extend(by_rank[pair_ranks[i+l]][-2:])
                        if not check_3s(c): continue
                        h = validate_hand(c)
                        if h.beats(self.last_hand): moves.append(c)

        if not moves and self.last_hand is None:
            if is_first_move:
                ts = next((c for c in hand if c.rank == Rank.THREE and c.suit == Suit.SPADES), hand[0])
                moves.append([ts])
            else:
                moves.append([hand[0]])

        return moves

    def get_junk_count(self, player_idx):
        hand = self.hands[player_idx]
        if not hand: return 0
        
        # This is a bit complex to calculate perfectly, but let's use a heuristic:
        # A card is junk if it's not part of any pattern.
        # We can reuse the pattern finding logic but more efficiently.
        
        # 1. Identify pairs/triples/fours
        rank_counts = {}
        for c in hand:
            rank_counts[c.rank] = rank_counts.get(c.rank, 0) + 1
        
        # 2. Identify straights
        ranks_in_hand = sorted(list(set([c.rank for c in hand if c.rank != Rank.TWO])))
        straight_ranks = set()
        if len(ranks_in_hand) >= 3:
            for i in range(len(ranks_in_hand) - 2):
                # Check for straight of length 3
                if ranks_in_hand[i+2] == ranks_in_hand[i] + 2:
                    straight_ranks.add(ranks_in_hand[i])
                    straight_ranks.add(ranks_in_hand[i+1])
                    straight_ranks.add(ranks_in_hand[i+2])
        
        junk_count = 0
        for c in hand:
            is_pattern = False
            if rank_counts[c.rank] >= 2:
                is_pattern = True
            elif c.rank in straight_ranks:
                is_pattern = True
            
            if not is_pattern:
                junk_count += 1
        return junk_count

    def get_expert_move(self, player_idx):
        hand = self.hands[player_idx]
        legal_moves = self.get_legal_moves(player_idx)
        
        if not legal_moves: return []
        
        is_first_move = len(self.history) == 0
        
        # Heuristic quality evaluation
        avg_rank = sum(c.rank for c in hand) / len(hand) if hand else 0
        # Count potential patterns
        rank_counts = {}
        for c in hand: rank_counts[c.rank] = rank_counts.get(c.rank, 0) + 1
        num_patterns = sum(1 for count in rank_counts.values() if count >= 2)
        hand_quality = avg_rank + num_patterns * 2.0
        
        # Opponent monitoring
        active_opponents_hands = [self.hands[i] for i in range(4) if i != player_idx and i not in self.winners]
        min_other_cards = min([len(h) for h in active_opponents_hands]) if active_opponents_hands else 13

        if self.last_hand is None:
            # Starting round
            fours = [m for m in legal_moves if validate_hand(m).type == HandType.FOUR_OF_A_KIND]
            four_pairs = [m for m in legal_moves if validate_hand(m).type == HandType.FOUR_PAIRS_STRAIGHT]
            three_pairs = [m for m in legal_moves if validate_hand(m).type == HandType.THREE_PAIRS_STRAIGHT]
            straights = [m for m in legal_moves if validate_hand(m).type == HandType.STRAIGHT]
            triples = [m for m in legal_moves if len(m) == 3 and validate_hand(m).type == HandType.TRIPLE]
            pairs = [m for m in legal_moves if len(m) == 2 and validate_hand(m).type == HandType.PAIR]
            singles = [m for m in legal_moves if len(m) == 1]

            if is_first_move:
                # Prioritize patterns that contain 3 of Spades
                if four_pairs: return four_pairs[0]
                if three_pairs: return three_pairs[0]
                if straights: return sorted(straights, key=len, reverse=True)[0]
                if triples: return triples[0]
                if pairs: return pairs[0]
                return singles[0] # Must be 3 of Spades due to get_legal_moves

            # Junk management
            junk_in_hand = [c for c in hand if rank_counts[c.rank] == 1]
            low_junk = [c for c in junk_in_hand if c.rank < Rank.TEN]
            
            # WINNING STRATEGY: 2 cards vs 1 card
            if len(hand) == 2 and min_other_cards == 1:
                if pairs: return pairs[0]
                if singles: return sorted(singles, key=lambda m: (m[0].rank, m[0].suit), reverse=True)[0]

            if low_junk:
                # Ensure the chosen junk card is a legal move (it should be if last_hand is None)
                return [low_junk[0]]
            
            if four_pairs: return four_pairs[0]
            if fours: return fours[0]
            if three_pairs: return three_pairs[0]
            if straights: return sorted(straights, key=len, reverse=True)[0]
            if triples: return triples[0]
            if pairs: return pairs[0]
            return singles[0] if singles else []
        else:
            # Responding
            possible_responses = [m for m in legal_moves if m] # filter out pass
            if not possible_responses: return []
            
            # Sort by high card rank/suit
            possible_responses.sort(key=lambda m: (m[-1].rank, m[-1].suit))
            
            # If someone is about to win, play the highest possible card that beats them to hold the turn
            if min_other_cards == 1:
                return possible_responses[-1]

            best_play = possible_responses[0]
            
            # Conservation of high cards
            is_boss = self.is_boss_card(best_play[-1], player_idx)
            if is_boss:
                if hand_quality < 10.0 and len(hand) > 7:
                    return [] # Pass to save boss
                if len(hand) > 10 and len(best_play) == 1:
                    return [] # Too many cards to waste a boss single 2
            
            # Aggression if someone is low (2 cards)
            if min_other_cards == 2:
                return best_play
                
            return best_play

    def is_boss_card(self, card, player_idx):
        # A simplified boss check
        for r in range(card.rank, 16):
            for s in range(1, 5):
                if r == card.rank and s <= card.suit: continue
                c_id = (r - 3) * 4 + (s - 1)
                higher_card = Card.from_id(c_id)
                # If higher card not in our hand and not in history, it might be out there
                if higher_card not in self.hands[player_idx] and not any(higher_card in h.cards for h in self.history):
                    return False
        return True

    def get_hand_value(self, player_idx):
        hand = self.hands[player_idx]
        if not hand: return 0.0
        
        # 1. Base value from card ranks (normalized 0-1)
        # We value high cards more exponentially
        rank_values = [((c.rank - 3) / 12.0) ** 2 for c in hand]
        base_value = sum(rank_values)
        
        # 2. Pattern bonuses
        # We reuse the junk count logic but inverted: cards in patterns are worth more
        junk_count = self.get_junk_count(player_idx)
        pattern_cards_count = len(hand) - junk_count
        pattern_bonus = pattern_cards_count * 0.5
        
        # 3. Size penalty (having many cards is bad)
        size_penalty = len(hand) * 0.1
        
        return base_value + pattern_bonus - size_penalty

    def step(self, action_cards):
        player = self.current_player
        
        # Validation for first move
        if len(self.history) == 0 and action_cards:
             if not any(c.rank == Rank.THREE and c.suit == Suit.SPADES for c in action_cards):
                 print("3 of spades must be played in first hand of game")
                 # We still allow it in the simulator but log it to catch errors in training/experts
        
        if not action_cards: # Pass
            self.passed[player] = True
            # Strategic pass check: if player COULD have played but chose to pass
            if self.last_hand is not None:
                legal = self.get_legal_moves(player)
                if len(legal) > 1: # At least one move other than pass
                    self.strategic_passes[player] += 1
        else:
            h = validate_hand(action_cards)
            self.last_hand = h
            self.last_player = player
            self.history.append(h)
            # Remove cards from hand
            new_hand = [c for c in self.hands[player] if c not in action_cards]
            self.hands[player] = new_hand
            
            if not self.hands[player]:
                if player not in self.winners:
                    self.winners.append(player)

        # Next player
        self.last_trick_winner = -1
        self.current_player = (self.current_player + 1) % 4
        while self.current_player in self.winners or self.passed[self.current_player]:
            if self.current_player == self.last_player or (self.last_player == -1 and len(self.winners) == 3):
                # Round reset
                self.last_trick_winner = self.last_player
                self.last_hand = None
                self.last_player = -1
                self.passed = [False] * 4
                while self.current_player in self.winners:
                    self.current_player = (self.current_player + 1) % 4
                break
            
            # Check if everyone else passed
            active_count = sum(1 for i in range(4) if i not in self.winners and not self.passed[i])
            if active_count <= 1 and self.last_hand is not None:
                 # Reset round
                 self.last_trick_winner = self.last_player
                 self.last_hand = None
                 self.last_player = -1
                 self.passed = [False] * 4
                 while self.current_player in self.winners:
                    self.current_player = (self.current_player + 1) % 4
                 break

            self.current_player = (self.current_player + 1) % 4

        done = len(self.winners) >= 3
        rewards = [0] * 4
        if done:
            # Assign remaining player to 4th place
            if len(self.winners) < 4:
                for i in range(4):
                    if i not in self.winners:
                        self.winners.append(i)
                        break
            
            # Final rewards based on rank [1st, 2nd, 3rd, 4th]
            base_rewards = [50, 20, 0, -70]
            for rank, player_idx in enumerate(self.winners):
                rewards[player_idx] = base_rewards[rank]
                # Extra reward for strategic passes (1st and 2nd place only)
                if self.use_shaping and rank < 2 and self.strategic_passes[player_idx] > 0:
                    rewards[player_idx] += 10 # Nudge for patience (increased with base rewards)
        
        return self.get_obs(self.current_player), rewards, done
