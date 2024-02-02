from collections import deque
import random
import os

import numpy as np

from src import skipbo_nn
from src.Main import setup_game, setup_game_with_more_legal_moves, play_turn, get_game_state
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers.legacy import Adam

MAX_TOKENS = 50


class SkipBoEnv:
    def __init__(self):
        self.deck = None
        self.players = None
        self.building_piles = None
        self.current_player = 0

    def reset(self):
        deck, players, building_piles = setup_game([("AI_Player1", "NN")])
        self.deck = deck
        self.players = players
        self.building_piles = building_piles
        self.current_player = 0
        return get_game_state(0, self.players, self.building_piles)

    def reset_to_more_legal_moves(self):
        deck, players, building_piles = setup_game_with_more_legal_moves([("AI_Player1", "NN")])
        self.deck = deck
        self.players = players
        self.building_piles = building_piles
        self.current_player = 0
        return get_game_state(0, self.players, self.building_piles)

    def step(self, action):
        is_turn_over = False
        try:
            initial_current_player = self.players[self.current_player]

            initial_stockpile = len(initial_current_player.stockpile)
            initial_building_piles = [len(pile) for pile in self.building_piles]
            initial_player_hand = tuple(initial_current_player.hand)

            deck, players, building_piles, turn_over = play_turn(self.current_player, self.players, self.deck, self.building_piles, action)
            self.deck = deck
            self.players = players
            self.building_piles = building_piles
            game_over = any(not player.stockpile for player in players)

            new_current_player = self.players[self.current_player]
            new_stockpile = len(new_current_player.stockpile)
            new_building_piles = [len(pile) for pile in self.building_piles]
            new_player_hand = tuple(new_current_player.hand)

            stagnant = -5 if new_player_hand == initial_player_hand else 0

            pile_size_change = sum(
                (new - initial if initial <= new else 1)
                for initial, new in zip(initial_building_piles, new_building_piles)
            )

            if turn_over:
                is_turn_over = True
                self.current_player = (self.current_player + 1) % len(self.players)

            reward = stagnant + 24 * (initial_stockpile - new_stockpile) + 24 * pile_size_change + game_over * 100
        except Exception as e:
            # Handle exception (e.g., illegal move)
            print(f"An error occurred: {e}")
            game_over = True
            reward = -10  # Assign a negative reward for illegal moves or errors

        nxt_state = get_game_state(self.current_player, self.players, self.building_piles)
        return nxt_state, reward, game_over, is_turn_over


save_path = '../models/model0'
os.makedirs(os.path.dirname(save_path), exist_ok=True)
env = SkipBoEnv()
try:
    model = load_model(save_path)
except Exception as e:
    print(f"Error loading model: {e}")
    print("Creating a new model...")
    model = skipbo_nn.create_model(embedding_size=16, max_tokens=50)
model.compile(optimizer=Adam(learning_rate=0.0000000001, clipvalue=0.5), loss='categorical_crossentropy', metrics=['accuracy'])
BATCH_SIZE = 1000
replay_buffer = deque(maxlen=5000)

total_rewards = []
total_action_frequencies = {}  # Dictionary to hold total action frequencies across all episodes

for episode in range(60):
    state = env.reset_to_more_legal_moves()
    done = False
    total_reward = 0
    episode_action_frequencies = {}  # Dictionary to track action frequencies for the current episode
    step_counter = 0  # Initialize step counter

    while not done:
        genuine, action_code = skipbo_nn.predict_action(state, model)

        if genuine:
            episode_action_frequencies[action_code] = episode_action_frequencies.get(action_code, 0) + 1
            total_action_frequencies[action_code] = total_action_frequencies.get(action_code, 0) + 1

        next_state, reward, done, turn_over = env.step(action_code)
        total_reward += reward
        replay_buffer.append((state, action_code, reward, next_state, done))

        # Increment the step counter
        step_counter += 1

        # Update the model every 10 steps
        if len(replay_buffer) >= BATCH_SIZE and step_counter % 10 == 0:
            batch = random.sample(replay_buffer, BATCH_SIZE)
            skipbo_nn.update_model(batch, model=model)

        if turn_over:
            state = env.reset_to_more_legal_moves()
        else:
            state = next_state

    total_rewards.append(total_reward)
    print(f"Episode: {episode}, Total Reward: {total_reward}, Stockpiles: {state['players'][0]['stockpile_size']}")
    print(f"Action Frequencies: {episode_action_frequencies}")

# After training, print the total action frequencies
print("Total Action Frequencies:", total_action_frequencies)


# Perform linear regression to determine the trend
episodes = np.arange(len(total_rewards))
slope, intercept = np.polyfit(episodes, total_rewards, 1)
print(f"Trend Slope: {slope}")

# Determine if the trend is positive, negative, or neutral
if slope > 0:
    print("Trend is Positive: Improvement over episodes")
elif slope < 0:
    print("Trend is Negative: Decline over episodes")
else:
    print("No significant trend")

model.save(save_path)

