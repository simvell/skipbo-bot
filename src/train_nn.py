from collections import deque
import random
import os

import numpy as np

from src import skipbo_nn
from src.Main import setup_game, play_turn, get_game_state
from tensorflow.keras.models import load_model

MAX_TOKENS = 220


class SkipBoEnv:
    def __init__(self):
        self.deck = None
        self.players = None
        self.building_piles = None
        self.current_player = 0

    def reset(self):
        deck, players, building_piles = setup_game([("AI_Player1", "NN"), ("AI_Player2", "NN")])
        self.deck = deck
        self.players = players
        self.building_piles = building_piles
        self.current_player = 0
        return get_game_state(0, self.players, self.building_piles)

    def step(self, action):
        try:
            initial_current_player = self.players[self.current_player]

            initial_stockpile = len(initial_current_player.stockpile)
            initial_building_piles = [len(pile) for pile in self.building_piles]
            initial_player_hand = initial_current_player.hand

            deck, players, building_piles, turn_over = play_turn(self.current_player, self.players, self.deck, self.building_piles, action)
            self.deck = deck
            self.players = players
            self.building_piles = building_piles
            game_over = any(not player.stockpile for player in players)

            new_current_player = self.players[self.current_player]
            new_stockpile = len(new_current_player.stockpile)
            new_building_piles = [len(pile) for pile in self.building_piles]
            new_player_hand = new_current_player.hand

            total_discard_size = sum(len(pile) for pile in new_current_player.discard_piles)
            penalty = total_discard_size - 6 if total_discard_size > 6 else 0

            stagnant = -1 if new_player_hand is initial_player_hand else 0

            pile_size_change = sum(
                (new - initial if initial <= new else 1)
                for initial, new in zip(initial_building_piles, new_building_piles)
            )

            if turn_over:
                self.current_player = (self.current_player + 1) % len(self.players)

            reward = -penalty + stagnant + 5 * (initial_stockpile - new_stockpile) + pile_size_change + game_over * 100
        except Exception as e:
            # Handle exception (e.g., illegal move)
            print(f"An error occurred: {e}")
            game_over = True
            reward = -10  # Assign a negative reward for illegal moves or errors

        nxt_state = get_game_state(self.current_player, self.players, self.building_piles)
        return nxt_state, reward, game_over


save_path = '../models/model0'
os.makedirs(os.path.dirname(save_path), exist_ok=True)
env = SkipBoEnv()
try:
    model = load_model(save_path)
except Exception as e:
    print(f"Error loading model: {e}")
    print("Creating a new model...")
    model = skipbo_nn.create_model(embedding_size=50, max_tokens=220)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
BATCH_SIZE = 32  # Adjust as needed
replay_buffer = deque(maxlen=10000)

total_rewards = []

for episode in range(100):
    state = env.reset()
    done = False
    total_reward = 0
    while not done:
        action_code = skipbo_nn.predict_action(state, model, MAX_TOKENS)
        next_state, reward, done = env.step(action_code)
        total_reward += reward
        replay_buffer.append((state, action_code, reward, next_state, done))

        if len(replay_buffer) >= BATCH_SIZE:
            batch = random.sample(replay_buffer, BATCH_SIZE)
            skipbo_nn.update_model(batch, 0.01, model=model)

        state = next_state

    total_rewards.append(total_reward)
    print(f"Episode: {episode}, Total Reward: {total_reward}")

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

