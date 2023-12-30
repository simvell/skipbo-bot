from collections import deque
import random
import os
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
            initial_stockpile = len(self.players[self.current_player].stockpile)
            initial_building_piles = sum(len(pile) for pile in self.building_piles)
            deck, players, building_piles = play_turn(self.current_player, self.players, self.deck, self.building_piles, action)
            self.deck = deck
            self.players = players
            self.building_piles = building_piles
            game_over = any(not player.stockpile for player in players)
            new_stockpile = len(self.players[(self.current_player + 1) % len(self.players)].stockpile)
            new_building_piles = sum(len(pile) for pile in self.building_piles)
            reward = 5 * (initial_stockpile - new_stockpile) + initial_building_piles - new_building_piles + game_over * 100
            print(initial_stockpile, new_stockpile)
        except Exception as e:
            # Handle exception (e.g., illegal move)
            print(f"An error occurred: {e}")
            game_over = True
            reward = -10  # Assign a negative reward for illegal moves or errors

        self.current_player = (self.current_player + 1) % len(self.players)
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

for episode in range(100):
    print("Episode", episode)
    state = env.reset()
    done = False
    while not done:
        action_code = skipbo_nn.predict_action(state, model, MAX_TOKENS)
        print(action_code)
        next_state, reward, done = env.step(action_code)
        # Store experience
        replay_buffer.append((state, action_code, reward, next_state, done))

        # Check if buffer is ready for a batch update
        if len(replay_buffer) >= BATCH_SIZE:
            # Sample a batch of experiences from the buffer
            batch = random.sample(replay_buffer, BATCH_SIZE)
            # Update the model
            skipbo_nn.update_model(batch, 0.01, model=model)

        state = next_state

model.save(save_path)

