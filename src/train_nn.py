from src import skipbo_nn
from src.Main import setup_game, play_turn, get_game_state


class SkipBoEnv:
    def __init__(self):
        self.deck = None
        self.players = None
        self.building_piles = None
        self.current_player = 0

    def reset(self):
        deck, players, building_piles = setup_game([("Simon", "AI"), ("AI_Player", "AI")])
        self.deck = deck
        self.players = players
        self.building_piles = building_piles
        self.current_player = 0
        return get_game_state(0, self.players, self.building_piles)

    def step(self, action):
        try:
            deck, players, building_piles = play_turn(self.current_player, self.players, self.deck, self.building_piles, action)
            self.deck = deck
            self.players = players
            self.building_piles = building_piles
            game_over = any(not player.stockpile for player in players)
            # Normal reward calculation
            initial_stockpile = len(self.players[self.current_player].stockpile)
            new_stockpile = len(self.players[(self.current_player + 1) % len(self.players)].stockpile)
            reward = initial_stockpile - new_stockpile
        except Exception as e:
            # Handle exception (e.g., illegal move)
            print(f"An error occurred: {e}")
            game_over = True
            reward = -10  # Assign a negative reward for illegal moves or errors

        self.current_player = (self.current_player + 1) % len(self.players)
        nxt_state = get_game_state(self.current_player, self.players, self.building_piles)
        return nxt_state, reward, game_over


env = SkipBoEnv()

for episode in range(2):
    state = env.reset()
    done = False
    while not done:
        action_code = skipbo_nn.predict_action(state)
        next_state, reward, done = env.step(action_code)
        state = next_state
