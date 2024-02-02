import random

from src import skipbo_ai, skipbo_nn


class Card:
    def __init__(self, value):
        self.value = value  # 1-12 for regular cards, 0 for Skip-Bo cards

    def is_skipbo(self):
        return self.value == 0

    def __str__(self):
        return "S" if self.is_skipbo() else str(self.value)


class Deck:
    def __init__(self):
        # Initialize with a full deck of cards
        self.cards = [Card(value) for value in range(1, 13)] * 8 + [Card(0)] * 18
        random.shuffle(self.cards)

    def draw(self):
        if not self.cards:
            raise Exception("The deck is out of cards!")
        return self.cards.pop()

    def add_cards(self, cards):
        # Add multiple cards to the bottom of the deck
        self.cards = cards + self.cards


class Player:
    def __init__(self, name, player_type="Human"):
        self.name = name
        self.stockpile = []
        self.hand = []
        self.discard_piles = [[] for _ in range(4)]
        self.player_type = player_type

    def draw_hand(self, deck):
        while len(self.hand) < 5:
            self.hand.append(deck.draw())

    def discard(self, card_to_discard, to_pile_index):
        if card_to_discard in self.hand:
            self.discard_piles[to_pile_index].append(card_to_discard)
            self.hand.remove(card_to_discard)
            return True
        return False


def setup_game(players_info):
    deck = Deck()
    players = [Player(name, player_type) for name, player_type in players_info]

    # Initialize building piles
    building_piles = [[] for _ in range(4)]

    # Deal stockpiles (30 cards each player)
    for player in players:
        player.stockpile = [deck.draw() for _ in range(30)]

    return deck, players, building_piles


def setup_game_with_more_legal_moves(players_info):
    deck = Deck()
    players = [Player(name, player_type) for name, player_type in players_info]

    # Initialize building piles with legal sequential order, ranging from empty to full (11 cards)
    building_piles = []
    for _ in range(4):
        pile_height = random.randint(0, 11)  # Pile height can now be from 0 (empty) to 11
        if pile_height == 0:
            pile = []  # An empty pile
        else:
            pile = [Card(1)]  # Start with a '1' card
            for i in range(1, pile_height):
                next_card_value = (pile[-1].value % 12) + 1
                # Randomly decide if the next card should be a Skip-Bo card
                if random.choice([True, False]):
                    pile.append(Card(0))  # Append a Skip-Bo card
                else:
                    pile.append(Card(next_card_value))  # Sequentially add the next card

        building_piles.append(pile)

    # Deal stockpiles (30 cards each player)
    for player in players:
        player.stockpile = [deck.draw() for _ in range(30)]

    # Populate each player's hand ensuring there is a legal move
    for player in players:
        while len(player.hand) < 5:
            card = deck.draw()
            # Check if the card can be played on any building pile
            if any(can_build(card, pile) for pile in building_piles):
                player.hand.append(card)
            else:
                # If the card cannot be played, put it at the bottom of the deck
                deck.add_cards([card])

    return deck, players, building_piles


def build(card, building_piles):
    for pile in building_piles:
        if not pile and (card.value == 1 or card.is_skipbo()):
            # Start a new pile with a '1' or Skip-Bo card
            pile.append(card)
            return True
        elif pile:
            if card.is_skipbo() or card.value == len(pile) + 1:
                # Play a Skip-Bo card or the next sequential card
                pile.append(card)
                return True
    return False


def get_game_state(current_player_index, players, building_piles):
    state = {
        "players": [],
        "building_piles": []
    }

    # Process each building pile to get the top card
    for pile in building_piles:
        if pile:
            top_card = pile[-1]
            # If the top card is a Skip-Bo card, use the pile's size as its value
            if top_card.is_skipbo():
                state["building_piles"].append(len(pile))
            else:
                state["building_piles"].append(top_card.value)
        else:
            # If the pile is empty, append None
            state["building_piles"].append(None)

    # Reorder players so that the current player is always first
    ordered_players = players[current_player_index:] + players[:current_player_index]

    # Add the state of each player
    for player in ordered_players:
        player_state = {
            "stockpile_top": player.stockpile[-1].value if player.stockpile else None,
            "stockpile_size": len(player.stockpile),
            "discard_piles": [pile[-1].value if pile else None for pile in player.discard_piles],
            "hand": [card.value for card in player.hand] if player == ordered_players[0] else None,
            "is_current_player": player == ordered_players[0]
        }
        state["players"].append(player_state)

    return state


def play_turn(current_player_index, players, deck, building_piles, action_input):
    player = players[current_player_index]
    player.draw_hand(deck)

    training_mode = False
    if action_input:
        training_mode = True
    else:
        log_state(building_piles, player)

    while True:
        if not action_input:
            if player.player_type == "AI":
                action_input = skipbo_ai.ai_action(player, building_piles)
            elif player.player_type == "NN":
                game_state = get_game_state(current_player_index, players, building_piles)
                action_input = skipbo_nn.predict_action(game_state)[0]
            elif player.player_type == "Human":
                action_input = input("Enter your action (e.g., 'BS002' to build from stock to pile 2): ").strip().upper()
            else:
                raise Exception("The deck is out of cards!")

        if parse_and_execute_action(action_input, player, deck, building_piles): # This method returns True if turn is over
            return deck, players, building_piles, True
        else:
            if training_mode:
                return deck, players, building_piles, False
            else:
                action_input = None
                log_state(building_piles, player)


def parse_and_execute_action(action_input, player, deck, building_piles):
    if action_input == "H":
        if len(player.hand) == 0:
            player.draw_hand(deck)
        else:
            print("Must have empty hand")
        return False  # Turn does not end after drawing
    elif len(action_input) >= 5:
        action_type, from_pile, pile_index, card_index, to_pile_index = action_input[0], action_input[1], int(action_input[2]), int(action_input[3]), int(action_input[4])
        # Execute the corresponding action
        return execute_action(action_type, from_pile, pile_index, card_index, to_pile_index, player, building_piles, deck)
    else:
        print("Invalid input format. Please try again.")
        return False


def execute_action(action_type, from_pile, pile_index, card_index, to_pile_index, player, building_piles, deck):
    if action_type == 'B':  # Build
        card_to_play = None
        if from_pile == 'H':  # Hand
            if 0 <= card_index < len(player.hand):
                card_to_play = player.hand[card_index]
            else:
                print("Invalid card index in hand.")
                return False
        elif from_pile == 'D':  # Discard
            if 0 <= pile_index < len(player.discard_piles) and player.discard_piles[pile_index]:
                card_to_play = player.discard_piles[pile_index][-1]
            else:
                print("Invalid discard pile index or empty discard pile.")
                return False
        elif from_pile == 'S':  # Stockpile
            if player.stockpile:
                card_to_play = player.stockpile[-1]
            else:
                print("Stockpile is empty.")
                return False

        if card_to_play and can_build(card_to_play, building_piles[to_pile_index]):
            building_piles[to_pile_index].append(card_to_play)
            # Remove the card from its original location
            if from_pile == 'H':
                player.hand.pop(card_index)
            elif from_pile == 'D':
                player.discard_piles[pile_index].pop()
            elif from_pile == 'S':
                player.stockpile.pop()
            print(f"{player.name} built {card_to_play} from {from_pile} pile to building pile {to_pile_index+1}")
        else:
            print(f"Cannot build {card_to_play} on building pile {to_pile_index+1}.")
            return False

    elif action_type == 'D':  # Discard
        if 0 <= card_index < len(player.hand):
            if player.discard(player.hand[card_index], to_pile_index):
                print(f"{player.name} discarded a card")
                return True
            else:
                print("Error in discarding the card. Check game state.")
        else:
            print("Invalid card index in hand for discarding.")
            return False

    attempt_shuffle_full_pile(building_piles, deck)

    # Check for win after build or discard action
    if not player.stockpile:
        print(f"{player.name} has won the game!")
        return True  # End the game if the player has won

    return False


def can_build(card, building_pile):
    if not building_pile and (card.value == 1 or card.is_skipbo()):
        # Start a new pile with a '1' or Skip-Bo card
        return True
    elif building_pile:
        top_card_value = len(building_pile)  # Use the length of the pile as the top card value
        if card.is_skipbo() or card.value == top_card_value + 1:
            # Play a Skip-Bo card or the next sequential card
            return True
    return False


def log_state(building_piles, player):
    # Display game state at the start of the turn
    print(f"\n{player.name}'s turn:")
    # Display building piles
    print("Building Piles:")
    for i, pile in enumerate(building_piles, start=1):
        pile_representation = ' '.join(str(card) for card in pile) or 'Empty'
        print(f"  Pile {i}: {pile_representation}")
    # Display player's hand
    print(f"Hand: {' '.join(str(card) for card in player.hand)}")
    # Display top card of stockpile
    print(f"Top card of {len(player.stockpile)} stockpile: {player.stockpile[-1] if player.stockpile else 'None'}")
    for i, discard_pile in enumerate(player.discard_piles, start=1):
        discard_pile_representation = ' '.join(str(card) for card in discard_pile) or 'Empty'
        print(f"Discard Pile {i}: {discard_pile_representation}")


def attempt_shuffle_full_pile(building_piles, deck):
    for pile in building_piles:
        if len(pile) == 12:
            random.shuffle(pile)
            deck.add_cards(pile)
            pile.clear()
            print(f"A completed pile was shuffled back into the deck.")


def is_game_over(players):
    return any(not player.stockpile for player in players)


def play_game(players_info):
    deck, players, building_piles = setup_game(players_info)

    turn_count = 0
    while not is_game_over(players):
        current_player_index = turn_count % len(players)

        # Play current player's turn with detailed logging
        play_turn(current_player_index, players, deck, building_piles, None)

        turn_count += 1


#play_game([("Simon", "Human"), ("AI_Player", "NN")])
