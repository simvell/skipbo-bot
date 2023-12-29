import random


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


def draw_action(player, deck):
    if len(player.hand) < 5:
        player.draw_hand(deck)
        return True
    return False


def build_from_hand(player, building_piles):
    for card in player.hand[:]:  # Iterate over a copy of the hand
        if build(card, building_piles):
            player.hand.remove(card)
            return True
    return False


def build_from_discard(player, building_piles):
    for discard_pile in player.discard_piles:
        if discard_pile:  # Check if the discard pile is not empty
            top_card = discard_pile[-1]
            if build(top_card, building_piles):
                discard_pile.pop()  # Remove the card from the discard pile
                print(f"{player.name} built {top_card} from discard pile to building pile")
                return True  # Return true if a card is successfully played
    return False  # Return false if no card could be played


def build_from_stock(player, building_piles):
    if player.stockpile and build(player.stockpile[-1], building_piles):
        print(f"{player.name} played {player.stockpile[-1]} from stockpile to building pile")
        player.stockpile.pop()
        return True
    return False


def shuffle_pile_back_into_deck(pile, deck):
    random.shuffle(pile)
    deck.add_cards(pile)
    pile.clear()


def setup_game(player_names):
    deck = Deck()
    players = [Player(name) for name in player_names]

    # Initialize building piles
    building_piles = [[] for _ in range(4)]

    # Deal stockpiles (30 cards each player)
    for player in players:
        player.stockpile = [deck.draw() for _ in range(30)]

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


def play_ai_turn(player, deck, building_piles):
    log_state(building_piles, player)

    action_taken = True
    while action_taken:
        action_taken = False

        # Draw action if hand is empty
        if len(player.hand) == 0:
            player.draw_hand(deck)
            action_taken = True

        # Try to play the top card of the stockpile
        if build_from_stock(player, building_piles):
            if not player.stockpile:
                print(f"\n{player.name} wins the game!")
                return
            attempt_shuffle_full_pile(building_piles, deck)
            action_taken = True

        # Try to play from hand
        if build_from_hand(player, building_piles):
            attempt_shuffle_full_pile(building_piles, deck)
            print(f"{player.name} built from hand")
            action_taken = True

        # Try to play from discard pile
        if build_from_discard(player, building_piles):
            attempt_shuffle_full_pile(building_piles, deck)
            print(f"{player.name} built from discard pile")
            action_taken = True

    if player.hand:  # Ensure there is a card to discard
        if player.discard(player.hand[0], 0):
            print(f"{player.name} discarded a card")


def play_turn(player, deck, building_piles):
    player.draw_hand(deck)
    log_state(building_piles, player)

    if player.player_type == "AI":
        # Existing AI logic
        ...
    else:
        # Human player logic
        while True:
            action_input = input("Enter your action (e.g., 'BS002' to build from stock to pile 2): ").strip().upper()
            if parse_and_execute_action(action_input, player, deck, building_piles):
                break
            else:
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
    if check_for_win(player):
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


def check_for_win(player):
    return not player.stockpile  # Player wins if stockpile is empty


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
            shuffle_pile_back_into_deck(pile, deck)
            print(f"A completed pile was shuffled back into the deck.")


def is_game_over(players):
    return any(not player.stockpile for player in players)


def play_game(player_names):
    deck, players, building_piles = setup_game(player_names)

    turn_count = 0
    while not is_game_over(players):
        current_player = players[turn_count % len(players)]

        # Play current player's turn with detailed logging
        play_turn(current_player, deck, building_piles)

        turn_count += 1

play_game(["Simon", "Johanna"])

