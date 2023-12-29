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
    def __init__(self, name):
        self.name = name
        self.stockpile = []
        self.hand = []
        self.discard_piles = [[] for _ in range(4)]

    def draw_hand(self, deck):
        while len(self.hand) < 5:
            self.hand.append(deck.draw())

def draw_action(player, deck):
    if len(player.hand) < 5:
        player.draw_hand(deck)
        return True
    return False

def build_from_hand(player, building_piles):
    for card in player.hand[:]:  # Iterate over a copy of the hand
        if play_card_to_building_pile(card, building_piles):
            player.hand.remove(card)
            return True
    return False

def build_from_discard(player, building_piles):
    for discard_pile in player.discard_piles:
        if discard_pile:  # Check if the discard pile is not empty
            top_card = discard_pile[-1]
            if play_card_to_building_pile(top_card, building_piles):
                discard_pile.pop()  # Remove the card from the discard pile
                print(f"{player.name} built {top_card} from discard pile to building pile")
                return True  # Return true if a card is successfully played
    return False  # Return false if no card could be played

def build_from_stock(player, building_piles):
    if player.stockpile and play_card_to_building_pile(player.stockpile[-1], building_piles):
        print(f"{player.name} played {player.stockpile[-1]} from stockpile to building pile")
        player.stockpile.pop()
        return True
    return False

def discard_action(player, card_to_discard):
    if card_to_discard in player.hand:
        player.discard_piles[0].append(card_to_discard)  # Assuming discard to the first pile
        player.hand.remove(card_to_discard)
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

def play_card_to_building_pile(card, building_piles):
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

def play_turn(player, deck, building_piles, turn):
    log_state(building_piles, deck, player, turn)

    action_taken = True
    while action_taken:
        action_taken = False

        # Draw action if hand is empty
        if len(player.hand) == 0 and draw_action(player, deck):
            action_taken = True

        # Try to play the top card of the stockpile
        if build_from_stock(player, building_piles):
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

    # End turn by discarding a card (placeholder: discard the first card)
    if player.hand:  # Ensure there is a card to discard
        if discard_action(player, player.hand[0]):
            print(f"{player.name} discarded a card")


def log_state(building_piles, deck, player, turn):
    # Display game state at the start of the turn
    print(f"\n{player.name}'s turn {turn}:")
    # Display building piles
    print("Building Piles:")
    for i, pile in enumerate(building_piles, start=1):
        pile_representation = ' '.join(str(card) for card in pile) or 'Empty'
        print(f"  Pile {i}: {pile_representation}")
    # Display player's hand
    draw_action(player, deck)
    print(f"Hand after drawing: {' '.join(str(card) for card in player.hand)}")
    # Display top card of stockpile
    print(f"Top card of stockpile: {player.stockpile[-1] if player.stockpile else 'None'}")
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
        play_turn(current_player, deck, building_piles, turn_count + 1)

        # Check win condition
        if not current_player.stockpile:
            print(f"\n{current_player.name} wins the game!")
            break

        turn_count += 1

play_game(["Simon", "Johanna"])

