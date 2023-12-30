def ai_action(player, building_piles):
    # Check if hand is empty
    if len(player.hand) == 0:
        return "H"

    # Check if top of stockpile is playable
    if player.stockpile:
        top_stock = player.stockpile[-1]
        for i, pile in enumerate(building_piles):
            if can_build(top_stock, pile):
                return f"BS00{i}"

    # Play from hand
    for i, card in enumerate(player.hand):
        for j, pile in enumerate(building_piles):
            if can_build(card, pile):
                return f"BH0{i}{j}"

    # Discard to the least filled discard pile
    min_pile = min(enumerate(player.discard_piles), key=lambda x: len(x[1]))[0]
    return f"DH00{min_pile}"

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
