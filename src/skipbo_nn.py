import random

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense, Dropout
from tensorflow.keras.regularizers import l2


def create_model(embedding_size, max_tokens, num_actions=61):
    model = Sequential([
        Embedding(input_dim=max_tokens, output_dim=embedding_size, input_length=18),
        Flatten(),
        Dense(1024, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.3),
        Dense(512, activation='relu', kernel_regularizer=l2(0.01)),
        Dropout(0.3),
        Dense(256, activation='relu'),
        Dense(num_actions, activation='softmax')
    ])
    return model


def tokenize_game_state(game_state, max_hand_size=5, max_discard_piles=4):
    tokens = []
    # Define placeholder tokens
    no_card_token = token_map('no_card')
    end_hand_token = token_map('end_hand')

    # Add tokens for building piles
    for top_card in game_state["building_piles"]:
        tokens.append(token_map(top_card if top_card is not None else 'no_card'))

    # Add tokens for each player's state
    for player in game_state["players"]:
        # Process player's hand
        hand_tokens = [token_map(card) for card in player["hand"]] if player["hand"] is not None else []
        # Pad the hand to the max size and add end token
        hand_tokens += [no_card_token] * (max_hand_size - len(hand_tokens))
        hand_tokens.append(end_hand_token)
        tokens.extend(hand_tokens)

        # Process stockpile
        tokens.append(token_map(player["stockpile_top"] if player["stockpile_top"] is not None else 'no_card'))
        tokens.append(token_map(player["stockpile_size"]))

        # Process discard piles
        discard_pile_tokens = []
        for top_card in player["discard_piles"]:
            discard_pile_tokens.append(token_map(top_card if top_card is not None else 'no_card'))

        # Pad the discard piles to ensure there are always max_discard_piles represented
        while len(discard_pile_tokens) < max_discard_piles:
            discard_pile_tokens.append(no_card_token)
        tokens.extend(discard_pile_tokens)

        # Add token indicating whether this is the current player
        tokens.append(token_map('is_current_player'))
        tokens.append(token_map(1 if player["is_current_player"] else 0))

    return tokens


def token_map(item):
    # Check if the item is a card value (integer)
    if isinstance(item, int):
        return item  # Use the card value as the token

    token_dict = {
        'stockpile_top': 41,
        'stockpile_size': 42,
        'end_pile': 43,
        'end_hand': 44,
        'end_discard_pile': 45,
        'is_current_player': 46,
        'no_card': 47
    }
    return token_dict.get(item, 48)


def pad_tokens(tokens, max_length):
    return tokens + [0] * (max_length - len(tokens))


def load_default_model():
    return tf.keras.models.load_model('../models/model0')


def predict_action(game_state, model=None, max_tokens=18):
    if model is None:
        model = load_default_model() # This should be made more efficient

    if random.random() < 0.99:  # With probability epsilon, choose a random action
        return False, random.choice(list(index_to_action.values()))

    tokens = tokenize_game_state(game_state)
    processed_state = pad_tokens(tokens, max_tokens)
    predictions = model.predict(np.array([processed_state]))  # Ensure correct input shape
    action_index = np.argmax(predictions, axis=1)[0]
    action = index_to_action.get(action_index, 'default_action')
    print("predicted", action)

    return True, action


def update_model(batch, gamma=0.97, model=None):
    if model is None:
        model = load_default_model()

    # Unpack the batch of experiences
    states, actions, rewards, next_states, dones = zip(*batch)

    # Convert to numpy arrays for processing
    states = np.array([pad_tokens(tokenize_game_state(state), 18) for state in states])
    next_states = np.array([pad_tokens(tokenize_game_state(state), 18) for state in next_states])
    actions = np.array(actions)
    action_indices = [action_to_index[action] for action in actions]
    rewards = np.array(rewards)
    dones = np.array(dones)

    # Predict Q-values for the next states
    q_values_next = model.predict(next_states)

    # Calculate the target Q-values: reward + gamma * max(Q(next_state)) for non-terminal states
    q_targets = rewards + gamma * np.max(q_values_next, axis=1) * (1 - dones)

    # Update the model
    with tf.GradientTape() as tape:
        # Predict Q-values for the original states
        q_values = model(states)

        # One-hot encode the actions to use as a mask
        actions_one_hot = tf.keras.utils.to_categorical(action_indices, num_classes=model.output_shape[-1])

        # Apply the mask to get the Q-values for the taken actions
        q_action = tf.reduce_sum(q_values * actions_one_hot, axis=1)

        # Calculate loss between target Q-values and the Q-values of taken actions
        loss = tf.keras.losses.mean_squared_error(q_targets, q_action)
        print('Loss', loss)

    # Calculate and apply gradients
    gradients = tape.gradient(loss, model.trainable_variables)
    model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))


index_to_action = {0: 'H'}

index = 1
for code in ['DH', 'BH', 'BD', 'BS']:
    if code in ['DH', 'BH']:  # For 'DH' and 'BH', iterate both X and Y
        for x in range(5):  # X ranges from 0 to 4
            for y in range(4):  # Y ranges from 0 to 3
                action_code = f"{code}0{x}{y}"
                index_to_action[index] = action_code
                index += 1
    elif code == 'BD':  # For 'BD', iterate both X and Y
        for x in range(4):  # X ranges from 0 to 4
            for y in range(4):  # Y ranges from 0 to 3
                action_code = f"{code}{x}0{y}"
                index_to_action[index] = action_code
                index += 1
    else:  # For 'BS', only iterate Y once
        for y in range(4):  # Y ranges from 0 to 3
            action_code = f"{code}00{y}"
            index_to_action[index] = action_code
            index += 1

action_to_index = {v: k for k, v in index_to_action.items()}
