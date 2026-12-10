from pathlib import Path
import json
import numpy as np
import onnx
from onnx import numpy_helper
import torch
import torch.nn as nn
import torch.optim as optim

NUM_STATES = 7 # Onehot encoding for the 7 states of the FSM
NUM_PHASES = 4 # Onehot encoding for the 4 attack stages (startup, active, cooldown, not attacking)
INPUT_DIM = 2 + NUM_STATES + NUM_PHASES # 2 is for the coords x, y

def one_hot(idx, size) -> list[float]:
    list = [0.0]*size
    list[idx] = 1
    return list 

def build_obs(entry: dict) -> list[float]:
    dx, dy = entry["distance"][0], entry["distance"][1]
    opp_state = entry.get("opp_state", 0)
    opp_phase = entry.get("opp_attack_phase", 0)
    return [float(dx), float(dy)] + one_hot(opp_state, NUM_STATES) + one_hot(opp_phase, NUM_PHASES)

# Defining the class of the bot's brain
class BotBrain(nn.Module):

    # The initialiser
    def __init__(self):

        super(BotBrain, self).__init__() # Inherits stuf from the parent module nn.Module

        # Layers of the neural network
        self.fc1 = nn.Linear(INPUT_DIM, 64) # Starts with the two inputs x and y coordinates
        self.relu = nn.ReLU() 
        self.fc2 = nn.Linear(64,64)

        # Final layer of the neural network
        self.out_move = nn.Linear(64,3) # 0, 1 or 2 for moving left right or not at all
        self.out_jump = nn.Linear(64,1) # 0 or 1 for jumping
        self.out_attack  = nn.Linear(64,1) # 0 or 1 for attacking
        self.out_dash = nn.Linear(64,1) # 0 or 1 for dashing
        self.out_block = nn.Linear(64,1) # 0 or 1 for blocking

    # Gives the predictions when the model is called
    def forward(self, x):

        # The coordinates pass through the neural network layers
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))

        # The predictions are returned
        return (
            self.out_move(x),
            torch.sigmoid(self.out_jump(x)),
            self.out_attack(x),
            torch.sigmoid(self.out_dash(x)),
            torch.sigmoid(self.out_block(x))
        )

def load_onnx_weights(new_model: BotBrain, path: Path) -> BotBrain:
    model = onnx.load(str(path)) # loading the model
    weights_biases = new_model.state_dict() # loading the labels of the weights and biases

    # this loads the actual numbers in weights_biases
    for init in model.graph.initializer:
        if init.name in weights_biases:
            arr = numpy_helper.to_array(init).astype(np.float32)
            tensor = torch.from_numpy(arr)
            if tensor.shape == weights_biases[init.name].shape:
                weights_biases[init.name] = tensor

    new_model.load_state_dict(weights_biases) # loading the existing weights in the new model so its not trained from scratch
    return new_model

def make_tensors(data: list[dict]):

    inputs = [] # x, y coordinates, state and attack stage
    move_raw = [] # Left, right or not moving
    jump_raw = [] # Jumping or not
    attack_raw = [] # Attacking or not
    dash_raw = [] # Dashing or not
    block_raw = [] # Blocking or not

    # Putting the training data into the arrays
    for entry in data:
        obs = build_obs(entry)
        inputs.append(obs)
        move_raw.append(entry["actions"][0])
        dash_raw.append(entry["actions"][1])
        jump_raw.append(entry["actions"][2])
        attack_raw.append(entry["actions"][3])
        block_raw.append(entry["actions"][4])

        # mirroring the data so the bot acts the same for each direction the player comes from
        mirror_obs = list(obs)
        mirror_obs[0] = -obs[0]

        mirror_move = entry["actions"][0]

        if entry["actions"][0] == 1:
            mirror_move = 2
        elif entry["actions"][0] == 2:
            mirror_move = 1

        inputs.append(mirror_obs)
        move_raw.append(mirror_move)
        dash_raw.append(entry["actions"][1])
        jump_raw.append(entry["actions"][2])
        attack_raw.append(entry["actions"][3])
        block_raw.append(entry["actions"][4])

    # Putting them in a format readable for torch
    X = torch.tensor(inputs, dtype = torch.float32)
    move = torch.tensor(move_raw, dtype = torch.long)
    jump = torch.tensor(jump_raw, dtype = torch.float32)
    attack = torch.tensor(attack_raw, dtype = torch.float32)
    dash = torch.tensor(dash_raw, dtype = torch.float32)
    block = torch.tensor(block_raw, dtype = torch.float32)

    return X, move, jump, attack, dash, block

def fine_tune(old_path: Path, new_path: Path, data_path: Path):
    model = BotBrain()
    if old_path.exists():
        load_onnx_weights(model, old_path)

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    X, move, jump, attack, dash, block = make_tensors(data)

    crit_ce = nn.CrossEntropyLoss() # Loss function for movement (non binary)
    crit_bce = nn.BCELoss() # Loss function for jump, attack, dash, block (binary)
    optimizer = optim.Adam(model.parameters(), lr=0.001) # the optimiser

    weight_atk = torch.tensor([5.0]) # failing to attack is punished harder
    crit_atk_bce = nn.BCEWithLogitsLoss(pos_weight=weight_atk)

    model.train()

    for epoch in range(30):
        print("Epoch:"+str(epoch))
        optimizer.zero_grad() # wiping the optimiser

        pred_move, pred_jump, pred_attack, pred_dash, pred_block = model(X) # getting the predictions

        # Calculating the loss 
        loss_move = crit_ce(pred_move, move)
        loss_jump = crit_bce(pred_jump.squeeze(), jump)
        loss_attack = crit_atk_bce(pred_attack.squeeze(), attack)    
        loss_dash = crit_bce(pred_dash.squeeze(), dash)
        loss_block = crit_bce(pred_block.squeeze(), block)

        total_loss = loss_move + loss_jump + loss_attack + loss_dash + loss_block # Total loss by adding all the losses

        # Finds the culprit of the loss
        total_loss.backward() 
        optimizer.step() # Updates weights and biases in the neural network

        print(total_loss.item()) 

    model.eval() # Puts the model into evaluation mode

    bot_input = torch.zeros((1, INPUT_DIM), dtype=torch.float32)

    torch.onnx.export(
        model, bot_input, new_path, export_params=True, opset_version=14, do_constant_folding=False, input_names=["obs"],
        output_names=["move", "jump", "attack", "dash", "block"], dynamo=False
    )

    print("Brain saved to: "+ str(new_path))