import torch
import torch.nn as nn
from protgen.models.mlp import MLP
import csv

WINDOW_SIZE = 3
RESULT_PATH = "results/sequences/predictions_mlp.csv"

device = torch.device("cuda")
model = MLP(6, 6, 3, 23, 1024).to(device)

def make_windows(x):
    return x[:, -WINDOW_SIZE:].float()


trained = torch.load('data/mlp_model.pt', weights_only=False, map_location=torch.device('cuda'))
model.load_state_dict(trained)
model.eval()

def generateProtein(max_len = 128):
    softmax = nn.Softmax(dim=-1)
    with torch.no_grad():
        protein = torch.tensor([[0, 0, 1]]).to(device)
        for i in range(max_len):
            output = model(make_windows(protein))
            output[:, [0, 1]] = float("-inf")

            probabilities = softmax(output)

            greedy = probabilities.argmax(dim=-1)
            sampled = torch.multinomial(probabilities, 1)

            protein = torch.cat([protein, sampled], dim=1)
            if sampled.item() == 2:
                break
   # print(protein)
    return protein

def convertToSequence(protein):
    mapstring = "ACDEFGHIKLMNPQRSTVWY"
    letters = [mapstring[i - 3] for i in protein.flatten().tolist() if i > 2]
    sequence = "".join(letters)
    return sequence

def create_result_file(sequences):
    with open(RESULT_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence"])
        for s in sequences:
            writer.writerow([s])

numberOfProteins = 200
sequences = []
for i in range(numberOfProteins):
    protein = generateProtein(max_len=256)
    sequence = convertToSequence(protein)
    print(sequence)
    sequences.append(sequence)
create_result_file(sequences)



#print(model)

