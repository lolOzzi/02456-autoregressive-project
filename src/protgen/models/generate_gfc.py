import torch
import torch.nn as nn
from protgen.models.transformer import TransformerWithLabel
import csv

RESULT_PATH = "results/sequences/predictions_gfc.csv"

device = torch.device("cuda")
model = TransformerWithLabel(src_vocab_size=23, tgt_vocab_size=23, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1, labelNum=4).to(device)

trained = torch.load('data/trans_cfg_model.pt', weights_only=False, map_location=torch.device('cuda'))
model.load_state_dict(trained)
model.eval()

def generateProtein(max_len = 128, fam=1):
    softmax = nn.Softmax(dim=-1)
    with torch.no_grad():
        protein = torch.tensor([[1]]).to(device)
        fam_tensor = torch.tensor([[fam]]).to(device)
        for i in range(max_len):
            output = model(protein, fam_tensor)
            logits = output[:, -1, :]
            logits = logits[:, -1, :]
            probabilities = softmax(logits)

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


numberOfProteins = 70

for j in range(3):
    sequences = []
    for i in range(numberOfProteins):
        protein = generateProtein(max_len=256, fam=j)
        sequence = convertToSequence(protein)
        sequences.append(sequence)
create_result_file(sequences)
print("yo")


#print(model)

