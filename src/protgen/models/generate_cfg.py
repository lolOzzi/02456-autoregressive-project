import torch
import torch.nn as nn
from protgen.models.transformer import TransformerWithLabel
import csv
NULL_LABEL = 3

RESULT_PATH = "results/sequences/predictions_cfg"

device = torch.device("cuda")
model = TransformerWithLabel(src_vocab_size=23, tgt_vocab_size=23, d_model=128, num_heads=2, num_layers=10, d_ff=512, max_seq_length=256, dropout=0.1, labelNum=4).to(device)

trained = torch.load('data/trans_cfg_model.pt', weights_only=False, map_location=torch.device('cuda'))
model.load_state_dict(trained)
model.eval()

def generateProtein(max_len = 128, fam=1, w=4.5):
    softmax = nn.Softmax(dim=-1)
    with torch.no_grad():
        protein = torch.tensor([[1]]).to(device)
        fam_tensor = torch.tensor([[fam]]).to(device)
        null_tensor = torch.tensor([[NULL_LABEL]]).to(device)
        for i in range(max_len):
            fam_output = model(protein, fam_tensor)
            null_output = model(protein, null_tensor)

            fam_logits = fam_output[:, -1, :]
            fam_logits = fam_logits[:, -1, :]
            fam_probabilities = torch.log_softmax(fam_logits, dim=-1)

            null_logits = null_output[:, -1, :]
            null_logits = null_logits[:, -1, :]
            null_probabilities = torch.log_softmax(null_logits, dim=-1)

            final_probabilities = (1 + w) * fam_probabilities - w * null_probabilities
            final_probabilities = torch.softmax(final_probabilities, dim=-1)

            sampled = torch.multinomial(final_probabilities, 1)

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

def create_result_file(sequences, pathpad, extention = ".csv"):
    with open(RESULT_PATH + pathpad + extention, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sequence"])
        for s in sequences:
            writer.writerow([s])


numberOfProteins = 200
families = [0, 1, 2]
lambdas = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5]

if __name__ == "__main__":
    for family in families:
        for l in lambdas:
            sequences = []
            for i in range(numberOfProteins):
                protein = generateProtein(max_len=256, fam=family, w=l)
                sequence = convertToSequence(protein)
                print(sequence)
                sequences.append(sequence)
            create_result_file(sequences, "_family_" + str(family) + "_lambda_" + str(l))
    print("yo")