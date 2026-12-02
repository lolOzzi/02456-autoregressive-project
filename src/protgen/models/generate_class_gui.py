import torch
import torch.nn as nn
from protgen.models.transformer import Transformer
import csv

RESULT_PATH = "results/sequences/predictions_guided"

device = torch.device("cuda")
predictor = Transformer(src_vocab_size=23, tgt_vocab_size=23, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1).to(device)
pred_trained = torch.load('data/trans_model.pt', weights_only=False)
predictor.load_state_dict(pred_trained)
predictor.eval()

classifier = Transformer(src_vocab_size=23, tgt_vocab_size=3, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1).to(device)
class_trained = torch.load('data/trans_classifier_model.pt', map_location=device)
classifier.load_state_dict(class_trained)
classifier.eval()

def generateProtein(max_len = 128, l=1, family=1):
    softmax = nn.Softmax(dim=-1)
    with torch.no_grad():
        protein = torch.tensor([[1]]).to(device)
        for i in range(max_len):
            pred_output = predictor(protein).to(device)

            '''
            class_probabilities = torch.ones(23).to(device)
            for j in range(23):
                j_tensor = torch.tensor([[j]]).to(device)
                classifier_output = classifier(torch.cat([protein, j_tensor], dim=1))
                classifier_logits = classifier_output[:, -1, :]
                classifier_probabilities = softmax(classifier_logits)
                family_probability = classifier_probabilities[0, 1]
                class_probabilities[j] = family_probability #.item()
            '''
            cands = torch.stack([ # supposedly theese are equivalent
                torch.cat([protein[0], torch.tensor([j], device=device)])
                for j in range(23)
            ])                                                                    # [23, L+1]
            # then one forward pass for all of them
            class_probabilities = classifier(cands)[:, -1, :].softmax(-1)[:, family]   # [23]

            logits = pred_output[:, -1, :]
            probabilities = softmax(logits)

            output = torch.log(probabilities) + l*torch.log(class_probabilities)
            output_probabilities = softmax(output)

            greedy = output.argmax(dim=-1)
            sampled = torch.multinomial(output_probabilities, 1)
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

lambdas = [0.1, 0.25, 0.5, 0.75]
families = [0, 1, 2]
for k in lambdas:
    for family in families:
        proteins = []
        for i in range(numberOfProteins):
            protein = generateProtein(family=family, l=k, max_len=255)
            sequence = convertToSequence(protein)
            print(sequence)
            proteins.append(sequence)
        create_result_file(proteins, "_family_" + str(family) + "_lambda_" + str(k))