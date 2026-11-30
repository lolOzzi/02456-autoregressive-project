import torch
import torch.nn as nn
from protgen.models.transformer import Transformer

device = torch.device("cuda")
predictor = Transformer(src_vocab_size=23, tgt_vocab_size=23, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1).to(device)
pred_trained = torch.load('data/trans_model.pt', weights_only=False, map_location=torch.device('cuda'))
predictor.load_state_dict(pred_trained)
predictor.eval()

classifier = Transformer(src_vocab_size=23, tgt_vocab_size=3, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1).to(device)
for name, param in classifier.named_parameters():
    param.requires_grad = False
old_fc = classifier.fc
num_classes = 3
classifier.fc = nn.Linear(old_fc.in_features, num_classes).to(device)
class_trained = torch.load('data/trans_classifier_model.pt', weights_only=False, map_location=torch.device('cuda'))
classifier.load_state_dict(class_trained)
classifier.eval()




def generateProtein(max_len = 128, y=0, l=1):
    softmax = nn.Softmax(dim=-1)
    with torch.no_grad():
        protein = torch.tensor([[1]]).to(device)
        for i in range(max_len):
            pred_output = predictor(protein)
            class_probs = torch.Tensor(23).to(device)

            for j in range(23):
                j_tensor = torch.tensor([j]).to(device)
                classifier_output = classifier(torch.cat([protein, j_tensor], dim=1))
                classifier_logits = output[:, -1, :]
                classifier_probabilities = softmax(logits)
                print(classifier_probabilities)
                class_probs[j] = classifier_probabilities[y]

            print(class_probs)
            logits = output[:, -1, :]
            predictor_probabilities = softmax(logits)
            output = torch.log(predictor_probabilities) + l*torch.log(class_probs)


            
            sampled = torch.multinomial(probabilities, 1)

            #print(probabilities, probabilities.sum())
            #print(greedy, sampled)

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

numberOfProteins = 20
for i in range(numberOfProteins):
    protein = generateProtein()
    sequence = convertToSequence(protein)
    print(sequence)



#print(model)

