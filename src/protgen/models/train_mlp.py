import torch
import torch.nn as nn
from protgen.models.mlp import MLP 
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader

device = torch.device("cuda")
criterion = nn.CrossEntropyLoss(ignore_index=-1)

train_data = ProteinDataset('data/train.csv')
val_data = ProteinDataset("data/val.csv")

train_loader = DataLoader(train_data, batch_size=32, shuffle=True) 
val_loader = DataLoader(val_data, batch_size=32, shuffle=True) 

WINDOW_SIZE = 3

def make_windows(x, x_shifted):
    x_small_sequences = x.unfold(1, WINDOW_SIZE, 1).float()
    tgt = x_shifted[:, WINDOW_SIZE - 1:]

    inputs  = x_small_sequences.reshape(-1, WINDOW_SIZE).float() # (N, 3)
    targets = tgt.reshape(-1).long()               # (N,)
    return inputs, targets


def train_model(model: MLP, optimizer: torch.optim.Adam, num_epochs=50):
    bestvalidation_acc = 0
    for epoch in range(num_epochs):
        train_correct, train_num = 0, 0
        for index, (x, x_shifted, y, length) in enumerate(train_loader):
            data, target = x.to(device), x_shifted.to(device)
            x_small_sequences, tgt = make_windows(data, target)
            
            optimizer.zero_grad()
            output = model(x_small_sequences)

            loss = criterion(output, tgt)
            loss.backward()
            optimizer.step()
            
            predicted = output.argmax(1)
            train_correct += (tgt==predicted).sum().cpu().item()
            
            valid = tgt != -1
            train_num += valid.sum().item()

        val_correct, val_num = 0, 0
        with torch.no_grad():
            for index, (x, x_shifted, y, length) in enumerate(val_loader):
                data = x.to(device)
                target = x_shifted.to(device)

                x_small_sequences, tgt = make_windows(data, target)
                
                output = model(x_small_sequences)
                predicted = output.argmax(1)
                
                val_correct += (tgt==predicted).sum().item()
                valid = tgt != -1
                val_num += valid.sum().item()

        train_acc = train_correct/train_num
        val_acc = val_correct/val_num

        if val_acc > bestvalidation_acc:
            bestvalidation_acc = val_acc

        print("Accuracy train: {train:.1f}%\t val: {val:.1f}%".format(val=100*val_acc, train=100*train_acc))

    print("best", bestvalidation_acc)
    return bestvalidation_acc

num_hidden_layers_arr = [4, 6, 8, 10, 12]
accs = []

for num_hidden_layers in num_hidden_layers_arr:
    half = num_hidden_layers // 2
    start_size = 16 * (2 ** half)
    print(start_size)
    model = MLP(half, half, WINDOW_SIZE, 23, start_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_model_acc = train_model(model, optimizer, 100)
    accs.append(best_model_acc)

print("Done")
print(accs)