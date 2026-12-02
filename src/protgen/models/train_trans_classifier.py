import torch
import torch.nn as nn
from protgen.models.transformer import Transformer
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader

device = torch.device("cuda")
num_epochs = 25

pred_trained = torch.load('data/trans_model.pt', weights_only=False)
model = Transformer(src_vocab_size=23, tgt_vocab_size=23, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1).to(device)
model.load_state_dict(pred_trained)
for name, param in model.named_parameters():
    param.requires_grad = False
old_fc = model.fc
num_classes = 3
model.fc = nn.Linear(old_fc.in_features, num_classes).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)

train_data = ProteinDataset('data/train.csv')
val_data = ProteinDataset("data/val.csv")

train_loader = DataLoader(train_data, batch_size=32, shuffle=True) 
val_loader = DataLoader(val_data, batch_size=32, shuffle=True)

def make_y_tensor(y, length):
    return y[:, None].expand(-1, length)

for epoch in range(num_epochs):
    #For each epoch
    model.train()
    train_correct, train_num = 0, 0
    for index, (x, x_shifted, y, length) in enumerate(train_loader):
        data, target = x.to(device), y.to(device)

        optimizer.zero_grad()
        class_output = model(data)

        output_reshaped = class_output.reshape(-1, 3)
        y_reshaped = make_y_tensor(target, x.size(1)).reshape(-1)

        loss = criterion(output_reshaped, y_reshaped)
        loss.backward()
        optimizer.step()

        predictions = output_reshaped.argmax(1)
        train_num += len(y_reshaped)
        train_correct += (predictions == y_reshaped).sum().item()

    model.eval()
    val_correct, val_total, val_loss_sum, val_batches = 0, 0, 0.0, 0
    with torch.no_grad():
        for x, x_shifted, y, length in val_loader:
            data, target = x.to(device), y.to(device)
            output = model(data)

            output_reshaped = output.reshape(-1, 3)
            y_reshaped = make_y_tensor(target, x.size(1)).reshape(-1)

            val_loss_sum += criterion(output_reshaped, y_reshaped).item()
            val_batches += 1

            predictions = output_reshaped.argmax(1)
            val_total += len(y_reshaped)
            val_correct += (predictions == y_reshaped).sum().item()

    val_acc = 100 * val_correct / val_total
    print(f"epoch {epoch} | train loss {train_correct / train_num:.4f} " f"| val loss {val_loss_sum / val_batches:.4f} | val acc {val_acc:.2f}%")

torch.save(model.state_dict(), "trans_classifier_model.pt")