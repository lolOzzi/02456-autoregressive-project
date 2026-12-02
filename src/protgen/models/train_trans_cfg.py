import torch
import torch.nn as nn
from protgen.models.transformer import Transformer, TransformerWithLabel
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader


NULL_LABEL = 3

device = torch.device("cuda")
num_epochs = 33

model = TransformerWithLabel(src_vocab_size=23, tgt_vocab_size=23, d_model=256, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=256, dropout=0.1, labelNum=4).to(device)

criterion = nn.CrossEntropyLoss(ignore_index=-1)
optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-3)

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
        data, target = x.to(device), x_shifted.to(device)
        label = y.to(device)

        drop  = torch.rand(label.size(0), device=device) < 0.1
        label = label.masked_fill(drop, NULL_LABEL)

        optimizer.zero_grad()
        output = model(data, label)

        loss = criterion(output.reshape(-1, output.size(-1)), target.reshape(-1))

        loss.backward()
        #Update the weights
        optimizer.step()
        
        train_correct += loss.item()
        train_num += 1

    model.eval()
    val_correct, val_total, val_loss_sum, val_batches = 0, 0, 0.0, 0
    with torch.no_grad():
        for x, x_shifted, y, length in val_loader:
            data, target = x.to(device), x_shifted.to(device)
            label = y.to(device)

            output = model(data, label)
            val_loss_sum += criterion(output.reshape(-1, output.size(-1)),
                                      target.reshape(-1)).item()

            val_batches += 1

            pred = output.argmax(dim=-1)                          # (batch, T)
            valid = target != -1                                  # ignore padding
            val_correct += (pred[valid] == target[valid]).sum().item()
            val_total += valid.sum().item()

    val_acc = 100 * val_correct / val_total
    print(f"epoch {epoch} | train loss {train_correct / train_num:.4f} " f"| val loss {val_loss_sum / val_batches:.4f} | val acc {val_acc:.2f}%")

torch.save(model.state_dict(), "trans_cfg_model.pt")