import torch
import torch.nn as nn
from protgen.models.transformer import Transformer, TransformerWithLabel
from protgen.data import ProteinDataset
from torch.utils.data import DataLoader

NULL_LABEL = 3
device = torch.device("cuda")

class TrainingResult():
    def __init__(self, epoch_num, model_weights, validation_loss, validation_accuracy):
        self.epoch_num = epoch_num
        self.best_model_weights = model_weights
        self.validation_loss = validation_loss
        self.validation_accuracy = validation_accuracy

        self.num_layers = 0
        self.d_model = 0
        self.lr = 0

criterion = nn.CrossEntropyLoss(ignore_index=-1)

train_data = ProteinDataset('data/train.csv')
val_data = ProteinDataset("data/val.csv")
train_loader = DataLoader(train_data, batch_size=32, shuffle=True, pin_memory=True) 
val_loader = DataLoader(val_data, batch_size=32, shuffle=True, pin_memory=True)

def train_model(num_epochs: int, model: TransformerWithLabel, optimizer: torch.optim.Adam) -> TrainingResult:
    best_model_result = TrainingResult(None, None, float("inf"), 0)
    for epoch in range(num_epochs):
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

        val_loss = val_loss_sum / val_batches
        val_acc = 100 * val_correct / val_total
        if val_loss < best_model_result.validation_loss:
            best_model_result = TrainingResult(epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, val_loss, val_acc)

        print(f"epoch {epoch} | train loss {train_correct / train_num:.4f} " f"| val loss {val_loss:.4f} | val acc {val_acc:.2f}%")
    return best_model_result

def to_dict(r):
    return {
        "epoch_num": r.epoch_num,
        "best_model_weights": {k: v.cpu() for k, v in r.best_model_weights.items()},
        "validation_loss": r.validation_loss,
        "validation_accuracy": r.validation_accuracy,
        "num_layers": r.num_layers,
        "d_model": r.d_model,
        "lr": r.lr,
    }

def from_dict(d):
    r = TrainingResult(d["epoch_num"], d["best_model_weights"], d["validation_loss"], d["validation_accuracy"])
    r.num_layers, r.d_model, r.lr = d["num_layers"], d["d_model"], d["lr"]
    return r

def find_best_model() -> tuple[TrainingResult, list]:
    num_epochs = 100
    d_models = [128, 256, 512, 1024]
    num_layers = [4, 6, 8, 10, 12]

    results = []
    best_model = TrainingResult(None, None, float("inf"), 0)

    data = torch.load("temp_results.pt")
    if data is not None:
        results = [from_dict(d) for d in data]
        for res in results:
            if res.validation_loss < best_model.validation_loss:
                best_model = res

    print(len(results))
    print(best_model.validation_accuracy)

    for d_model in d_models:
        dff = 4 * d_model
        num_heads = d_model // 64
        for num_layer in num_layers:

            alreadyRun = False
            for res in results:
                if res.num_layers == num_layer and res.d_model == d_model:
                    alreadyRun = True

            if alreadyRun:
                continue
            
            model = TransformerWithLabel(src_vocab_size=23, tgt_vocab_size=23, d_model=d_model, num_heads=num_heads, num_layers=num_layer, d_ff=dff, max_seq_length=256, dropout=0.1, labelNum=4).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            res = train_model(num_epochs, model, optimizer)
            res.num_layers = num_layer
            res.d_model = d_model
            res.lr = 1e-3

            results.append(res)
            if res.validation_loss < best_model.validation_loss:
                best_model = res

            del model, optimizer; torch.cuda.empty_cache()
            torch.save(best_model.best_model_weights, "temp_trans_cfg_model.pt")
            torch.save([to_dict(r) for r in results], "temp_results.pt")

    lrs = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    d_model = best_model.d_model
    num_layer = best_model.num_layers
    dff = 4 * d_model
    num_heads = d_model // 64
    print("yo")

    for lr in lrs:
        model = TransformerWithLabel(src_vocab_size=23, tgt_vocab_size=23, d_model=d_model, num_heads=num_heads, num_layers=num_layer, d_ff=dff, max_seq_length=256, dropout=0.1, labelNum=4).to(device)
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        alreadyRun = False
        for res in results:
            if res.num_layers == num_layer and res.d_model == d_model and res.lr == lr:
                alreadyRun = True

        if alreadyRun:
            continue
        
        res = train_model(num_epochs, model, optimizer)

        res.num_layers = num_layer
        res.d_model = d_model
        res.lr = lr
        results.append(res)
        if res.validation_loss < best_model.validation_loss:
            best_model = res

        del model, optimizer; torch.cuda.empty_cache()
        torch.save(best_model.best_model_weights, "temp_trans_cfg_model.pt")
        torch.save([to_dict(r) for r in results], "temp_results.pt")

    return best_model, results

if __name__ == "__main__":
    bestmodel, results = find_best_model()
    torch.save(bestmodel.best_model_weights, "trans_cfg_model.pt")
    torch.save([to_dict(r) for r in results], "results.pt")

    data = torch.load("results.pt")
    results = [from_dict(d) for d in data]
    for res in results:
        print(res.epoch_num, res.d_model, res.num_layers, res.lr, res.validation_accuracy)