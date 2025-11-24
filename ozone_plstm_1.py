import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import argparse
import torch.nn.functional as F
import os
from plstm_cell import PLSTM

def to_float(v):
    if v == "?":
        return 0
    else:
        return float(v)

def load_trace():
    all_x = []
    all_y = []

    with open("data/ozone/eighthr.data", "r") as f:
        miss = 0
        total = 0
        while True:
            line = f.readline()
            if not line:
                break
            line = line[:-1]
            parts = line.split(',')

            total += 1
            for i in range(1, len(parts)-1):
                if parts[i] == "?":
                    miss += 1
                    break

            if len(parts) != 74:
                break
            label = int(float(parts[-1]))
            feats = [to_float(parts[i]) for i in range(1, len(parts)-1)]

            all_x.append(np.array(feats))
            all_y.append(label)
    print("Missing features in {} out of {} samples ({:0.2f})".format(miss, total, 100*miss/total))
    print("Read {} lines".format(len(all_x)))
    all_x = np.stack(all_x, axis=0)
    all_y = np.array(all_y)

    print("Imbalance: {:0.2f}%".format(100*np.mean(all_y)))
    all_x -= np.mean(all_x)
    all_x /= np.std(all_x)

    return all_x, all_y

def cut_in_sequences(x, y, seq_len, inc=1):
    sequences_x = []
    sequences_y = []

    for s in range(0, x.shape[0] - seq_len, inc):
        start = s
        end = start + seq_len
        sequences_x.append(x[start:end])
        sequences_y.append(y[start:end])

    return np.stack(sequences_x, axis=1), np.stack(sequences_y, axis=1)

class OzoneData:
    def __init__(self, seq_len=32, subset_percent=1.0):
        x, y = load_trace()
        # Subset selection based on percentage
        total_samples = x.shape[0]
        subset_size = int(subset_percent * total_samples)
        indices = np.random.permutation(total_samples)[:subset_size]
        x = x[indices]
        y = y[indices]
        print(f"Using {subset_size} samples ({subset_percent*100:.1f}% of original dataset)")

        train_x, train_y = cut_in_sequences(x, y, seq_len, inc=4)

        self.train_x = np.stack(train_x, axis=1)
        self.train_y = np.stack(train_y, axis=1)

        total_seqs = self.train_x.shape[1]
        print("Total number of training sequences: {}".format(total_seqs))
        permutation = np.random.RandomState(23489).permutation(total_seqs)
        valid_size = int(0.1 * total_seqs)
        test_size = int(0.15 * total_seqs)

        self.valid_x = self.train_x[:, permutation[:valid_size]]
        self.valid_y = self.train_y[:, permutation[:valid_size]]
        self.test_x = self.train_x[:, permutation[valid_size:valid_size+test_size]]
        self.test_y = self.train_y[:, permutation[valid_size:valid_size+test_size]]
        self.train_x = self.train_x[:, permutation[valid_size+test_size:]]
        self.train_y = self.train_y[:, permutation[valid_size+test_size:]]

    def iterate_train(self, batch_size=16):
        total_seqs = self.train_x.shape[1]
        permutation = np.random.permutation(total_seqs)
        total_batches = total_seqs // batch_size

        for i in range(total_batches):
            start = i * batch_size
            end = start + batch_size
            batch_x = self.train_x[:, permutation[start:end]]
            batch_y = self.train_y[:, permutation[start:end]]
            yield (batch_x, batch_y)

def manual_cce_loss(logits, targets, weights):
    log_probs = F.log_softmax(logits, dim=-1)

    log_probs_true = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    weight_mask = weights[targets]
    weighted_loss = -weight_mask * log_probs_true

    return weighted_loss.mean()

class OzonePLSTMModel(nn.Module):
    def __init__(self, input_size=72, model_size=32):
        super(OzonePLSTMModel, self).__init__()
        self.model_size = model_size
        self.plstm = PLSTM(input_size, model_size)
        self.dense = nn.Linear(model_size, 2)

    def forward(self, x, ts):
        batch_size, seq_len, _ = x.size()
        hidden_seq, _ = self.plstm(x, ts)
        logits = self.dense(hidden_seq)  # (batch, seq_len, 2)
        return logits

class OzoneModel:
    def __init__(self, model_size=32, learning_rate=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = OzonePLSTMModel(model_size=model_size).to(self.device)
        self.weights = torch.tensor([0.1, 1.6], dtype=torch.float32).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.model_size = model_size

        self.result_file = os.path.join("results", "ozone", f"plstm_{model_size}.csv")
        if not os.path.exists("results/ozone"):
            os.makedirs("results/ozone")
        if not os.path.isfile(self.result_file):
            with open(self.result_file, "w") as f:
                f.write("best epoch,train loss,train acc,valid loss,valid acc,test loss,test acc,test rmse,test mse,test mae,test cce,precision,recall,f1\n")

        self.checkpoint_path = os.path.join("torch_sessions", "ozone", "plstm")
        if not os.path.exists("torch_sessions/ozone"):
            os.makedirs("torch_sessions/ozone")

    def save(self):
        torch.save(self.model.state_dict(), self.checkpoint_path)

    def restore(self):
        self.model.load_state_dict(torch.load(self.checkpoint_path))

    def compute_metrics(self, logits, targets):
        # Classification metrics
        _, preds = torch.max(logits, dim=2)
        correct = (preds == targets).float()
        accuracy = correct.sum() / correct.numel()

        # True positives, false positives, false negatives
        tp = ((preds == 1) & (targets == 1)).float().sum()
        fp = ((preds == 1) & (targets == 0)).float().sum()
        fn = ((preds == 0) & (targets == 1)).float().sum()
        prec = tp / (tp + fp + 1e-5)
        recall = tp / (tp + fn + 1e-5)
        f1 = 2 * (prec * recall) / (prec + recall + 1e-5)

        # Regression metrics
        probs = torch.softmax(logits, dim=2)[:, :, 1]
        targets_binary = targets.float()

        # RMSE, MSE, MAE
        mse = torch.mean((probs - targets_binary) ** 2)
        rmse = torch.sqrt(mse)
        mae = torch.mean(torch.abs(probs - targets_binary))

        return accuracy, f1, rmse, mse, mae, prec, recall

    def fit(self, ozone_data, epochs, verbose=True, log_period=50):
        best_valid_acc = 0
        best_valid_stats = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

        for e in range(epochs):
            self.model.train()
            losses = []
            accs = []
            for batch_x, batch_y in ozone_data.iterate_train(batch_size=16):
                batch_x = torch.tensor(batch_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                batch_y = torch.tensor(batch_y, dtype=torch.long).permute(1, 0).to(self.device)
                # Create time steps (assuming normalized time from 0 to 1 over sequence)
                ts = torch.linspace(0, 1, batch_x.size(1)).repeat(batch_x.size(0), 1).to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x, ts)
                loss = manual_cce_loss(logits, batch_y, self.weights)
                loss.backward()
                self.optimizer.step()

                acc, _, _, _, _, _, _ = self.compute_metrics(logits, batch_y)
                losses.append(loss.item())
                accs.append(acc.item())

            if verbose and e % log_period == 0:
                self.model.eval()
                with torch.no_grad():
                    valid_x = torch.tensor(ozone_data.valid_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    valid_y = torch.tensor(ozone_data.valid_y, dtype=torch.long).permute(1, 0).to(self.device)
                    ts_valid = torch.linspace(0, 1, valid_x.size(1)).repeat(valid_x.size(0), 1).to(self.device)
                    valid_logits = self.model(valid_x, ts_valid)
                    valid_loss = manual_cce_loss(valid_logits, valid_y, self.weights).item()
                    valid_acc, valid_f1, valid_rmse, valid_mse, valid_mae, valid_prec, valid_recall = self.compute_metrics(valid_logits, valid_y)

                    test_x = torch.tensor(ozone_data.test_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    test_y = torch.tensor(ozone_data.test_y, dtype=torch.long).permute(1, 0).to(self.device)
                    ts_test = torch.linspace(0, 1, test_x.size(1)).repeat(test_x.size(0), 1).to(self.device)
                    test_logits = self.model(test_x, ts_test)
                    test_loss = manual_cce_loss(test_logits, test_y, self.weights).item()
                    test_acc, test_f1, test_rmse, test_mse, test_mae, test_prec, test_recall = self.compute_metrics(test_logits, test_y)

                    print("Epoch {:03d}, train loss: {:0.2f}, train acc: {:0.2f}, valid loss: {:0.2f}, valid acc: {:0.2f}, test loss: {:0.2f}, test acc: {:0.2f}, test rmse: {:0.2f}, test mse: {:0.2f}, test mae: {:0.2f}, test prec: {:0.2f}, test recall: {:0.2f}, test f1: {:0.2f}".format(
                        e, np.mean(losses), np.mean(accs), valid_loss, valid_acc, test_loss, test_acc,
                        test_rmse, test_mse, test_mae, test_prec, test_recall, test_f1))

                    if valid_acc > best_valid_acc and e > 0:
                        best_valid_acc = valid_acc
                        best_valid_stats = (
                            e, np.mean(losses), np.mean(accs),
                            valid_loss, valid_acc, test_loss, test_acc,
                            test_rmse, test_mse, test_mae, test_loss, test_prec, test_recall, test_f1
                        )
                        self.save()

            if e > 0 and not np.isfinite(np.mean(losses)):
                break

        self.restore()
        best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_acc, test_rmse, test_mse, test_mae, test_cce, test_prec, test_recall, test_f1 = best_valid_stats
        print("Best epoch {:03d}, train loss: {:0.2f}, train acc: {:0.2f}, valid loss: {:0.2f}, valid acc: {:0.2f}, test loss: {:0.2f}, test acc: {:0.2f}, test rmse: {:0.2f}, test mse: {:0.2f}, test mae: {:0.2f}, test cce: {:0.2f}, test prec: {:0.2f}, test recall: {:0.2f}, test f1: {:0.2f}".format(
            best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_acc,
            test_rmse, test_mse, test_mae, test_cce, test_prec, test_recall, test_f1))

        with open(self.result_file, "a") as f:
            f.write("{:08d},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f}\n".format(
                best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_acc,
                test_rmse, test_mse, test_mae, test_cce, test_prec, test_recall, test_f1))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', default=32, type=int)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--log', default=1, type=int)
    parser.add_argument('--subset_percent', default=1.0, type=float, help="Percentage of dataset to use (0.0 to 1.0)")
    args = parser.parse_args()

    ozone_data = OzoneData(seq_len=32, subset_percent=args.subset_percent)
    model = OzoneModel(model_size=args.size)
    model.fit(ozone_data, epochs=args.epochs, log_period=args.log)
