import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
from plstm_cell import PLSTM

def load_trace(filename):
    df = pd.read_csv(filename, header=0)

    str_y = df["Phase"].values
    convert = {"D": 0, "P": 1, "S": 2, "H": 3, "R": 4}
    y = np.empty(str_y.shape[0], dtype=np.int32)
    for i in range(str_y.shape[0]):
        y[i] = convert[str_y[i]]

    x = df.values[:, :-1].astype(np.float32)
    t = np.arange(x.shape[0], dtype=np.float32)  # timestamps

    return x, y, t

def cut_in_sequences(tup, seq_len, interleaved=False):
    x, y, t = tup

    num_sequences = x.shape[0] // seq_len
    sequences = []

    for s in range(num_sequences):
        start = seq_len * s
        end = start + seq_len
        sequences.append((x[start:end], y[start:end], t[start:end]))

        if interleaved and s < num_sequences - 1:
            start += seq_len // 2
            end = start + seq_len
            sequences.append((x[start:end], y[start:end], t[start:end]))

    return sequences

training_files = [
    "a3_va3.csv",
    "b1_va3.csv",
    "b3_va3.csv",
    "c1_va3.csv",
    "c3_va3.csv",
    "a2_va3.csv",
    "a1_va3.csv",
]

class GestureData:
    def __init__(self, seq_len=32):
        train_traces = []
        interleaved_train = True
        for f in training_files:
            train_traces.extend(cut_in_sequences(load_trace(os.path.join("data/gesture", f)), seq_len, interleaved=interleaved_train))

        train_x, train_y, train_t = list(zip(*train_traces))

        self.train_x = np.stack(train_x, axis=1)
        self.train_y = np.stack(train_y, axis=1)
        self.train_t = np.stack(train_t, axis=1)

        flat_x = self.train_x.reshape([-1, self.train_x.shape[-1]])
        mean_x = np.mean(flat_x, axis=0)
        std_x = np.std(flat_x, axis=0)
        self.train_x = (self.train_x - mean_x) / std_x

        total_seqs = self.train_x.shape[1]
        print("Total number of training sequences: {}".format(total_seqs))
        permutation = np.random.RandomState(23489).permutation(total_seqs)
        valid_size = int(0.1 * total_seqs)
        test_size = int(0.15 * total_seqs)

        self.valid_x = self.train_x[:, permutation[:valid_size]]
        self.valid_y = self.train_y[:, permutation[:valid_size]]
        self.valid_t = self.train_t[:, permutation[:valid_size]]
        self.test_x = self.train_x[:, permutation[valid_size:valid_size + test_size]]
        self.test_y = self.train_y[:, permutation[valid_size:valid_size + test_size]]
        self.test_t = self.train_t[:, permutation[valid_size:valid_size + test_size]]
        self.train_x = self.train_x[:, permutation[valid_size + test_size:]]
        self.train_y = self.train_y[:, permutation[valid_size + test_size:]]
        self.train_t = self.train_t[:, permutation[valid_size + test_size:]]

    def iterate_train(self, batch_size=16):
        total_seqs = self.train_x.shape[1]
        permutation = np.random.permutation(total_seqs)
        total_batches = total_seqs // batch_size

        for i in range(total_batches):
            start = i * batch_size
            end = start + batch_size
            batch_x = self.train_x[:, permutation[start:end]]
            batch_y = self.train_y[:, permutation[start:end]]
            batch_t = self.train_t[:, permutation[start:end]]
            yield (batch_x, batch_y, batch_t)

class GesturePLSTMModel(nn.Module):
    def __init__(self, input_size=32, model_size=32):
        super(GesturePLSTMModel, self).__init__()
        self.model_size = model_size
        self.plstm = PLSTM(input_size, model_size)
        self.dense = nn.Linear(model_size, 5)  # 5 classes: D, P, S, H, R

    def forward(self, x, ts):
        hidden_seq, _ = self.plstm(x, ts)
        logits = self.dense(hidden_seq)  # (batch, seq_len, 5)
        return logits

def log_cosh_loss(y_pred, y_true):
    x = y_pred - y_true
    return torch.mean(torch.log(torch.cosh(x)))

class GestureModel:
    def __init__(self, model_size=32, learning_rate=0.001, loss_type='huber'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GesturePLSTMModel(model_size=model_size).to(self.device)
        self.loss_type = loss_type
        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'mae':
            self.criterion = nn.L1Loss()
        elif loss_type == 'huber':
            self.criterion = nn.HuberLoss(reduction='mean', delta=1.0)
        elif loss_type == 'log_cosh':
            self.criterion = None  # Use custom log_cosh_loss
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.model_size = model_size

        self.result_file = os.path.join("results", "gesture", f"plstm_{model_size}_{loss_type}.csv")
        if not os.path.exists("results/gesture"):
            os.makedirs("results/gesture")
        if not os.path.isfile(self.result_file):
            with open(self.result_file, "w") as f:
                f.write("best epoch,train loss,train acc,valid loss,valid acc,test loss,test acc\n")

        self.checkpoint_path = os.path.join("torch_sessions", "gesture", f"plstm_{loss_type}")
        if not os.path.exists("torch_sessions/gesture"):
            os.makedirs("torch_sessions/gesture")

    def save(self):
        torch.save(self.model.state_dict(), self.checkpoint_path)

    def restore(self):
        self.model.load_state_dict(torch.load(self.checkpoint_path))

    def compute_metrics(self, logits, targets):
        _, preds = torch.max(logits, dim=2)  # (batch, seq_len)
        correct = (preds == targets).float()
        accuracy = correct.sum() / correct.numel()
        return accuracy

    def fit(self, gesture_data, epochs, verbose=True, log_period=50):
        best_valid_acc = 0
        best_valid_stats = (0, 0, 0, 0, 0, 0, 0)

        for e in range(epochs):
            self.model.train()
            losses = []
            accs = []
            for batch_x, batch_y, batch_t in gesture_data.iterate_train(batch_size=16):
                batch_x = torch.tensor(batch_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                batch_y = torch.tensor(batch_y, dtype=torch.long).permute(1, 0).to(self.device)
                batch_t = torch.tensor(batch_t, dtype=torch.float32).permute(1, 0).to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x, batch_t)  # (batch, seq_len, 5)
                y_onehot = F.one_hot(batch_y, num_classes=5).float()  # (batch, seq_len, 5)
                y_pred_softmax = F.softmax(logits, dim=2)  # (batch, seq_len, 5)
                if self.loss_type == 'log_cosh':
                    loss = log_cosh_loss(y_pred_softmax, y_onehot)
                else:
                    loss = self.criterion(y_pred_softmax, y_onehot)

                loss.backward()
                self.optimizer.step()

                acc = self.compute_metrics(logits, batch_y)
                losses.append(loss.item())
                accs.append(acc.item())

            if verbose and e % log_period == 0:
                self.model.eval()
                with torch.no_grad():
                    valid_x = torch.tensor(gesture_data.valid_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    valid_y = torch.tensor(gesture_data.valid_y, dtype=torch.long).permute(1, 0).to(self.device)
                    valid_t = torch.tensor(gesture_data.valid_t, dtype=torch.float32).permute(1, 0).to(self.device)
                    valid_logits = self.model(valid_x, valid_t)
                    valid_y_onehot = F.one_hot(valid_y, num_classes=5).float()
                    valid_y_pred_softmax = F.softmax(valid_logits, dim=2)
                    if self.loss_type == 'log_cosh':
                        valid_loss = log_cosh_loss(valid_y_pred_softmax, valid_y_onehot).item()
                    else:
                        valid_loss = self.criterion(valid_y_pred_softmax, valid_y_onehot).item()
                    valid_acc = self.compute_metrics(valid_logits, valid_y).item()

                    test_x = torch.tensor(gesture_data.test_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    test_y = torch.tensor(gesture_data.test_y, dtype=torch.long).permute(1, 0).to(self.device)
                    test_t = torch.tensor(gesture_data.test_t, dtype=torch.float32).permute(1, 0).to(self.device)
                    test_logits = self.model(test_x, test_t)
                    test_y_onehot = F.one_hot(test_y, num_classes=5).float()
                    test_y_pred_softmax = F.softmax(test_logits, dim=2)
                    if self.loss_type == 'log_cosh':
                        test_loss = log_cosh_loss(test_y_pred_softmax, test_y_onehot).item()
                    else:
                        test_loss = self.criterion(test_y_pred_softmax, test_y_onehot).item()
                    test_acc = self.compute_metrics(test_logits, test_y).item()

                    print("Epoch {:03d}, train loss: {:0.2f}, train acc: {:0.2f}%, valid loss: {:0.2f}, valid acc: {:0.2f}%, test loss: {:0.2f}, test acc: {:0.2f}%".format(
                        e, np.mean(losses), np.mean(accs)*100, valid_loss, valid_acc*100, test_loss, test_acc*100))

                    if valid_acc > best_valid_acc and e > 0:
                        best_valid_acc = valid_acc
                        best_valid_stats = (
                            e, np.mean(losses), np.mean(accs)*100,
                            valid_loss, valid_acc*100, test_loss, test_acc*100
                        )
                        self.save()

            if e > 0 and not np.isfinite(np.mean(losses)):
                break

        self.restore()
        best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_acc = best_valid_stats
        print("Best epoch {:03d}, train loss: {:0.2f}, train acc: {:0.2f}%, valid loss: {:0.2f}, valid acc: {:0.2f}%, test loss: {:0.2f}, test acc: {:0.2f}%".format(
            best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_acc))

        with open(self.result_file, "a") as f:
            f.write("{:03d},{:0.2f},{:0.2f},{:0.2f},{:0.2f},{:0.2f},{:0.2f}\n".format(
                best_epoch, train_loss, train_acc, valid_loss, valid_acc, test_loss, test_acc))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', default=32, type=int)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--log', default=1, type=int)
    parser.add_argument('--loss', choices=['mse', 'mae', 'huber', 'log_cosh'])
    args = parser.parse_args()

    gesture_data = GestureData()
    model = GestureModel(model_size=args.size, loss_type=args.loss)
    model.fit(gesture_data, epochs=args.epochs, log_period=args.log)
