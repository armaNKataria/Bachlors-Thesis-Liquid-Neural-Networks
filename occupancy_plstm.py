import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import argparse
import os
from plstm_cell import PLSTM

def read_file(filename):
    df = pd.read_csv(filename)
    data_x = np.stack([
        df['Temperature'].values,
        df['Humidity'].values,
        df['Light'].values,
        df['CO2'].values,
        df['HumidityRatio'].values,
    ], axis=-1)
    data_y = df['Occupancy'].values.astype(np.int32)
    # Generate timestamps (incremental)
    data_t = np.arange(len(df), dtype=np.float32)
    return data_x, data_y, data_t

def cut_in_sequences(x, y, t, seq_len, inc=1):
    sequences_x = []
    sequences_y = []
    sequences_t = []
    for s in range(0, x.shape[0] - seq_len, inc):
        start = s
        end = start + seq_len
        sequences_x.append(x[start:end])
        sequences_y.append(y[start:end])
        sequences_t.append(t[start:end])
    return np.stack(sequences_x, axis=1), np.stack(sequences_y, axis=1), np.stack(sequences_t, axis=1)

class OccupancyData:
    def __init__(self, seq_len=16):
        train_x, train_y, train_t = read_file("data/occupancy/datatraining.txt")
        test0_x, test0_y, test0_t = read_file("data/occupancy/datatest.txt")
        test1_x, test1_y, test1_t = read_file("data/occupancy/datatest2.txt")

        mean_x = np.mean(train_x, axis=0)
        std_x = np.std(train_x, axis=0)
        train_x = (train_x - mean_x) / std_x
        test0_x = (test0_x - mean_x) / std_x
        test1_x = (test1_x - mean_x) / std_x

        train_x, train_y, train_t = cut_in_sequences(train_x, train_y, train_t, seq_len)
        test0_x, test0_y, test0_t = cut_in_sequences(test0_x, test0_y, test0_t, seq_len, inc=8)
        test1_x, test1_y, test1_t = cut_in_sequences(test1_x, test1_y, test1_t, seq_len, inc=8)
        print("Total number of training sequences: {}".format(train_x.shape[1]))
        permutation = np.random.RandomState(893429).permutation(train_x.shape[1])
        valid_size = int(0.1 * train_x.shape[1])
        print("Validation split: {}, training split: {}".format(valid_size, train_x.shape[1] - valid_size))

        self.valid_x = train_x[:, permutation[:valid_size]]
        self.valid_y = train_y[:, permutation[:valid_size]]
        self.valid_t = train_t[:, permutation[:valid_size]]
        self.train_x = train_x[:, permutation[valid_size:]]
        self.train_y = train_y[:, permutation[valid_size:]]
        self.train_t = train_t[:, permutation[valid_size:]]

        self.test_x = np.concatenate([test0_x, test1_x], axis=1)
        self.test_y = np.concatenate([test0_y, test1_y], axis=1)
        self.test_t = np.concatenate([test0_t, test1_t], axis=1)
        print("Total number of test sequences: {}".format(self.test_x.shape[1]))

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

class OccupancyPLSTMModel(nn.Module):
    def __init__(self, input_size=5, model_size=32):
        super(OccupancyPLSTMModel, self).__init__()
        self.model_size = model_size
        self.plstm = PLSTM(input_size, model_size)
        self.dense = nn.Linear(model_size, 2)  # 2 classes: 0 or 1

    def forward(self, x, ts):
        hidden_seq, _ = self.plstm(x, ts)
        logits = self.dense(hidden_seq)  # (batch, seq_len, 2)
        return logits

class OccupancyModel:
    def __init__(self, model_size=32, learning_rate=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = OccupancyPLSTMModel(model_size=model_size).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.model_size = model_size

        self.result_file = os.path.join("results", "occupancy", f"plstm_{model_size}.csv")
        if not os.path.exists("results/occupancy"):
            os.makedirs("results/occupancy")
        if not os.path.isfile(self.result_file):
            with open(self.result_file, "w") as f:
                f.write("best epoch,train loss,train acc,valid loss,valid acc,test loss,test acc\n")

        self.checkpoint_path = os.path.join("torch_sessions", "occupancy", "plstm")
        if not os.path.exists("torch_sessions/occupancy"):
            os.makedirs("torch_sessions/occupancy")

    def save(self):
        torch.save(self.model.state_dict(), self.checkpoint_path)

    def restore(self):
        self.model.load_state_dict(torch.load(self.checkpoint_path))

    def compute_metrics(self, logits, targets):
        _, preds = torch.max(logits, dim=2)
        correct = (preds == targets).float()
        accuracy = correct.sum() / correct.numel()
        return accuracy

    def fit(self, occ_data, epochs, verbose=True, log_period=50):
        best_valid_acc = 0
        best_valid_stats = (0, 0, 0, 0, 0, 0, 0)

        for e in range(epochs):
            self.model.train()
            losses = []
            accs = []
            for batch_x, batch_y, batch_t in occ_data.iterate_train(batch_size=16):
                batch_x = torch.tensor(batch_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                batch_y = torch.tensor(batch_y, dtype=torch.long).permute(1, 0).to(self.device)
                batch_t = torch.tensor(batch_t, dtype=torch.float32).permute(1, 0).to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x, batch_t)
                loss = self.criterion(logits.reshape(-1, 2), batch_y.reshape(-1))
                loss.backward()
                self.optimizer.step()

                acc = self.compute_metrics(logits, batch_y)
                losses.append(loss.item())
                accs.append(acc.item())

            if verbose and e % log_period == 0:
                self.model.eval()
                with torch.no_grad():
                    valid_x = torch.tensor(occ_data.valid_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    valid_y = torch.tensor(occ_data.valid_y, dtype=torch.long).permute(1, 0).to(self.device)
                    valid_t = torch.tensor(occ_data.valid_t, dtype=torch.float32).permute(1, 0).to(self.device)
                    valid_logits = self.model(valid_x, valid_t)
                    valid_loss = self.criterion(valid_logits.reshape(-1, 2), valid_y.reshape(-1)).item()
                    valid_acc = self.compute_metrics(valid_logits, valid_y).item()

                    test_x = torch.tensor(occ_data.test_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    test_y = torch.tensor(occ_data.test_y, dtype=torch.long).permute(1, 0).to(self.device)
                    test_t = torch.tensor(occ_data.test_t, dtype=torch.float32).permute(1, 0).to(self.device)
                    test_logits = self.model(test_x, test_t)
                    test_loss = self.criterion(test_logits.reshape(-1, 2), test_y.reshape(-1)).item()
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
    args = parser.parse_args()

    occ_data = OccupancyData()
    model = OccupancyModel(model_size=args.size)
    model.fit(occ_data, epochs=args.epochs, log_period=args.log)
