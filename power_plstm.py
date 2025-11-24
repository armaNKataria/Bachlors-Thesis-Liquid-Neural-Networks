import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import argparse
import os
from plstm_cell import PLSTM

def convert_to_floats(feature_col, memory):
    for i in range(len(feature_col)):
        if feature_col[i] == "?" or feature_col[i] == "\n":
            feature_col[i] = memory[i]
        else:
            feature_col[i] = float(feature_col[i])
            memory[i] = feature_col[i]
    return feature_col, memory

def load_crappy_formated_csv():
    all_x = []
    all_t = []
    with open("data/power/household_power_consumption.txt", "r") as f:
        lineno = -1
        memory = [0.0] * 7
        for line in f:
            lineno += 1
            if lineno == 0:
                continue
            arr = line.split(";")
            if len(arr) < 8:
                continue
            feature_col = arr[2:]
            feature_col, memory = convert_to_floats(feature_col, memory)
            all_x.append(np.array(feature_col, dtype=np.float32))
            all_t.append(float(lineno - 1))  # timestamp

    all_x = np.stack(all_x, axis=0)
    all_t = np.array(all_t, dtype=np.float32)
    all_x -= np.mean(all_x, axis=0)
    all_x /= np.std(all_x, axis=0)

    all_y = all_x[:, 0].reshape([-1, 1])
    all_x = all_x[:, 1:]

    return all_x, all_y, all_t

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

class PowerData:
    def __init__(self, seq_len=32):
        x, y, t = load_crappy_formated_csv()
        self.train_x, self.train_y, self.train_t = cut_in_sequences(x, y, t, seq_len, inc=seq_len)
        print("train_x.shape:", str(self.train_x.shape))
        print("train_y.shape:", str(self.train_y.shape))
        print("train_t.shape:", str(self.train_t.shape))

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
            yield (torch.tensor(batch_x, dtype=torch.float32),
                   torch.tensor(batch_y, dtype=torch.float32),
                   torch.tensor(batch_t, dtype=torch.float32))

class PowerPLSTMModel(nn.Module):
    def __init__(self, input_size=6, model_size=32):
        super(PowerPLSTMModel, self).__init__()
        self.model_size = model_size
        self.plstm = PLSTM(input_size, model_size)
        self.dense = nn.Linear(model_size, 1)  # Output 1 value for regression

    def forward(self, x, ts):
        hidden_seq, _ = self.plstm(x, ts)
        output = self.dense(hidden_seq)
        return output

class PowerModel:
    def __init__(self, model_size=32, learning_rate=0.001):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PowerPLSTMModel(model_size=model_size).to(self.device)
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.model_size = model_size

        self.result_file = os.path.join("results", "power", f"plstm_{model_size}.csv")
        if not os.path.exists("results/power"):
            os.makedirs("results/power")
        if not os.path.isfile(self.result_file):
            with open(self.result_file, "w") as f:
                f.write("best epoch,train loss,train mae,valid loss,valid mae,test loss,test mae\n")

        self.checkpoint_path = os.path.join("torch_sessions", "power", "plstm")
        if not os.path.exists("torch_sessions/power"):
            os.makedirs("torch_sessions/power")

    def save(self):
        torch.save(self.model.state_dict(), self.checkpoint_path)

    def restore(self):
        self.model.load_state_dict(torch.load(self.checkpoint_path))

    def compute_mae(self, output, target):
        return torch.mean(torch.abs(target - output)).item()

    def fit(self, power_data, epochs, verbose=True, log_period=50):
        best_valid_loss = float('inf')
        best_valid_stats = (0, 0, 0, 0, 0, 0, 0)

        for e in range(epochs):
            self.model.train()
            losses = []
            maes = []
            for batch_x, batch_y, batch_t in power_data.iterate_train(batch_size=16):
                batch_x = batch_x.permute(1, 0, 2).to(self.device)
                batch_y = batch_y.permute(1, 0, 2).to(self.device)
                batch_t = batch_t.permute(1, 0).to(self.device)

                self.optimizer.zero_grad()
                output = self.model(batch_x, batch_t)
                loss = self.criterion(output, batch_y)
                loss.backward()
                self.optimizer.step()

                mae = self.compute_mae(output, batch_y)
                losses.append(loss.item())
                maes.append(mae)

            if verbose and e % log_period == 0:
                self.model.eval()
                with torch.no_grad():
                    valid_x = torch.tensor(power_data.valid_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    valid_y = torch.tensor(power_data.valid_y, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    valid_t = torch.tensor(power_data.valid_t, dtype=torch.float32).permute(1, 0).to(self.device)
                    valid_output = self.model(valid_x, valid_t)
                    valid_loss = self.criterion(valid_output, valid_y).item()
                    valid_mae = self.compute_mae(valid_output, valid_y)

                    test_x = torch.tensor(power_data.test_x, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    test_y = torch.tensor(power_data.test_y, dtype=torch.float32).permute(1, 0, 2).to(self.device)
                    test_t = torch.tensor(power_data.test_t, dtype=torch.float32).permute(1, 0).to(self.device)
                    test_output = self.model(test_x, test_t)
                    test_loss = self.criterion(test_output, test_y).item()
                    test_mae = self.compute_mae(test_output, test_y)

                    print("Epoch {:03d}, train loss: {:0.3f}, train mae: {:0.3f}, valid loss: {:0.3f}, valid mae: {:0.3f}, test loss: {:0.3f}, test mae: {:0.3f}".format(
                        e, np.mean(losses), np.mean(maes), valid_loss, valid_mae, test_loss, test_mae))

                    if valid_loss < best_valid_loss and e > 0:
                        best_valid_loss = valid_loss
                        best_valid_stats = (
                            e, np.mean(losses), np.mean(maes),
                            valid_loss, valid_mae, test_loss, test_mae
                        )
                        self.save()

            if e > 0 and not np.isfinite(np.mean(losses)):
                break

        self.restore()
        best_epoch, train_loss, train_mae, valid_loss, valid_mae, test_loss, test_mae = best_valid_stats
        print("Best epoch {:03d}, train loss: {:0.2f}, train mae: {:0.2f}, valid loss: {:0.2f}, valid mae: {:0.2f}, test loss: {:0.2f}, test mae: {:0.2f}".format(
            best_epoch, train_loss, train_mae, valid_loss, valid_mae, test_loss, test_mae))

        with open(self.result_file, "a") as f:
            f.write("{:08d},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f},{:0.8f}\n".format(
                best_epoch, train_loss, train_mae, valid_loss, valid_mae, test_loss, test_mae))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', default=32, type=int)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--log', default=1, type=int)
    args = parser.parse_args()

    power_data = PowerData()
    model = PowerModel(model_size=args.size)
    model.fit(power_data, epochs=args.epochs, log_period=args.log)

