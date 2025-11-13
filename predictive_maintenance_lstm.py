# predictive_maintenance_lstm.py
# Deep Predictive Maintenance - LSTM RUL example
# Author: Gadasandula Karthik

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import math
import random

def load_cmapss(file_path):
    cols = ["unit", "time"] + [f"op{i}" for i in range(1,4)] + [f"s{i}" for i in range(1,22)]
    df = pd.read_csv(file_path, sep='\s+', header=None, names=cols)
    return df

def add_rul(df):
    df['max_time'] = df.groupby('unit')['time'].transform('max')
    df['RUL'] = df['max_time'] - df['time']
    return df

class SequenceRULDataset(Dataset):
    def __init__(self, df, sensor_cols, seq_len=50, stride=1, scaler=None):
        self.seq_len = seq_len
        self.sensor_cols = sensor_cols
        self.samples = []
        units = df['unit'].unique()
        for u in units:
            udata = df[df['unit'] == u].reset_index(drop=True)
            X = udata[sensor_cols].values
            y = udata['RUL'].values
            for start in range(0, len(udata) - seq_len + 1, stride):
                end = start + seq_len
                seq_x = X[start:end]
                seq_y = y[end - 1]
                self.samples.append((seq_x, seq_y))
        self.X = [s[0].astype(np.float32) for s in self.samples]
        self.y = np.array([s[1] for s in self.samples], dtype=np.float32)
        if scaler is not None:
            flat = np.concatenate([x.reshape(-1, x.shape[-1]) for x in self.X], axis=0)
            scaler.fit(flat)
            self.X = [scaler.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape) for x in self.X]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class LSTMRUL(nn.Module):
    def __init__(self, n_features, hidden_size=64, n_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size, num_layers=n_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, (hn, cn) = self.lstm(x)
        last = out[:, -1, :]
        return self.fc(last).squeeze(1)

def train_model(model, train_loader, val_loader, device, epochs=10, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.to(device)
    best_val = float('inf')
    for ep in range(1, epochs+1):
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            opt.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            opt.step()
            train_losses.append(loss.item())
        train_loss = np.mean(train_losses)
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                val_losses.append(loss.item())
        val_loss = np.mean(val_losses) if val_losses else float('nan')
        print(f"Epoch {ep}/{epochs} Train MSE: {train_loss:.4f} Val MSE: {val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "best_model.pt")
    return

def evaluate(model, loader, device):
    model.to(device)
    model.eval()
    preds_list = []
    y_list = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            pred = model(X_batch).cpu().numpy()
            preds_list.append(pred)
            y_list.append(y_batch.numpy())
    preds = np.concatenate(preds_list) if preds_list else np.array([])
    y_true = np.concatenate(y_list) if y_list else np.array([])
    rmse = math.sqrt(mean_squared_error(y_true, preds)) if len(preds)>0 else float('nan')
    return rmse, preds, y_true

def main():
    print("This script contains an example LSTM RUL pipeline for C-MAPSS.")
    print("Place train_FD001.txt (C-MAPSS format) in a ./data/ folder and run.")
    # For brevity, this demo doesn't run training automatically.

if __name__ == "__main__":
    main()
