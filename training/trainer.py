import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import root_mean_squared_error, r2_score

def train_and_evaluate(model, X_train, y_train, X_test, y_test, epochs=100, lr=1e-3):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train.float()).squeeze()
        loss = criterion(pred, y_train.float())
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(X_test.float()).squeeze().numpy()
        y_true = y_test.numpy()
    
    return {
        "RMSE": root_mean_squared_error(y_true, pred, squared=False),
        "R2": r2_score(y_true, pred)
    }
