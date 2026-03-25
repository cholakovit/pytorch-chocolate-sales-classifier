import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from model import SalesPerformanceClassifier, get_season

import pandas as pd
import pickle
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'

data_df = pd.read_csv('./Chocolate_Sales.csv')

data_df['Amount'] = data_df['Amount'].str.replace('$', '').str.replace(',', '').astype(float)

data_df['Date'] = pd.to_datetime(data_df['Date'], format='%d/%m/%Y')
data_df['Month'] = data_df['Date'].dt.month
data_df['Year'] = data_df['Date'].dt.year
data_df['Season'] = data_df['Month'].apply(get_season)
data_df['Price_Per_Box'] = data_df['Amount'] / data_df['Boxes Shipped']
data_df['Price_Per_Box'] = data_df['Price_Per_Box'].fillna(0)

percentile_33 = data_df['Amount'].quantile(0.33)
percentile_67 = data_df['Amount'].quantile(0.67)

def amount_to_performance(amount):
    if amount >= percentile_67:
        return 0
    elif amount >= percentile_33:
        return 1
    else:
        return 2

data_df['performance'] = data_df['Amount'].apply(amount_to_performance)

categorical_cols = ['Sales Person', 'Country', 'Product', 'Season']
data_df_encoded = pd.get_dummies(data_df, columns=categorical_cols, drop_first=False)

x = data_df_encoded.drop(columns=['Date', 'Amount', 'performance']).values
y = data_df_encoded['performance'].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)
x_test, x_val, y_test, y_val = train_test_split(x_test, y_test, test_size=0.5, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)
x_val = scaler.transform(x_val)

class Dataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32).to(device)
        self.y = torch.tensor(y, dtype=torch.long).to(device)

    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, index):
        return self.x[index], self.y[index]

training_data = Dataset(x_train, y_train)
validation_data = Dataset(x_val, y_val)
testing_data = Dataset(x_test, y_test)

train_dataloader = DataLoader(training_data, batch_size=32, shuffle=True)
validation_dataloader = DataLoader(validation_data, batch_size=32, shuffle=False)
testing_dataloader = DataLoader(testing_data, batch_size=32, shuffle=False)

model = SalesPerformanceClassifier(x_train.shape[1]).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = Adam(model.parameters(), lr=0.001)

epochs = 100
for epoch in range(epochs):
    total_acc_train = 0
    total_loss_train = 0
    total_acc_val = 0
    total_loss_val = 0

    model.train()
    for data in train_dataloader:
        inputs, labels = data
        optimizer.zero_grad()
        predictions = model(inputs)
        batch_loss = criterion(predictions, labels)

        batch_loss.backward()
        optimizer.step()

        total_loss_train += batch_loss.item()
        predicted_classes = torch.argmax(predictions, dim=1)
        acc = (predicted_classes == labels).sum().item()
        total_acc_train += acc

    model.eval()
    with torch.no_grad():
        for data in validation_dataloader:
            inputs, labels = data
            predictions = model(inputs)
            batch_loss = criterion(predictions, labels)
            total_loss_val += batch_loss.item()
            predicted_classes = torch.argmax(predictions, dim=1)
            acc = (predicted_classes == labels).sum().item()
            total_acc_val += acc

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {total_loss_train/len(train_dataloader):.4f} | Train Acc: {(total_acc_train/len(training_data))*100:.2f}% | Val Loss: {total_loss_val/len(validation_dataloader):.4f} | Val Acc: {(total_acc_val/len(validation_data))*100:.2f}%")

model.eval()
with torch.no_grad():
    total_loss_test = 0
    total_acc_test = 0

    for data in testing_dataloader:
        inputs, labels = data
        predictions = model(inputs)
        batch_loss = criterion(predictions, labels)
        total_loss_test += batch_loss.item()

        predicted_classes = torch.argmax(predictions, dim=1)
        acc = (predicted_classes == labels).sum().item()
        total_acc_test += acc

    print(f"\nTest Loss: {total_loss_test/len(testing_dataloader):.4f} | Test Accuracy: {(total_acc_test/len(testing_data))*100:.2f}%")

feature_columns = data_df_encoded.drop(columns=['Date', 'Amount', 'performance']).columns.tolist()

os.makedirs('./model', exist_ok=True) 

torch.save(model.state_dict(), './model/sales_model.pth')

with open('./model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('./model/feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

with open('./model/model_config.pkl', 'wb') as f:
    pickle.dump({
        'input_size': x_train.shape[1],
        'percentile_33': percentile_33,
        'percentile_67': percentile_67
    }, f)

    print("\nModel saved to ./model/")