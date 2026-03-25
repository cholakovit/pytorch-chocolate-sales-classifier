import torch
import torch.nn as nn

HIDDEN_NEURONS = 64
NUM_CLASSES = 3

class SalesPerformanceClassifier(nn.Module):
    def __init__(self, input_size):
        super(SalesPerformanceClassifier, self).__init__()
        self.input_layer = nn.Linear(input_size, HIDDEN_NEURONS)
        self.hidden_layer = nn.Linear(HIDDEN_NEURONS, HIDDEN_NEURONS)
        self.output_layer = nn.Linear(HIDDEN_NEURONS, NUM_CLASSES)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        x = self.input_layer(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.hidden_layer(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output_layer(x)
        return x

def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'
