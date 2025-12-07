import torch.nn as nn


class DigitCNN(nn.Module):
    """
    A simple Convolutional Neural Network for digit recognition (MNIST).

    Architecture:
    - Conv2d (32 filters, 3x3) + ReLU + MaxPool
    - Conv2d (64 filters, 3x3) + ReLU + MaxPool
    - Flatten
    - Fully Connected (128 units) + ReLU + Dropout
    - Output Layer (10 units)
    """

    def __init__(self):
        super(DigitCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        # Input: 28x28
        # After conv1: 28x28 (32 channels) -> pool: 14x14
        # After conv2: 14x14 (64 channels) -> pool: 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)  # Flatten
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
