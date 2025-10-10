import torch
import torch.nn as nn
import torch.nn.functional as F

class FusionModel(nn.Module):
    def __init__(self, num_classes):
        super(FusionModel, self).__init__()

        # Actual feature sizes from your data
        text_dim = 768
        audio_dim = 40
        facial_dim = 128

        input_dim = text_dim + audio_dim + facial_dim  # 936

        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, audio, text, facial):
        x = torch.cat((audio, text, facial), dim=1)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=0.3)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
