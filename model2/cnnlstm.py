import torch
import torch.nn as nn
import sys
# import utils 

def last_relevant_pytorch(output, lengths, batch_first=True):
    lengths = lengths.cpu()

    # masks of the true seq lengths
    masks = (lengths - 1).view(-1, 1).expand(len(lengths), output.size(2))
    time_dimension = 1 if batch_first else 0
    masks = masks.unsqueeze(time_dimension)
    masks = masks.to(output.device)
    last_output = output.gather(time_dimension, masks).squeeze(time_dimension)
    last_output.to(output.device)

    return last_output

class CNN_LSTM(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        num_node=19,
        output_dim=1):
        super(CNN_LSTM, self).__init__()
        self.num_classes = output_dim
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_node = num_node

        
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=2)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.fc1 = nn.Linear(256, 512)

        self.lstm = nn.LSTM(input_size=512, hidden_size=128, num_layers=2)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x, seq_lengths):

        batch, max_seq_len, num_ch, in_dim = x.shape
        x = x.reshape(-1,num_ch, in_dim).unsqueeze(1)

        out = self.conv1(x)
        out = self.conv2(out)
        out = self.pool(out)

        out = out.reshape(batch*max_seq_len, -1)
        # print(out.shape)
        out = self.fc1(out)
        out = out.reshape(batch, max_seq_len, -1)

        lstm_out, _ = self.lstm(out)
        lstm_out = last_relevant_pytorch(lstm_out, seq_lengths, batch_first=True)
        logits = self.fc2(lstm_out)

        return logits