import torch.nn as nn
import torch


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention = nn.Linear(hidden_size * 2, 1)  # hidden_size * 2 because the LSTM is bidirectional

    def forward(self, lstm_output):
        attn_weights = torch.softmax(self.attention(lstm_output), dim=1)
        context = torch.sum(attn_weights * lstm_output, dim=1)
        return context

class AlphaLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, intermediate_size, output_size):
        super(AlphaLSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        self.attention = Attention(hidden_size)
        self.fc1 = nn.Linear(hidden_size * 2, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        h0 = torch.zeros(self.lstm.num_layers * 2, x.size(0), self.lstm.hidden_size).to(x.device)
        c0 = torch.zeros(self.lstm.num_layers * 2, x.size(0), self.lstm.hidden_size).to(x.device)
        
        lstm_out, _ = self.lstm(x, (h0, c0))
        
        # Apply attention mechanism
        context = self.attention(lstm_out)
        
        # Pass the context vector through the fully connected layers
        out = self.relu(self.fc1(context))
        out = self.fc2(out)
        return out


class LSTMAttentionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(LSTMAttentionModel, self).__init__()
        self.hidden_dim = hidden_dim
        
        # LSTM layer
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        
        # Attention layers
        self.attention_fc = nn.Linear(hidden_dim, 1)
        
        # Output layer
        self.output_fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        # LSTM layer
        lstm_out, _ = self.lstm(x)  
        
        # Attention mechanism
        attention_scores = self.attention_fc(lstm_out) 
        attention_scores = torch.softmax(attention_scores, dim=1)  
        
        # Weighted sum of lstm outputs
        weighted_lstm_output = torch.mul(attention_scores, lstm_out)  
        weighted_sum = torch.sum(weighted_lstm_output, dim=1)  
        
        # Output layer
        output = self.output_fc(weighted_sum)  
        return output



# class GammaLSTMModel(nn.Module):
#     def __init__(self, input_size, hidden_size, num_layers, output_size):
#         super(GammaLSTMModel, self).__init__()  # Corrected the class name here
#         self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
#         self.fc = nn.Linear(hidden_size, output_size)
    
#     def forward(self, x):
#         h0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
#         c0 = torch.zeros(self.lstm.num_layers, x.size(0), self.lstm.hidden_size).to(x.device)
        
#         out, _ = self.lstm(x, (h0, c0))
#         out = self.fc(out[:, -1, :])
#         return out

# class BetaLSTMModel(nn.Module):
#     def __init__(self, input_size, hidden_size, num_layers, intermediate_size, output_size):
#         super(BetaLSTMModel, self).__init__()
#         self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
#         self.fc1 = nn.Linear(hidden_size * 2, intermediate_size)
#         self.fc2 = nn.Linear(intermediate_size, output_size)
#         self.relu = nn.ReLU()

#     def forward(self, x):
#         h0 = torch.zeros(self.lstm.num_layers * 2, x.size(0), self.lstm.hidden_size).to(x.device)
#         c0 = torch.zeros(self.lstm.num_layers * 2, x.size(0), self.lstm.hidden_size).to(x.device)
        
#         out, _ = self.lstm(x, (h0, c0))
#         out = self.relu(self.fc1(out[:, -1, :]))
#         out = self.fc2(out)
#         return out