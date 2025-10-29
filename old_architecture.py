class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model
        self.max_len = max_len

        # Precompute positional encodings for the maximum sequence length
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (seq_len, batch_size, d_model)
        Returns:
            Tensor of shape (seq_len, batch_size, d_model)
        """
        # Dynamically select positional encodings based on the sequence length
        seq_len = x.size(0)
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len {self.max_len}")
        x = x + self.pe[:seq_len, :]
        return self.dropout(x)


class TransformerClassifier(nn.Module):
    def __init__(self, input_size, d_model, nhead, num_encoder_layers,
                 dim_feedforward, num_actions, dropout, max_seq_length=40):
        super(TransformerClassifier, self).__init__()

        # 1D Convolutional layer
        self.conv1d = nn.Conv1d(
            in_channels=input_size,  # Number of input features (457)
            out_channels=d_model,    # Output channels (same as d_model for compatibility)
            kernel_size=3,           # Kernel size (adjust as needed)
            padding=1                # Padding to maintain sequence length
        )
        self.conv_residual = nn.Linear(input_size, d_model)
        self.conv_norm = nn.LayerNorm(d_model)
        # Linear layer to project input to d_model
        self.input_linear = nn.Linear(d_model, d_model)

        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, dropout, max_seq_length)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)
        self.transformer_norm = nn.LayerNorm(d_model)
        # Classifier
        self.classifier = nn.Linear(d_model, num_actions)
        self.dropout = nn.Dropout(dropout)
        self.cache = None
        self.max_seq_length = max_seq_length

    def reset_cache(self):
        self.cache = None

    def forward(self, src, update_cache=True):
        """
        Args:
            src: Tensor of shape (batch_size, seq_len, input_size)
        Returns:
            out: Tensor of shape (batch_size, num_actions)
        """
        # Apply 1D Convolution
        # Input shape: (batch_size, seq_len, input_size)
        # Conv1d expects (batch_size, input_size, seq_len), so we transpose
        src_residual = self.conv_residual(src)
        src = src.transpose(1, 2)  # (batch_size, input_size, seq_len)
        src = self.conv1d(src)     # (batch_size, d_model, seq_len)
        src = src.transpose(1, 2)  # (batch_size, seq_len, d_model)
        src = self.conv_norm(src+src_residual)
        # Project to d_model
        src = self.input_linear(src)  # (batch_size, seq_len, d_model)

        # Transpose for Transformer: (seq_len, batch_size, d_model)
        src = src.transpose(0, 1)

        # Update cache (if enabled)
        if self.cache is None:
            self.cache = src
        else:
            if update_cache:
                self.cache = torch.cat([self.cache, src], dim=0)
                # Truncate cache if it exceeds max_seq_length
                if self.cache.size(0) > self.max_seq_length:
                    self.cache = self.cache[-self.max_seq_length:, :, :]

        # Add positional encoding
        src = self.positional_encoding(src)

        # Pass through Transformer encoder
        memory = self.transformer_encoder(src)  # (seq_len, batch_size, d_model)
        memory = self.transformer_norm(memory + src)
        # Aggregate the outputs (e.g., take the mean over the sequence)
        memory = memory.mean(dim=0)  # (batch_size, d_model)
        memory = self.dropout(memory)

        # Classifier
        out = self.classifier(memory)  # (batch_size, num_actions)
        return out

batch_size = 32
seq_len = 40
input_size = 457
# Initialize the model
num_actions = actions.shape[0]  # Replace with your actual number of actions