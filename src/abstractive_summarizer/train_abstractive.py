import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
import sentencepiece as spm
import os

# -----------------------
# Paths and Hyperparams
# -----------------------
DATA_PATH = "data/processed/abstractive_dataset.jsonl"  # your cleaned JSONL
TOKENIZER_PATH = "tokenizer/sentencepiece/legal_bpe.model"  # SentencePiece model
MODEL_DIR = "models/"
BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 0.001
HIDDEN_SIZE = 512
EMBED_SIZE = 256
NUM_LAYERS = 2
MAX_LEN = 512
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------
# Load Tokenizer
# -----------------------
sp = spm.SentencePieceProcessor()
sp.load(TOKENIZER_PATH)
VOCAB_SIZE = sp.get_piece_size()
print(f"Loaded tokenizer with vocab size: {VOCAB_SIZE}")

# -----------------------
# Dataset Class
# -----------------------
class LegalSummDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=512):
        self.data = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                self.data.append((item['input'], item['target']))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src_text, tgt_text = self.data[idx]
        src_ids = self.tokenizer.EncodeAsIds(src_text)[:self.max_len]
        tgt_ids = self.tokenizer.EncodeAsIds(tgt_text)[:self.max_len]

        return {
            'src_ids': torch.tensor(src_ids, dtype=torch.long),
            'tgt_ids': torch.tensor(tgt_ids, dtype=torch.long)
        }

# -----------------------
# Collate function for padding
# -----------------------
def collate_fn(batch):
    src_batch = [item['src_ids'] for item in batch]
    tgt_batch = [item['tgt_ids'] for item in batch]

    src_padded = nn.utils.rnn.pad_sequence(src_batch, batch_first=True, padding_value=0)
    tgt_padded = nn.utils.rnn.pad_sequence(tgt_batch, batch_first=True, padding_value=0)

    return src_padded, tgt_padded

# -----------------------
# Encoder
# -----------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=True)

    def forward(self, x):
        embedded = self.embedding(x)
        outputs, (hidden, cell) = self.lstm(embedded)
        # Sum bidirectional outputs
        outputs = outputs[:, :, :HIDDEN_SIZE] + outputs[:, :, HIDDEN_SIZE:]
        # Reduce hidden/cell for decoder (sum bidirectional)
        hidden = hidden.view(NUM_LAYERS, 2, x.size(0), HIDDEN_SIZE).sum(1)
        cell = cell.view(NUM_LAYERS, 2, x.size(0), HIDDEN_SIZE).sum(1)
        return outputs, hidden, cell

# -----------------------
# Additive Attention
# -----------------------
class Attention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden, encoder_outputs):
        seq_len = encoder_outputs.size(1)
        hidden = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        attention = self.v(energy).squeeze(2)
        return torch.softmax(attention, dim=1)

# -----------------------
# Decoder
# -----------------------
class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers, attention):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(embed_size + hidden_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size*2, vocab_size)
        self.attention = attention

    def forward(self, input, hidden, cell, encoder_outputs):
        input = input.unsqueeze(1)
        embedded = self.embedding(input)
        attn_weights = self.attention(hidden[-1], encoder_outputs)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)
        lstm_input = torch.cat((embedded, context), dim=2)
        outputs, (hidden, cell) = self.lstm(lstm_input, (hidden, cell))
        outputs = torch.cat((outputs.squeeze(1), context.squeeze(1)), dim=1)
        prediction = self.fc(outputs)
        return prediction, hidden, cell

# -----------------------
# Seq2Seq
# -----------------------
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = VOCAB_SIZE

        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        encoder_outputs, hidden, cell = self.encoder(src)

        input = tgt[:,0]  # start token
        for t in range(1, tgt_len):
            output, hidden, cell = self.decoder(input, hidden, cell, encoder_outputs)
            outputs[:,t] = output
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            top1 = output.argmax(1)
            input = tgt[:,t] if teacher_force else top1
        return outputs

# -----------------------
# Training
# -----------------------
dataset = LegalSummDataset(DATA_PATH, sp, max_len=MAX_LEN)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
print(f"Total samples in dataset: {len(dataset)}")
print(f"Total batches per epoch: {len(dataloader)}")

encoder = Encoder(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS).to(DEVICE)
attention = Attention(HIDDEN_SIZE).to(DEVICE)
decoder = Decoder(VOCAB_SIZE, EMBED_SIZE, HIDDEN_SIZE, NUM_LAYERS, attention).to(DEVICE)
model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

criterion = nn.CrossEntropyLoss(ignore_index=0)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
    for src, tgt in progress_bar:
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        output = model(src, tgt)
        output = output[:,1:].reshape(-1, VOCAB_SIZE)
        tgt_flat = tgt[:,1:].reshape(-1)
        loss = criterion(output, tgt_flat)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        epoch_loss += loss.item()
        progress_bar.set_postfix({"loss": f"{epoch_loss/(progress_bar.n+1):.4f}"})

# -----------------------
# Save Model
# -----------------------
os.makedirs(MODEL_DIR, exist_ok=True)
torch.save(model.state_dict(), os.path.join(MODEL_DIR, "seq2seq_lstm_attention.pth"))
print("Training completed and model saved.")
