import torch
import torch.nn as nn
import torch.optim as optim
from transformer_lens import HookedTransformer, HookedTransformerConfig
import numpy as np
from tqdm import tqdm

# 1. Configuration
SEQ_LEN = 10
D_MODEL = 32
N_HEADS = 4
D_HEAD = 8
BATCH_SIZE = 64
LR = 1e-3
EPOCHS = 100

def is_balanced(seq):
    stack = 0
    for char in seq:
        if char == 0: # '('
            stack += 1
        else: # ')'
            stack -= 1
        if stack < 0: return False
    return stack == 0

# 2. Data Generation
def generate_data():
    # All combinations for length 10 = 2^10 = 1024
    all_seqs = []
    labels = []
    for i in range(2**SEQ_LEN):
        seq = [int(x) for x in bin(i)[2:].zfill(SEQ_LEN)]
        all_seqs.append(seq)
        labels.append(1 if is_balanced(seq) else 0)
    
    return torch.tensor(all_seqs), torch.tensor(labels)

# 3. Model Setup (Using TransformerLens)
cfg = HookedTransformerConfig(
    n_layers=1,
    d_model=D_MODEL,
    n_ctx=SEQ_LEN,
    d_head=D_HEAD,
    n_heads=N_HEADS,
    d_vocab=2, # '(' and ')'
    act_fn="relu",
    d_mlp=64,
    device="cpu",
)

model = HookedTransformer(cfg)

# 4. Training Loop
def train():
    data, labels = generate_data()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    print(f"Training on {len(data)} sequences...")
    for epoch in range(EPOCHS):
        indices = torch.randperm(len(data))
        epoch_loss = 0
        for i in range(0, len(data), BATCH_SIZE):
            batch_indices = indices[i:i+BATCH_SIZE]
            batch_data = data[batch_indices]
            batch_labels = labels[batch_indices]

            # In HookedTransformer, the output is (batch, seq, vocab)
            # We only care about the last token prediction or we can pool
            # For this task, we'll take the logit from the very last position
            logits = model(batch_data)[:, -1, :] 
            loss = criterion(logits, batch_labels)
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()
        
        if epoch % 20 == 0:
            # Check accuracy
            with torch.no_grad():
                test_logits = model(data)[:, -1, :]
                preds = torch.argmax(test_logits, dim=-1)
                acc = (preds == labels).float().mean()
                print(f"Epoch {epoch}: Loss {epoch_loss:.4f}, Accuracy {acc:.4f}")

    print("Training Complete. Saving model...")
    torch.save(model.state_dict(), "tiny_model.pth")

if __name__ == "__main__":
    train()
