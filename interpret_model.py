import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig
import matplotlib.pyplot as plt
import numpy as np

# 1. Load Model
SEQ_LEN = 10
cfg = HookedTransformerConfig(
    n_layers=1,
    d_model=32,
    n_ctx=SEQ_LEN,
    d_head=8,
    n_heads=4,
    d_vocab=2,
    act_fn="relu",
    d_mlp=64,
    device="cpu",
)
model = HookedTransformer(cfg)
model.load_state_dict(torch.load("tiny_model.pth"))
model.eval()

# 2. Test Examples
balanced_sample = torch.tensor([[0, 0, 1, 0, 1, 1, 0, 0, 1, 1]]) # ( ( ) ( ) ) ( ( ) )
unbalanced_sample = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])

def analyze_sample(sample, label_name):
    print(f"\n--- Analyzing {label_name} Sample ---")
    logits, cache = model.run_with_cache(sample)
    
    # 3. Logit Attribution
    # How much did the Attention Layer vs the MLP layer contribute?
    # We look at the residual stream at the end
    last_logit = logits[0, -1, :]
    prediction = torch.argmax(last_logit).item()
    print(f"Prediction: {'Balanced' if prediction == 1 else 'Unbalanced'}")

    # 4. Attention Pattern Visualization
    # Let's look at Head 0 in Layer 0
    attention_pattern = cache["pattern", 0, "attn"][0] # (head, query, key)
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    for i in range(4):
        im = axes[i].imshow(attention_pattern[i].detach().numpy(), cmap='Blues')
        axes[i].set_title(f"Head {i} Attention")
        axes[i].set_xlabel("Key (Input Token)")
        axes[i].set_ylabel("Query (Input Token)")
    
    plt.tight_layout()
    plt.savefig(f"attention_patterns_{label_name}.png")
    print(f"Saved attention patterns to attention_patterns_{label_name}.png")

if __name__ == "__main__":
    analyze_sample(balanced_sample, "Balanced")
    analyze_sample(unbalanced_sample, "Unbalanced")
    print("\nInterpretation complete. In a real research project, you would now look at these patterns to see if Head 0 is 'counting' '(' tokens by looking back at previous positions.")
