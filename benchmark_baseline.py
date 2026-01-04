import torch
import time
import os
import pickle

from model import GPTConfig, GPT


# -----------------------------
# Char-level encoder (nanoGPT)
# -----------------------------
def load_encoder(data_dir):
    with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    stoi = meta["stoi"]

    def encode(s):
        return [stoi[c] for c in s]

    return encode


# -----------------------------
# Load trained model
# -----------------------------
def load_model(out_dir, device, dtype):
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    checkpoint = torch.load(ckpt_path, map_location=device)

    gptconf = GPTConfig(**checkpoint["model_args"])
    model = GPT(gptconf)

    model.load_state_dict(checkpoint["model"])
    model.eval()
    model.to(device=device, dtype=dtype)

    return model


# -----------------------------
# Autoregressive generation
# -----------------------------
@torch.no_grad()
def generate(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size :]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        probs = torch.softmax(logits, dim=-1)
        next_idx = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_idx), dim=1)
    return idx


# -----------------------------
# Benchmark
# -----------------------------
def benchmark():
    device = "cuda"
    dtype = torch.float16
    out_dir = "out"
    data_dir = "data/shakespeare_char"

    torch.cuda.reset_peak_memory_stats()

    encode = load_encoder(data_dir)
    model = load_model(out_dir, device, dtype)

    prompt = "To be, or not to be"
    idx = torch.tensor(encode(prompt), device=device)[None, :]

    # Warmup
    for _ in range(5):
        generate(model, idx, max_new_tokens=50)

    torch.cuda.synchronize()
    start = time.time()

    out = generate(model, idx, max_new_tokens=200)

    torch.cuda.synchronize()
    end = time.time()

    elapsed = end - start
    tokens_generated = out.shape[1] - idx.shape[1]

    print("\n=== BASELINE GPT-2 (nanoGPT) ===")
    print(f"Tokens generated : {tokens_generated}")
    print(f"Time (s)         : {elapsed:.4f}")
    print(f"Tokens/sec      : {tokens_generated / elapsed:.2f}")
    print(f"Peak VRAM (MB)  : {torch.cuda.max_memory_allocated() / 1e6:.2f}")


if __name__ == "__main__":
    benchmark()

