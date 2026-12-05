import time
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42  # TODO
torch.manual_seed(SEED)

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt")
PAD = tokenizer.eos_token_id  # évite le warning "pad_token_id not set"

print("=== 5.b GREEDY ===")
for i in range(3):
    outputs = model.generate(
        **inputs,
        max_length=50,  # TODO
        pad_token_id=PAD,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"[run {i+1}]", text)

def generate_once(seed, temperature=0.7, repetition_penalty=1.0):
    torch.manual_seed(seed)
    out = model.generate(
        **inputs,
        max_length=50,          # TODO
        do_sample=True,
        temperature=temperature,  # TODO
        top_k=50,               # TODO
        top_p=0.95,             # TODO
        repetition_penalty=repetition_penalty,
        pad_token_id=PAD,
    )
    return tokenizer.decode(out[0], skip_special_tokens=True)

print("\n=== 5.c SAMPLING (T=0.7, k=50, p=0.95) ===")
for s in [1, 2, 3, 4, 5]:
    print("SEED", s)
    print(generate_once(s))
    print("-" * 40)

print("\n=== 5.d REPETITION PENALTY (seed=1) ===")
print("[sans pénalité]", generate_once(1, repetition_penalty=1.0))
print("[avec pénalité 2.0]", generate_once(1, repetition_penalty=2.0))

print("\n=== 5.e TEMPÉRATURES (seed=1) ===")
for T in [0.1, 2.0]:
    print(f"[T={T}]", generate_once(1, temperature=T))

def beam(n):
    t0 = time.perf_counter()
    out_beam = model.generate(
        **inputs,
        max_length=50,   # TODO
        num_beams=n,     # TODO
        early_stopping=True,
        pad_token_id=PAD,
    )
    dt = time.perf_counter() - t0
    return tokenizer.decode(out_beam[0], skip_special_tokens=True), dt

print("\n=== 5.f / 5.g BEAM SEARCH ===")
for n in [5, 10, 20]:
    txt_beam, dt = beam(n)
    print(f"[num_beams={n}] {dt:.2f}s")
    print(txt_beam)
    print("-" * 40)