import math
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

model = GPT2LMHeadModel.from_pretrained("gpt2")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model.eval()

phrase = "Artificial intelligence is fascinating."
inputs = tokenizer(phrase, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)
    logits = outputs.logits  # (1, seq_len, vocab)

# TODO: convertir en probabilités (softmax)
probs = torch.softmax(logits, dim=-1)

# On affiche P(token_t | tokens_<t) pour t>=1
input_ids = inputs["input_ids"][0]
print("=== 4.a ===")
for t in range(1, len(input_ids)):
    tok_id = input_ids[t].item()
    p = probs[0, t-1, tok_id].item()
    tok_txt = tokenizer.decode([tok_id])
    print(t, repr(tok_txt), f"{p:.3e}")

def sentence_logp_ppl(sentence):
    inputs = tokenizer(sentence, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits

    log_probs = torch.log_softmax(logits, dim=-1)
    input_ids = inputs["input_ids"][0]

    total_logp = 0.0
    n = 0
    for t in range(1, len(input_ids)):
        tok_id = input_ids[t].item()
        lp = log_probs[0, t-1, tok_id].item()
        # TODO: accumuler la log-proba et le nombre de tokens
        total_logp += lp
        n += 1

    # TODO: moyenne négative des log-probas
    avg_neg_logp = -total_logp / n
    ppl = math.exp(avg_neg_logp)
    return total_logp, avg_neg_logp, ppl

for s in [
    "Artificial intelligence is fascinating.",
    "Artificial fascinating intelligence is.",
    "L'intelligence artificielle est fascinante.",
]:
    total_logp, avg_neg_logp, ppl = sentence_logp_ppl(s)
    print(f"\n=== {s} ===")
    print("total_logp:", total_logp)
    print("avg_neg_logp:", avg_neg_logp)
    print("perplexity:", ppl)


prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt")
with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits  # (1, seq_len, vocab)

# TODO: récupérer la distribution pour le prochain token (dernier pas de temps)
last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)

topk = 10
vals, idx = torch.topk(last_probs, k=topk)
print("\n=== 4.e : top-10 après 'Artificial intelligence is' ===")
for p, tid in zip(vals.tolist(), idx.tolist()):
    print(repr(tokenizer.decode([tid])), f"{p:.3e}")