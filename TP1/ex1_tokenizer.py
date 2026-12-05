from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
phrase = "Artificial intelligence is metamorphosing the world!"

# TODO: tokeniser la phrase
tokens = tokenizer.tokenize(phrase)
print("Tokens:", tokens)

# TODO: obtenir les IDs
token_ids = tokenizer.encode(phrase)
print("Token IDs:", token_ids)
print("Détails par token:")
for tid in token_ids:
    # TODO: décoder un seul token id
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))



phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."
tokens2 = tokenizer.tokenize(phrase2)
print("\nTokens phrase 2:", tokens2)

# TODO: extraire uniquement les tokens correspondant au mot long (optionnel mais recommandé)
# TODO: compter le nombre de sous-tokens
long_word_tokens = tokenizer.tokenize(" antidisestablishmentarianism")
print("Sous-tokens du mot long:", long_word_tokens)
print("Nombre de sous-tokens:", len(long_word_tokens))