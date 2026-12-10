# TP2 : Fine-tuning de GPT-2 pour la détection de spam (CSC 8614)

**Nom :** BELKHIR Ilyes

**Environnement**

```bash
source .venv/bin/activate && pip install -r requirements.txt
```

| | Version |
|---|---|
| OS | macOS 26.6.1 (arm64) |
| Python | 3.14.6 |
| torch | 2.15.0 |
| tiktoken | 0.12.0 |
| tensorflow | 2.22.0 |
| pandas | 3.1.2 |
| numpy | 2.5.5 |
| matplotlib | 3.10.8 |

**Seed :** 42 (`torch.manual_seed(42)` en début de notebook). Le mélange du dataset utilise `random_state=123`, fixé dans le code fourni.

---

## Préparation du modèle

### Question 2 : `settings`

![q2_q3](img/q2_q3.png)

`settings` est un dictionnaire Python à 5 clés. Il contient les hyperparamètres de GPT-2 small, lus dans le fichier `hparams.json` :

```
{'n_vocab': 50257, 'n_ctx': 1024, 'n_embd': 768, 'n_head': 12, 'n_layer': 12}
```

| Clé | Valeur | Sens |
|---|---|---|
| `n_vocab` | 50257 | taille du vocabulaire |
| `n_ctx` | 1024 | longueur maximale du contexte |
| `n_embd` | 768 | dimension des embeddings |
| `n_head` | 12 | têtes d'attention par bloc |
| `n_layer` | 12 | nombre de blocs Transformer |

### Question 3 : `params`

`params` est aussi un dictionnaire, mais il contient les poids du modèle sous forme de tableaux numpy. Il a 5 clés :

| Clé | Type | Forme | Contenu |
|---|---|---|---|
| `wte` | ndarray | (50257, 768) | embeddings des tokens |
| `wpe` | ndarray | (1024, 768) | embeddings des positions |
| `g` | ndarray | (768,) | gain de la LayerNorm finale |
| `b` | ndarray | (768,) | biais de la LayerNorm finale |
| `blocks` | list | 12 éléments | un dictionnaire par bloc Transformer |

Chaque élément de `blocks` est un dictionnaire imbriqué avec la même structure :

```
attn/c_attn   w (768, 2304)  b (2304,)   -> projections Q, K, V concaténées (3 x 768)
attn/c_proj   w (768, 768)   b (768,)    -> projection de sortie de l'attention
ln_1, ln_2    g (768,)       b (768,)    -> les deux LayerNorm du bloc
mlp/c_fc      w (768, 3072)  b (3072,)   -> première couche du feed-forward (4 x 768)
mlp/c_proj    w (3072, 768)  b (768,)    -> deuxième couche du feed-forward
```

On retrouve dans les formes les valeurs de `settings` : 768 pour la dimension, 12 blocs, 50257 tokens et 1024 positions.

### Question 4 : `model_config`

`GPTModel` attend un `cfg` avec 7 clés : `vocab_size`, `context_length`, `emb_dim`, `n_heads`, `n_layers`, `drop_rate` et `qkv_bias`. `settings` n'est pas directement utilisable. Les informations sont les mêmes mais les noms de clés sont ceux d'OpenAI, et `drop_rate` et `qkv_bias` n'y figurent pas. On fait donc la correspondance à la main :

| `settings` | `model_config` |
|---|---|
| `n_vocab` | `vocab_size` |
| `n_ctx` | `context_length` |
| `n_embd` | `emb_dim` |
| `n_head` | `n_heads` |
| `n_layer` | `n_layers` |
| (absent) | `drop_rate` = 0.1 |
| (absent) | `qkv_bias` = True |

`qkv_bias` doit valoir `True` car les poids d'OpenAI contiennent un biais pour Q, K et V (`c_attn/b`, de taille 2304). Sans lui, `load_weights_into_gpt` n'aurait nulle part où charger ces valeurs.

```
{'vocab_size': 50257, 'context_length': 1024, 'emb_dim': 768, 'n_heads': 12, 'n_layers': 12, 'drop_rate': 0.1, 'qkv_bias': True}
GPT-2 Model Loaded and Configured successfully!
```

## Préparation des données

```
Total samples loaded: 5572
Train size: 4457
Test size: 1115
```

### Question 5.1 : pourquoi `df.sample(frac=1, random_state=123)`

`frac=1` tire 100 % des lignes dans un ordre aléatoire, ce qui revient à mélanger le dataset avant de le couper en 80/20. Le fichier d'origine peut avoir un ordre (par date, par source, etc.). Sans mélange, le train et le test pourraient ne pas contenir le même genre de messages. `random_state=123` fixe ce mélange pour que le découpage soit le même à chaque exécution, ce qui rend les résultats reproductibles.

### Question 5.2 : distribution des classes

![q5_2](img/q5_2.png)

| | ham | spam | % spam |
|---|---|---|---|
| Train | 3860 | 597 | 13,4 % |
| Test | 965 | 150 | 13,5 % |

Les classes sont déséquilibrées : il y a environ 6,5 messages normaux pour un spam dans le train. Les proportions sont les mêmes dans le train et dans le test, ce qui confirme que le mélange a bien fonctionné.

Ce déséquilibre peut poser problème pendant le fine-tuning. Le modèle voit surtout des ham, donc il peut apprendre à répondre « ham » presque tout le temps. Un modèle qui ne détecte aucun spam aurait déjà 86,5 % d'accuracy sur le test. L'accuracy globale n'est donc pas suffisante pour juger le modèle, il faut aussi regarder l'accuracy sur les spams. Le code fourni compense ce problème en donnant un poids plus fort aux spams dans la loss (`pos_weight` = 3860 / 597 ≈ 6,47).

### Question 6 : DataLoaders

```python
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
```

```
Input batch shape: torch.Size([16, 120])
Target batch shape: torch.Size([16])
```

Chaque batch contient 16 messages de 120 tokens (tronqués ou complétés avec le token de padding 50256), et un label par message. On mélange le train à chaque epoch pour que le modèle ne voie pas les exemples toujours dans le même ordre. Le test n'est pas mélangé, l'ordre n'y a pas d'importance.

### Question 7 : nombre de batches

Le train set est utilisé en entier (4457 messages), sans sous-échantillonnage.

```
Train : 4457 exemples -> 279 batches
Test  : 1115 exemples -> 70 batches
```

4457 / 16 = 278,6. Il y a donc 278 batches complets et un dernier batch de 9 messages, soit 279 batches par epoch. Pour le test, on obtient 70 batches, dont le dernier contient 11 messages.

## Fine-tuning

### Question 8 : nouvelle tête de sortie

![q8](img/q8.png)

```
Original output head: Linear(in_features=768, out_features=50257, bias=False)
New output head: Linear(in_features=768, out_features=2, bias=True)
Paramètres entraînables : 3,074 / 124,441,346 (0.002 %)
```

**8.1** `num_classes = 2`, une sortie pour ham (0) et une pour spam (1).

**8.2** La tête d'origine projette le vecteur de 768 dimensions vers les 50257 tokens du vocabulaire, pour prédire le mot suivant. La nouvelle tête projette ce même vecteur vers seulement 2 scores, un par classe. Elle est créée de zéro avec des poids aléatoires (seed 42), c'est donc elle qui doit apprendre la tâche.

**8.3** On gèle les couches internes (`requires_grad = False`) pour que les poids pré-entraînés de GPT-2 ne soient pas modifiés pendant le fine-tuning. Ces couches savent déjà représenter du texte anglais, on veut garder cette connaissance et seulement apprendre à l'utiliser pour classer. Il y a aussi un gain pratique : seuls 3074 paramètres sur 124 millions sont mis à jour, ce qui rend l'entraînement beaucoup plus rapide et moins gourmand en mémoire. Enfin, avec peu de données (4457 messages), entraîner tout le modèle risquerait de le faire surapprendre ou d'abîmer ce qu'il a appris au départ.

Les 3074 paramètres entraînables se décomposent ainsi : 768 × 2 + 2 = 1538 pour la nouvelle tête, et 768 + 768 = 1536 pour la LayerNorm `norm2` du dernier bloc Transformer.

### Question 9 : boucle d'entraînement

```python
optimizer.zero_grad()                                   # 9.1
loss = torch.nn.functional.cross_entropy(
    last_token_logits, targets, weight=class_weights)   # 9.2
loss.backward()                                         # 9.3
optimizer.step()                                        # 9.4
train_acc, train_spam_acc = calc_accuracy(train_loader, model, device)  # 9.5
test_acc, test_spam_acc = calc_accuracy(test_loader, model, device)
```

J'ai aussi changé la ligne `device` pour utiliser le GPU du Mac (`mps`) quand il est disponible.

Paramètres : train complet (4457 messages), `batch_size=16`, 3 epochs, AdamW avec `lr=5e-5` et `weight_decay=0.1`. L'entraînement a pris 21,8 minutes sur `mps`.

### Question 10 : évolution de la loss

![q10_loss](img/q10_loss.png)

![q10_acc](img/q10_acc.png)

| Epoch | Loss moyenne | Train acc | Train spam | Test acc | Test spam |
|---|---|---|---|---|---|
| 1 | 0,856 | 84,03 % | 63,99 % | 85,83 % | 69,33 % |
| 2 | 0,485 | 95,89 % | 82,24 % | 95,87 % | 82,67 % |
| 3 | 0,319 | 96,99 % | 93,13 % | 96,86 % | 94,67 % |

Oui, le modèle apprend. La loss part d'environ 1,5 au début et descend à environ 0,3 à la fin de la troisième epoch. La loss moyenne est divisée par plus de 2,5 entre l'epoch 1 et l'epoch 3. La loss d'un batch à l'autre est très bruitée, parce que chaque batch ne contient que 16 messages et parfois un ou deux spams seulement. Avec la pondération, chaque spam mal classé fait donc monter fortement la loss du batch. La moyenne glissante montre quand même une baisse régulière.

Après la première epoch, l'accuracy globale (85,8 % en test) est en-dessous des 86,5 % qu'on aurait en répondant toujours « ham », et seulement 69 % des spams sont détectés. À la fin, le modèle atteint 96,9 % en test et détecte 94,7 % des spams. C'est surtout la détection des spams qui progresse.

Les résultats sur le train et sur le test restent très proches, donc il n'y a pas de surapprentissage. La loss baisse encore à la fin de l'epoch 3, ce qui laisse penser que quelques epochs de plus amélioreraient encore le modèle.

### Question 11 : variation des paramètres

Chaque expérience repart de GPT-2 pré-entraîné avec une tête neuve (seed 42). Un seul paramètre change par rapport à l'entraînement de base (lr = 5e-5, train complet, 3 epochs).

![q11](img/q11.png)

La courbe de l'entraînement de base n'est pas visible parce qu'elle est exactement recouverte par celle de C : les 3 premières epochs de C donnent les mêmes valeurs à la quatrième décimale près, ce qui confirme que le seed rend l'entraînement reproductible.

| Expérience | Epochs | Loss moy. dernière epoch | Test acc | Test spam |
|---|---|---|---|---|
| Base : lr = 5e-5, 4457 messages | 3 | 0,319 | 96,86 % | 94,67 % |
| A : lr = 5e-4 | 3 | 0,084 | 98,74 % | 98,67 % |
| B : 1000 messages | 3 | 0,720 | 77,40 % | 48,67 % |
| C : 6 epochs | 6 | 0,166 | 97,94 % | 96,67 % |

```
[lr=0.0005, size=4457] Epoch 1: loss moy 0.3089 | Train 97.94% (Spam 97.15%) | Test 98.21% (Spam 97.33%)
[lr=0.0005, size=4457] Epoch 3: loss moy 0.0840 | Train 98.63% (Spam 98.16%) | Test 98.74% (Spam 98.67%)
[lr=5e-05, size=1000] Epoch 3: loss moy 0.7201 | Train 75.80% (Spam 42.14%) | Test 77.40% (Spam 48.67%)
[lr=5e-05, size=4457] Epoch 6: loss moy 0.1661 | Train 97.82% (Spam 95.48%) | Test 97.94% (Spam 96.67%)
```

**A, learning rate 10 fois plus grand.** C'est la meilleure configuration. Après une seule epoch, le modèle fait déjà mieux (98,2 % en test, 97,3 % des spams) que l'entraînement de base après 6 epochs. On n'observe pas d'instabilité : seuls 3074 paramètres sont entraînés, et le pas de 5e-5 était simplement trop petit pour eux.

**B, train réduit à 1000 messages.** Le modèle reste en dessous de la baseline « toujours ham » (77,4 % contre 86,5 %) et ne détecte que la moitié des spams. Avec 63 batches par epoch, il n'a fait que 189 mises à jour en tout, moins qu'une seule epoch sur le train complet (279). Il voit aussi seulement environ 140 spams différents. La loss baisse encore à la fin, donc le modèle n'a pas fini d'apprendre.

**C, 6 epochs.** La loss continue de baisser (0,319 à 0,166), mais l'accuracy globale plafonne autour de 97,8 % dès l'epoch 4. Les epochs supplémentaires améliorent surtout la détection des spams (94,7 % à 96,7 %). Train et test restent proches, il n'y a toujours pas de surapprentissage.

Avec ce learning rate, c'est le nombre de mises à jour qui limite l'apprentissage. Augmenter le learning rate est le moyen le plus efficace de le compenser, bien plus qu'ajouter des epochs. Réduire les données fait l'inverse et dégrade fortement les résultats.

### Question 12 : test sur mes propres textes

Modèle utilisé : l'entraînement de base (lr = 5e-5, train complet, 3 epochs).

![q12](img/q12.png)

```
SPAM      <- Congratulations! You have won a $1000 Walmart gift card. Click here to claim your prize now!
NOT SPAM  <- Hey, are we still meeting for lunch tomorrow at noon?
SPAM      <- URGENT: your account has been suspended. Call 0800 123 456 to verify your details.
NOT SPAM  <- Can you send me the slides from today's lecture? Thanks!
SPAM      <- Free entry! Text WIN to 80086 for a chance to win tickets
NOT SPAM  <- I won the match yesterday, free tonight if you want to celebrate
```

Les 6 messages sont bien classés. Les trois spams ont des formes différentes (faux gain, fausse alerte de compte, concours par SMS) et sont tous détectés. Le dernier message était un piège : il contient « won » et « free », des mots fréquents dans les spams, mais le modèle le classe correctement comme normal. Il ne se contente donc pas de repérer des mots-clés, il tient compte du sens général du message, ce que permettent les représentations apprises par GPT-2 pendant son pré-entraînement. Six exemples restent toutefois trop peu pour en tirer une conclusion générale.
