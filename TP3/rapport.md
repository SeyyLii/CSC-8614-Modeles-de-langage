# TP3 : LoRA, fine-tuning efficace de GPT-2 (CSC 8614)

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

**Seed :** `RANDOM_STATE = 42`, utilisé pour `torch.manual_seed` et pour l'échantillonnage du dataset (`random_state`).

---

## Implémentation de LoRA

### Exercice 1 : `LoRALayer`

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Mêmes dimensions que dans la formule : A (r x d_in), B (d_out x r)
        self.A = nn.Parameter(torch.empty(rank, in_dim))   # in_dim -> rank
        self.B = nn.Parameter(torch.empty(out_dim, rank))  # rank -> out_dim

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))   # A aléatoire
        nn.init.zeros_(self.B)                             # B à zéro

    def forward(self, x):
        # (..., in_dim) -> (..., rank) -> (..., out_dim), puis facteur alpha / r
        return (x @ self.A.T @ self.B.T) * self.scaling
```

A et B sont des `nn.Parameter`, ce qui permet à PyTorch de les entraîner. Leurs formes suivent la formule du cours : A projette l'entrée de dimension `in_dim` vers un petit espace de dimension `rank`, puis B la ramène vers `out_dim`.

A est initialisée aléatoirement, de la même façon que les poids d'un `nn.Linear`. B est initialisée à zéro, donc le produit B·A est nul au départ et la couche ne modifie pas encore le modèle. L'entraînement part ainsi exactement du GPT-2 pré-entraîné. Si A et B étaient toutes les deux nulles, les gradients de l'une dépendraient de l'autre et resteraient nuls, d'où l'initialisation aléatoire de A.

Dans le `forward`, on calcule `x @ A.T` puis `@ B.T` sans jamais construire la matrice complète B·A (768 × 768). Le facteur `alpha / rank` règle l'intensité de la mise à jour. Il permet de changer le rang sans devoir réajuster le learning rate.

Vérification avec `in_dim = out_dim = 768`, `rank = 8`, `alpha = 16` :

```
A : (8, 768) | B : (768, 8) | scaling : 2.0
Sortie : (2, 10, 768) | max |sortie| à l'init : 0.0
Paramètres LoRA : 12288 vs nn.Linear(768, 768) : 590592
```

La sortie est bien nulle à l'initialisation. Pour une couche 768 × 768, LoRA de rang 8 ajoute 2 × 8 × 768 = 12 288 paramètres, environ 48 fois moins que la couche elle-même.

### Exercice 2 : `LinearWithLoRA`

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer  # couche d'origine W0, qui sera gelée
        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha,
        )

    def forward(self, x):
        # h = W0 x + (alpha / r) B A x
        return self.linear(x) + self.lora(x)
```

Le wrapper garde la couche d'origine telle quelle et ajoute à côté une `LoRALayer` aux mêmes dimensions d'entrée et de sortie. Les deux chemins reçoivent le même `x` et on additionne leurs sorties, ce qui correspond à la formule h = W₀x + (α/r)·BAx. La couche d'origine n'est pas modifiée : seule la petite correction apprise par LoRA s'y ajoute.

```
Test Passed: Wrapper acts identically to original layer at initialization.
```

Comme B est nulle au départ, le wrapper donne exactement la même sortie que la couche d'origine.

### Exercice 3 : `replace_linear_with_lora`

```python
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            if name == "out_head":          # on garde la tête de sortie intacte
                continue
            new_layer = LinearWithLoRA(module, rank, alpha)
            setattr(model, name, new_layer) # remplace la couche dans son parent
        else:
            replace_linear_with_lora(module, rank, alpha)  # descente dans les sous-modules
```

La fonction parcourt les enfants directs d'un module. Si un enfant est un `nn.Linear`, on l'enveloppe dans un `LinearWithLoRA` et on le remet au même endroit avec `setattr`, sous le même nom. Sinon, on rappelle la fonction sur cet enfant pour descendre dans les blocs Transformer, l'attention et le feed-forward. `setattr` marche aussi dans un `nn.Sequential`, où les noms sont "0", "1", "2". La tête `out_head` est ignorée parce que c'est une projection vers les 50 257 tokens, et qu'elle sera de toute façon remplacée pour la classification.

### Exercice 4 : `freeze_and_activate_lora`

```python
def freeze_and_activate_lora(model):
    for param in model.parameters():          # tout est gelé
        param.requires_grad = False
    for module in model.modules():            # sauf A et B des couches LoRA
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True
```

On commence par tout geler, y compris les poids d'origine qui sont à l'intérieur des `LinearWithLoRA`. On parcourt ensuite tous les modules et on rend entraînables uniquement les matrices A et B. `model.modules()` parcourt déjà tout l'arbre, il n'y a donc pas besoin de récursion ici.

## Résultat de l'injection

![q1_q2](img/q1_q2.png)

### Question 1 : structure avant / après

Oui, il y a une différence. Avant, les couches de l'attention (`W_query`, `W_key`, `W_value`, `out_proj`) et du feed-forward (`layers.0`, `layers.2`) sont des `Linear`. Après, elles sont toutes devenues des `LinearWithLoRA`, qui contiennent la couche d'origine (`linear`) et la `LoRALayer` (`lora`). On retrouve bien la classe définie à l'exercice 2. Le reste du bloc ne change pas : LayerNorm, GELU et Dropout ne sont pas des couches linéaires.

### Question 2 : nombre de paramètres

```
trainable params: 1,327,104 || all params: 164,364,288 || trainable%: 0.81%
```

Seuls 0,81 % des paramètres sont entraînables. Le calcul tombe juste, avec 6 couches LoRA de rang 8 par bloc :

| Couches | Paramètres LoRA r × (d_in + d_out) |
|---|---|
| W_query, W_key, W_value, out_proj (768 → 768) | 4 × 8 × (768 + 768) = 49 152 |
| feed-forward 768 → 3072 et 3072 → 768 | 2 × 8 × (768 + 3072) = 61 440 |
| Total par bloc | 110 592 |
| Total pour 12 blocs | 1 327 104 |

Le total de 164 M est plus élevé que les 124 M habituels de GPT-2 small, pour deux raisons. Ici, `out_head` est une matrice séparée de 50 257 × 768 ≈ 38,6 M paramètres, alors qu'OpenAI la partage avec les embeddings. Et LoRA ajoute 1,3 M paramètres. Sans LoRA, le modèle compte 163 037 184 paramètres.

### Vérification des gradients

```
Parameters with gradients: 144
Frozen parameters correctly without gradients: 197
SUCCESS: Gradients are flowing correctly only into LoRA parameters.
```

Après un backward sur des données factices, seuls les 144 tenseurs LoRA reçoivent un gradient (12 blocs × 6 couches × A et B). Les 197 tenseurs gelés n'en ont aucun : embeddings, poids et biais d'origine, LayerNorm et `out_head`. Le gel fonctionne donc comme prévu.

## Classification de spams avec LoRA

### Données

Le dataset est rééquilibré : on garde les 747 spams et on tire au hasard 747 ham (`random_state=42`), puis on mélange et on coupe en 80/20.

| | Total | ham | spam | Batches (taille 8) |
|---|---|---|---|---|
| Train | 1195 | 583 | 612 | 149 (`drop_last=True`) |
| Test | 299 | 164 | 135 | 38 |

Avec des classes à peu près équilibrées, on n'a plus besoin de pondérer la loss comme au TP2. Une accuracy de 50 % correspond au hasard. Les messages sont complétés jusqu'à 256 tokens, alors qu'ils en font environ 30 en moyenne et au plus 137.

La nouvelle tête `Linear(768, 2)` remplace `out_head` (seed 42). Le modèle tourne sur le GPU du Mac (`mps`).

### Question 3 : paramètres entraînables avec la tête de classification

```
Avant :  trainable params: 1,327,104 || all params: 164,364,288 || trainable%: 0.81%
Après :  trainable params: 1,328,642 || all params: 125,768,450 || trainable%: 1.06%
```

Il y a deux changements. Le nombre de paramètres entraînables augmente de 1538, ce qui correspond exactement à la nouvelle tête : 768 × 2 poids + 2 biais. Le nombre total de paramètres baisse fortement, de 38,6 M, parce que l'ancienne tête vers le vocabulaire (768 × 50 257, sans biais) a été remplacée par cette petite tête à 2 sorties.

Le pourcentage passe donc de 0,81 % à 1,06 %. Ce n'est pas qu'on entraîne beaucoup plus de paramètres, c'est surtout que le total a diminué. La tête de classification est entraînée en entier, sans LoRA : elle part de zéro et doit apprendre la tâche.

### Question 4 : évolution de la loss et accuracy

Entraînement : 1 epoch, AdamW avec lr = 5e-4, batches de 8, LoRA r = 8 et α = 16. Il a duré 513 s (8,5 min) sur `mps`.

![q4_loss](img/q4_loss.png)

```
Epoch 1 Finished | Avg Loss: 0.1948 | Acc: 92.20% | Time: 513.49s
Loss moyenne 10 premiers batches : 1.0005
Loss moyenne 10 derniers batches : 0.0593
Loss moyenne 2e moitié de l'epoch : 0.0805
```

La loss baisse très vite. Elle part d'environ 1,0 sur les 10 premiers batches, passe sous 0,2 vers le batch 40, puis reste autour de 0,05 à 0,1 jusqu'à la fin. Au départ, elle est plus haute que ln 2 ≈ 0,69, la valeur d'un classifieur qui répondrait au hasard. La tête est initialisée aléatoirement et les vecteurs de GPT-2 ont de grandes valeurs, donc les premières prédictions sont fausses avec beaucoup de confiance.

La courbe garde des pics jusqu'à la fin. Un batch ne contient que 8 messages. Il suffit d'un message mal classé avec assurance pour faire monter la loss du batch à environ 0,5, alors que les autres sont presque à 0. Ces pics viennent donc de quelques messages difficiles, pas d'un entraînement instable.

L'accuracy de 92,2 % est raisonnable, mais elle sous-estime le modèle final. C'est une moyenne calculée pendant l'epoch, qui compte aussi les premiers batches où le modèle n'avait encore rien appris. Pour une tâche assez simple, avec des classes équilibrées et un modèle pré-entraîné, il est cohérent d'atteindre ce niveau en une seule epoch.

### Question 5 : accuracy sur le test

![q5](img/q5.png)

```
Train Set Accuracy (modèle final, mode eval): 97.90%
Test Set Accuracy: 95.65%
```

L'accuracy sur le test est de 95,65 %, soit 13 erreurs sur 299 messages. Le prof obtenait plus de 97 %. L'écart correspond à 4 messages : avec un test aussi petit, chaque message pèse 0,33 %, et ce genre de différence peut venir simplement du seed.

Pour comparer avec le train, il faut évaluer le modèle final dans les mêmes conditions, en mode eval et sans dropout. On obtient alors 97,90 % sur le train contre 95,65 % sur le test. L'écart de 2,3 points est faible : le modèle généralise bien et ne surapprend presque pas. Les 92,2 % affichés pendant l'entraînement étaient plus bas que le test uniquement parce qu'ils étaient calculés au fil de l'epoch.

Par rapport au TP2, où seule la tête et une LayerNorm étaient entraînées, LoRA atteint un niveau comparable en une seule epoch au lieu de trois. Il entraîne pourtant 1,06 % des paramètres, ce qui reste très peu. Les deux résultats ne sont cependant pas directement comparables : ici le dataset est équilibré et le test est plus petit.

### Question 6 : test sur de nouveaux textes

![q6](img/q6.png)

| Message | Prédiction | Confiance |
|---|---|---|
| There is a big cash prize for you, call immediately. | SPAM | 0,99 |
| Hey, are we still meeting for lunch tomorrow? | HAM | 0,97 |
| Congratulations! You have won a $1000 Walmart gift card... | SPAM | 1,00 |
| URGENT: your account has been suspended. Call 0800 123 456... | SPAM | 1,00 |
| Can you send me the slides from today's lecture? Thanks! | HAM | 0,64 |
| I won the match yesterday, free tonight if you want to celebrate | HAM | 0,58 |

Les 6 messages sont bien classés, comme au TP2 avec les mêmes textes. La confiance apporte une information en plus. Le modèle est presque certain pour les spams. Il est moins sûr pour certains messages normaux : 0,64 pour la demande de slides, et 0,58 pour le message piège qui contient « won » et « free ». Pour ce dernier, la décision est juste, mais elle est proche de 50/50, ce qui montre que ces mots poussent le modèle vers « spam ».

Le dataset équilibré peut expliquer une partie de cette hésitation. Le modèle a vu autant de spams que de ham, alors que les vrais SMS sont à 87 % normaux. Il est donc moins prudent avant de répondre « spam » que le modèle du TP2, qui avait été entraîné sur la distribution réelle.
