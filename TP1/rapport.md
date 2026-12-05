# TP1 : Modèles de langage (CSC 8614)

**Nom :** BELKHIR Ilyes

**Environnement**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

| | Version |
|---|---|
| OS | macOS 26.6.1 (arm64) |
| Python | 3.14.6 |
| transformers | 5.26.0 |
| torch | 2.15.0 |
| plotly | 7.2.0 |
| scikit-learn | 1.9.1 |

pandas a dû être ajouté en plus : plotly express en a besoin quand on lui passe des tableaux numpy au lieu d'un DataFrame.

**Seed :** 42 au début du script de génération, puis seeds 1 à 5 pour les tirages en sampling (5.c à 5.e).

---

## Exercice 2 : Tokenizer GPT-2

### 2.a

![ex2a](img/ex2a.png)

```
['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
```

Le `Ġ` correspond à l'espace qui précède le mot. Du coup `" world"` et `"world"` sont deux tokens différents avec deux IDs différents, et on peut retrouver le texte exact au décodage. `Art` n'a pas de `Ġ` parce qu'il est en début de phrase, et `!` non plus parce qu'il est collé au mot d'avant.

### 2.b

![ex2b](img/ex2b.png)

```
Token IDs: [8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Décodage | ID | Remarque |
|---|---|---|
| `'Art'` | 8001 | début de phrase, pas d'espace |
| `'ificial'` | 9542 | suite de « Artificial », pas d'espace |
| `' intelligence'` | 4430 | mot entier avec son espace |
| `' is'` | 318 | mot très fréquent, ID bas |
| `' met'` | 1138 | début de « metamorphosing » |
| `'amorph'` | 37670 | fragment rare, ID élevé |
| `'osing'` | 2752 | suffixe |
| `' the'` | 262 | un des tokens les plus fréquents |
| `' world'` | 995 | mot entier |
| `'!'` | 0 | ponctuation, premier ID du vocabulaire |

Un token, c'est le morceau de texte (une chaîne de caractères). Le token ID, c'est son numéro dans le vocabulaire de 50 257 entrées. Le modèle ne voit que les IDs, qui servent d'index dans la matrice d'embeddings.

### 2.c

Ce que je remarque sur les sorties :

1. Les mots courants restent entiers : `Ġthe`, `Ġworld`, `Ġis` et même `Ġintelligence`. Ils sont assez fréquents dans le corpus pour que le BPE ait fusionné toutes leurs lettres.
2. Les mots plus rares sont coupés en morceaux qu'on retrouve ailleurs. `metamorphosing` donne `Ġmet` + `amorph` + `osing`, et `osing` sert aussi pour closing, losing, etc. Même `Artificial` est coupé (`Art` + `ificial`) parce qu'en début de phrase il n'a pas d'espace devant, et la version sans espace est moins fréquente que `Ġartificial`.
3. La ponctuation a ses propres tokens (`!` = 0), séparés du mot.
4. Les espaces ne sont jamais seuls, ils sont toujours intégrés au token qui suit.

Ça colle avec l'idée du BPE : on part des octets et on fusionne les paires les plus fréquentes. Les mots fréquents finissent en un seul token, les mots rares se décomposent en fragments qui reviennent souvent (préfixes, suffixes, racines).

### 2.d

![ex2d](img/ex2d.png)

```
['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken', 'ization', 'Ġto', 'Ġprocess', 'Ġunusual', 'Ġwords', 'Ġlike', 'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']
```

`antidisestablishmentarianism` donne **5 sous-tokens** : `Ġant` | `idis` | `establishment` | `arian` | `ism`.

Le mot n'existe pas en un seul morceau dans le vocabulaire, il est beaucoup trop rare. Le tokenizer le reconstruit avec des fusions qu'il a apprises sur d'autres mots. `establishment` est assez courant pour être un token entier, et `arian` et `ism` sont des suffixes anglais très productifs (vegetarian, capitalism…). Le découpage ne suit pas parfaitement la morphologie (`ant` + `idis` au lieu de `anti` + `dis`), parce que le BPE se base sur la fréquence et pas sur le sens. Aucun mot n'est jamais « inconnu » pour GPT-2, il coûte juste plus de tokens. On voit la même chose pour les sigles : `GPT` → `G` + `PT`, `BPE` → `ĠB` + `PE`.

---

## Exercice 3 : Encodages positionnels

### 3.a

![ex3](img/ex3.png)

```
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
```

La matrice a une ligne par position (1024) et une colonne par dimension d'embedding (768). Chaque position a donc un vecteur de 768 valeurs appris pendant l'entraînement, de la même taille que l'embedding d'un token. Les deux vecteurs sont additionnés en entrée du modèle.

`n_positions = 1024` est la taille maximale du contexte. GPT-2 ne peut pas traiter plus de 1024 tokens d'un coup, puisqu'il n'existe aucun vecteur appris pour la position 1024 et au-delà. Pour un texte plus long, il faut tronquer ou faire glisser une fenêtre.

### 3.b (positions 0-50)

![positions 0-50](img/ex3b.png)

Variance expliquée par les 2 premières composantes : 51,3 % + 34,1 % = 85,4 %.

La position 0 est complètement à l'écart, en haut à gauche, loin de toutes les autres. C'est probablement parce que le premier token est un cas à part : il n'a aucun contexte et le modèle l'utilise souvent comme point d'attention « par défaut ». Les positions 1 à 49 forment une courbe régulière et ordonnée, chaque position est proche de ses voisines. Personne n'a imposé cette continuité au modèle, il l'a apprise. Les premiers points sont assez espacés, puis ils se tassent à partir de 35-40 environ.

Les vecteurs sont en 768 dimensions, on ne peut pas les afficher tels quels. La PCA cherche les deux directions où les points varient le plus et projette dessus. Ici ces deux axes gardent 85 % de la variance, donc l'image est assez fidèle.

### 3.c (positions 0-200)

![positions 0-200](img/ex3c.png)

Variance expliquée : 53,5 % + 29,1 % = 82,6 %.

Avec 200 positions, la courbe devient un grand arc presque circulaire, parcouru dans l'ordre. La position 0 paraît moins isolée, mais c'est surtout parce que la PCA est recalculée sur 200 points et que les axes ne sont plus les mêmes. Le début (0 à 50) est bien lisible et étalé, alors qu'après 150 les points sont tellement serrés que les étiquettes se chevauchent.

Mon hypothèse : GPT-2 a appris tout seul un codage qui ressemble aux encodages sinusoïdaux du Transformer d'origine, avec une rotation progressive. Les positions proches restent proches, ce qui aide pour les relations locales. Les positions éloignées sont moins bien séparées, du moins sur ces deux axes. La variance captée baisse un peu quand on passe de 50 à 200 positions, donc une partie de l'information sur les positions lointaines doit se trouver dans d'autres dimensions qu'on ne voit pas ici. Il est aussi possible que les positions élevées aient été moins vues à l'entraînement et soient moins bien apprises.

---

## Exercice 4 : Probabilités et perplexité

### 4.a

![ex4a](img/ex4a.png)

```
1 'ificial'       1.920e-05
2 ' intelligence' 1.504e-01
3 ' is'           1.955e-01
4 ' fascinating'  6.504e-04
5 '.'             1.773e-01
```

GPT-2 est causal : la sortie à la position `t-1` est calculée uniquement à partir des tokens 0 à `t-1` (masque d'attention), et elle sert à prédire le token suivant. La probabilité du token `t` se lit donc dans les logits de la position `t-1`. Le premier token n'a pas de probabilité puisque rien ne le précède.

`ificial` après `Art` est très improbable (2e-5), « Art » tout seul pouvant mener à beaucoup de choses. `fascinating` est faible aussi (6,5e-4), parce que plein d'autres mots peuvent suivre « Artificial intelligence is ». Les autres tokens sont entre 15 et 20 %.

### 4.b

```
total_logp:   -23.455
avg_neg_logp:  4.691
perplexity:    108.96
```

La perplexité est l'exponentielle de la moyenne des log-probas négatives. On peut la voir comme le nombre de tokens entre lesquels le modèle hésiterait en moyenne, s'il choisissait au hasard de façon uniforme. Ici, à chaque token, GPT-2 est à peu près aussi surpris que s'il tirait parmi 109 candidats. Plus elle est basse, plus la phrase ressemble à ce qu'il a vu à l'entraînement. On fait une moyenne par token pour pouvoir comparer des phrases de longueurs différentes, et on passe par les log-probas pour ne pas multiplier des nombres minuscules (sous-flux).

### 4.c

| Phrase | log-proba totale | Perplexité |
|---|---|---|
| Artificial intelligence is fascinating. | -23,45 | **109** |
| Artificial fascinating intelligence is. | -42,16 | **4 596** |

Les tokens sont les mêmes, seul l'ordre change, et la perplexité est multipliée par plus de 40. En anglais l'adjectif se place avant le nom et la phrase ne finit pas sur « is. ». GPT-2 a vu ces régularités des millions de fois dans WebText. Avec le mauvais ordre, presque chaque transition est improbable pour lui. La perplexité mesure à quel point la phrase est typique de la distribution d'entraînement. La grammaticalité en fait partie, mais ce n'est pas une mesure du sens ni de la vérité : une phrase fausse mais bien construite aurait une perplexité basse.

### 4.d

| Phrase | Tokens | log-proba totale | Perplexité |
|---|---|---|---|
| Artificial intelligence is fascinating. | 6 | -23,45 | 109 |
| L'intelligence artificielle est fascinante. | 11 | -59,48 | **383** |
| Artificial fascinating intelligence is. | 6 | -42,16 | 4 596 |

La phrase française est entre les deux phrases anglaises. Elle est environ 3,5 fois plus « surprenante » que la bonne phrase anglaise, mais bien moins que la phrase mal ordonnée. GPT-2 a été entraîné presque uniquement sur de l'anglais, il a vu un peu de français mais pas beaucoup. Son vocabulaire BPE est fait pour l'anglais, donc le français est découpé en plus de morceaux (11 tokens au lieu de 6) et ces morceaux sont moins fréquents. La log-proba totale est très basse en partie à cause de la longueur. Une fois normalisée, la perplexité reste raisonnable : la phrase est correcte et, après les premiers tokens, le modèle « comprend » qu'il est en français et prédit mieux la suite.

### 4.e

![ex4e](img/ex4e.png)

```
' a'        1.205e-01
' the'      5.254e-02
' not'      4.324e-02
' an'       3.092e-02
' now'      2.062e-02
' one'      1.890e-02
' also'     1.880e-02
' already'  1.716e-02
' becoming' 1.606e-02
' just'     1.422e-02
```

Les propositions sont plausibles, on peut continuer la phrase avec chacune. Ce sont surtout des déterminants et des adverbes, pas de mots « de contenu » : le modèle attend une suite du type « is a … » ou « is not … ». Tous les tokens commencent par un espace, comme on l'a vu à l'exercice 2, et il n'y a pas de ponctuation dans le top 10. Le premier n'a que 12 % et les dix réunis font à peine 35 %, la distribution est très étalée. C'est pour ça que la méthode de génération change autant le résultat (exercice 5).

---

## Exercice 5 : Méthodes de génération

Prompt : `"The future of artificial intelligence is"`, `max_length=50`.

### 5.a

Seed 42, fixé avec `torch.manual_seed`. Le sampling tire des tokens au hasard. Sans seed, chaque exécution donne un texte différent et on ne peut pas comparer deux réglages ni refaire une expérience. Avec un seed fixé, la suite de nombres aléatoires est la même à chaque lancement.

### 5.b Greedy

![ex5b](img/ex5b.png)

```
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

Les 3 exécutions donnent exactement le même texte. Le greedy prend à chaque étape le token le plus probable (argmax), il n'y a aucun tirage, donc le seed n'a pas d'effet. Le texte se lit bien mais il est banal, et le « Dr. Michael S. Schoenfeld » est inventé : le modèle reproduit le format d'un article de presse.

### 5.c Sampling (T=0.7, top-k=50, top-p=0.95)

![ex5c](img/ex5c.png)

Seed 2 :
```
The future of artificial intelligence is not clear, but that could change. The early progress of AI has been largely due to the ability to do some things fairly quickly, like calculate things, but the future is not clear. The early progress of AI has
```

Seed 5 :
```
The future of artificial intelligence is uncertain. Although it has the potential to revolutionize the way we think, it may not be for good.

Advertisement

So what happens when artificial intelligence goes too far, and we get a good deal of
```

Les 5 seeds donnent 5 débuts différents (« up in the air », « not clear », « bright and bright », « very, very bright », « uncertain »), alors que le greedy donne toujours la même chose. La cohérence varie selon le tirage. Seed 5 est plutôt propre, avec même un « Advertisement » recopié des pages web. Seed 3 et seed 4 tournent en rond (« the future of the Internet of Things » trois fois, « very, very bright » répété). Le sampling ne règle donc pas à lui seul le problème des répétitions.

Rôle des paramètres :
- la **température** divise les logits avant le softmax. En dessous de 1, la distribution se concentre sur les tokens les plus probables. Au-dessus de 1, elle s'aplatit et les tokens rares ont plus de chances ;
- le **top-k** garde seulement les k tokens les plus probables (ici 50) avant le tirage ;
- le **top-p** garde le plus petit groupe de tokens dont la somme des probabilités atteint p (ici 0,95). Le nombre de candidats s'adapte : peu quand le modèle est sûr de lui, beaucoup quand la distribution est plate.

### 5.d Pénalité de répétition

![ex5d](img/ex5d.png)

Seed 1, mêmes paramètres :

Sans pénalité :
```
The future of artificial intelligence is up in the air, and the future of artificial intelligence is now about to change. For now, we're just waiting for the technology to be perfected so that we can take it to the next level.
```

Avec `repetition_penalty=2.0` :
```
The future of artificial intelligence is up in the air, and it may not be as interesting or useful to us humans. But we're going down a path where our ability for thinking about things could become less important than ever before."
```

Sans pénalité, « the future of artificial intelligence » revient une deuxième fois dès la première phrase. Avec la pénalité, plus rien ne se répète et le texte part dans une autre direction. Il y a quand même des effets de bord. La pénalité frappe tous les tokens déjà vus, y compris les mots grammaticaux dont on a besoin (« the », « of », « to »), donc le modèle se rabat sur des formulations moins naturelles comme « our ability for thinking ». La fin est aussi bizarre, avec un guillemet fermant qui n'a jamais été ouvert.

### 5.e Température 0.1 et 2.0

![ex5e](img/ex5e.png)

T = 0.1 :
```
The future of artificial intelligence is uncertain. But the future of artificial intelligence is not.

The future of artificial intelligence is not.

The future of artificial intelligence is not.

The future of artificial intelligence is not.
```

T = 2.0 :
```
The future of artificial intelligence is up in the air again in 2014 as Google unveils its new platform called MachineStory-AI called Watson from the Stanford Institute for Artificial Intelligence (SetBorg). For IBM and for everyone trying to get their heads in
```

À 0.1, on est quasiment en greedy : le modèle prend toujours le token le plus probable, tombe dans une boucle et répète la même phrase jusqu'à la limite. À 2.0, les tokens peu probables passent beaucoup plus souvent. Le texte est varié mais mélange tout : Google, Watson (qui est à IBM), Stanford, un « SetBorg » inventé, et la syntaxe commence à lâcher. Une température basse donne un texte sûr mais répétitif, une température haute donne de la variété mais le texte dérive vite. Les valeurs intermédiaires (0,7 à 1) avec top-k et top-p servent à garder un peu de diversité sans perdre le fil. Le bon réglage dépend aussi de l'usage : on veut plutôt une température basse pour du code ou des réponses factuelles, plus haute pour de l'écriture créative.

### 5.f Beam search (5 beams)

![ex5fg](img/ex5fg.png)

```
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

La première phrase est la plus propre de toutes les méthodes testées. Elle est grammaticale, complète, mais très générique. Le beam search garde les 5 meilleures séquences à chaque étape et cherche celle dont la probabilité totale est la plus haute, pas seulement le meilleur token à chaque pas comme le greedy. Il trouve donc une séquence plus probable dans son ensemble. Le problème, c'est que répéter une phrase déjà écrite devient lui aussi très probable, d'où la copie mot pour mot. Comme le greedy, c'est déterministe, et il n'y a aucune diversité.

### 5.g Nombre de beams et temps

| num_beams | Temps | Texte |
|---|---|---|
| 5 | 1,49 s | identique |
| 10 | 1,71 s | identique |
| 20 | 2,76 s | identique |

(CPU Apple Silicon, `max_length=50`, une seule mesure par réglage avec `time.perf_counter`.)

À chaque étape, le modèle doit faire un passage avant pour chaque beam, puis comparer `num_beams × 50 257` candidats pour garder les meilleurs. Le coût augmente donc avec le nombre de beams, en calcul comme en mémoire. Ici le temps n'augmente pas proportionnellement (4 fois plus de beams pour 1,85 fois plus de temps) : les beams sont traités ensemble dans un seul batch, et une partie du temps est fixe quel que soit le nombre de beams. Le texte ne change pas du tout entre 5 et 20 beams. Sur ce prompt, explorer plus de chemins coûte plus cher sans rien apporter.