from pathlib import Path
import plotly.express as px
from sklearn.decomposition import PCA
from transformers import GPT2Model

OUT = Path(__file__).parent
model = GPT2Model.from_pretrained("gpt2")

# TODO: récupérer la matrice des embeddings positionnels
position_embeddings = model.wpe.weight
print("Shape position embeddings:", position_embeddings.size())

# TODO: afficher quelques infos de config utiles
print("n_embd:", model.config.n_embd)
print("n_positions:", model.config.n_positions)

def plot_positions(n):
    # TODO: extraire les 50 premières positions (tensor -> numpy)
    positions = position_embeddings[:n].detach().cpu().numpy()
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(positions)
    print(f"[{n}] variance expliquée PCA:", pca.explained_variance_ratio_)
    fig = px.scatter(
        x=reduced[:, 0], y=reduced[:, 1],
        text=[str(i) for i in range(len(reduced))],
        color=list(range(len(reduced))),
        title=f"Encodages positionnels GPT-2 (PCA, positions 0-{n})",
        labels={"x": "PCA 1", "y": "PCA 2"},
    )
    # TODO: sauver dans TP1/positions_50.html
    fig.write_html(OUT / f"positions_{n}.html")

plot_positions(50)
plot_positions(200)