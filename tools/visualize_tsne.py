import torch
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def visualize_tsne(sd_module, save_path="tsne_distill.png"):
    data = []
    labels = []

    for key, vecs in sd_module.tsne_buffer.items():
        for v in vecs:
            v = v.detach().cpu().flatten()   # <-- flatten 추가
            data.append(v)
            labels.append(key)

    data = torch.stack(data).numpy()

    tsne = TSNE(n_components=2, perplexity=30).fit_transform(data)

    color_map = {
        "teacher": "red",
        "F1": "blue",
        "F2": "green",
        "F3": "purple",
    }
    colors = [color_map[l] for l in labels]

    plt.figure(figsize=(8,6))
    plt.scatter(tsne[:,0], tsne[:,1], c=colors, s=5)
    plt.title("TSNE - Teacher vs Student Feature Alignment")
    plt.savefig(save_path)
    print(f"[TSNE] Saved to {save_path}")