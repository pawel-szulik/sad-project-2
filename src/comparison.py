import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr


def summary_table(dist_df: pd.DataFrame, configs: dict, k: int = 5) -> pd.DataFrame:
    d_orig = squareform(dist_df.values, checks=False)
    d_orig_mat = dist_df.values.copy()
    np.fill_diagonal(d_orig_mat, np.inf)
    orig_neighbors = np.argsort(d_orig_mat, axis=1)[:, :k]

    rows = []
    for name, coords in configs.items():
        d_map = pdist(coords.values)
        d_map_scaled = d_map * (d_orig @ d_map) / (d_map @ d_map)
        stress = np.sqrt(np.sum((d_orig - d_map_scaled) ** 2) / np.sum(d_orig ** 2))

        r, _ = pearsonr(d_orig, d_map)
        rho, _ = spearmanr(d_orig, d_map)

        d_map_mat = squareform(d_map)
        np.fill_diagonal(d_map_mat, np.inf)
        map_neighbors = np.argsort(d_map_mat, axis=1)[:, :k]
        knn_acc = np.mean([len(set(a) & set(b)) / k for a, b in zip(orig_neighbors, map_neighbors)])

        rows.append({
            'Method': name,
            'Stress': round(stress, 4),
            'Pearson': round(r, 4),
            'Spearman': round(rho, 4),
            f'Top_{k}_Neighbors_Preserved': round(knn_acc, 4)
        })

    return pd.DataFrame(rows)


def plot_shepard(dist_df: pd.DataFrame, configs: dict):
    d_orig = squareform(dist_df.values, checks=False)
    n = len(configs)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5), squeeze=False)

    for ax, (name, coords) in zip(axes[0], configs.items()):
        d_map = pdist(coords.values)
        r, _ = pearsonr(d_orig, d_map)
        rho, _ = spearmanr(d_orig, d_map)

        ax.scatter(d_orig, d_map, s=8, alpha=0.3, color='steelblue')
        ax.set_title(f'{name}\nr = {r:.3f}, \u03c1 = {rho:.3f}', fontweight='bold')
        ax.set_xlabel('Original distance')
        ax.set_ylabel('2D map distance')
        ax.grid(True, linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.show()


def plot_map_comparison(coords_a: pd.DataFrame, coords_b: pd.DataFrame,
                        name_a: str = 'PCA', name_b: str = 'MDS',
                        groups=None, n_labels: int = 8):
    a = coords_a.values.astype(float).copy()
    b = coords_b.values.astype(float).copy()

    a = (a - a.mean(axis=0)) / a.std(axis=0)
    b = (b - b.mean(axis=0)) / b.std(axis=0)
    for col in range(2):
        if np.corrcoef(a[:, col], b[:, col])[0, 1] < 0:
            b[:, col] *= -1

    r_dist, _ = pearsonr(pdist(coords_a.values), pdist(coords_b.values))
    idx = coords_a.index
    shift = np.linalg.norm(a - b, axis=1)
    dist_a = squareform(pdist(a))
    dist_b = squareform(pdist(b))
    shift = np.mean(np.abs(dist_a - dist_b), axis=1)
    top = np.argsort(shift)[::-1][:n_labels]

    fig, ax = plt.subplots(figsize=(11, 7), dpi=120)
    if groups is not None:
        cats = pd.Categorical(np.asarray(groups))
        palette = sns.color_palette('tab10', len(cats.categories))
        colors = [palette[c] for c in cats.codes]
        ax.scatter(a[:, 0], a[:, 1], c=colors, s=55, alpha=0.9, edgecolor='white', linewidth=0.6)
        ax.scatter(b[:, 0], b[:, 1], c=colors, s=55, alpha=0.9, marker='^', edgecolor='white', linewidth=0.6)
        handles = [plt.Line2D([], [], marker='o', color='w', markerfacecolor=palette[i], markersize=8, label=c)
                   for i, c in enumerate(cats.categories)]
    else:
        ax.scatter(a[:, 0], a[:, 1], color='tab:blue', s=55, alpha=0.9, edgecolor='white', linewidth=0.6)
        ax.scatter(b[:, 0], b[:, 1], color='tab:orange', s=55, alpha=0.9, marker='^', edgecolor='white', linewidth=0.6)
        handles = []

    for i in top:
        ax.annotate('', xy=b[i], xytext=a[i], arrowprops={'arrowstyle': '->', 'color': 'black', 'lw': 1})
        ax.annotate(idx[i], b[i], xytext=(4, 4), textcoords='offset points', fontsize=8)

    handles += [plt.Line2D([], [], marker='o', color='w', markerfacecolor='grey', markersize=8, label=f'{name_a}'),
                plt.Line2D([], [], marker='^', color='w', markerfacecolor='grey', markersize=8, label=f'{name_b}')]
    ax.legend(handles=handles, title='Region / metoda', fontsize=8.5, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.set_title(f'{name_a} vs {name_b} (korelacja odległości r = {r_dist:.3f})',
                 fontsize=13, fontweight='bold', pad=14)
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    plt.show()