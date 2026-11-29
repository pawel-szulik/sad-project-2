import sklearn.decomposition as decomposition
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import src.config as config

def pca_fit(data: pd.DataFrame, index=None) -> tuple[decomposition.PCA, pd.DataFrame]:
    pca = decomposition.PCA()
    scores = pca.fit_transform(data)
    cols = [f'PC{i+1}' for i in range(pca.n_components_)]
    return pca, pd.DataFrame(scores, columns=cols, index=index)

def pca_explained_variance_table(pca: decomposition.PCA) -> pd.DataFrame:
    return pd.DataFrame({
        'Explained Variance': pca.explained_variance_.round(3),
        'Explained Variance Ratio': (pca.explained_variance_ratio_ * 100).round(2),
        'Cumulative Explained Variance Ratio': (pca.explained_variance_ratio_.cumsum() * 100).round(2)
    }, index=[f'PC{i+1}' for i in range(pca.n_components_)])

def scree_plot(pca: decomposition.PCA):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, pca.n_components_ + 1), pca.explained_variance_ratio_, marker='o', linestyle='--')
    plt.title('Wykres osypiska')
    plt.xlabel('Główne Składowe (PC)')
    plt.ylabel('Udział Wyjaśnionej Wariancji')
    plt.xticks(range(1, pca.n_components_ + 1))
    plt.grid()
    plt.show()

def loadings(pca: decomposition.PCA, feature_names: list[str], n_components: int = None) -> pd.DataFrame:
    if n_components is None:
        n_components = pca.n_components_
    values = (pca.components_[:n_components].T * np.sqrt(pca.explained_variance_[:n_components])).round(2)
    return pd.DataFrame(values, columns=[f'PC{i+1}' for i in range(n_components)], index=feature_names)

def plot_scores(pca: decomposition.PCA, scores: pd.DataFrame, groups, n_labels: int = 10, n_center: int = 5, n_left: int = 4):
    ratio = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=120)

    sns.scatterplot(
        x=scores['PC1'], y=scores['PC2'], hue=np.asarray(groups),
        palette='tab10', s=75, alpha=0.85, edgecolor='white', linewidth=0.6, ax=ax,
    )
    ax.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    ax.axvline(0, color='grey', linestyle='--', linewidth=0.8)

    dist = np.hypot(scores['PC1'], scores['PC2'])
    outer = dist.nlargest(n_labels).index.union(scores['PC1'].nsmallest(n_left).index)
    for name in outer:
        ax.annotate(name, (scores.loc[name, 'PC1'], scores.loc[name, 'PC2']),
                    xytext=(4, 4), textcoords='offset points', fontsize=8)
    for name in dist.nsmallest(n_center).index:
        ax.annotate(name, (scores.loc[name, 'PC1'], scores.loc[name, 'PC2']),
                    xytext=(4, 4), textcoords='offset points', fontsize=8, color='dimgrey', style='italic')

    ax.set_title('Wykres wyników PCA', fontsize=13, fontweight='bold', pad=14)
    ax.set_xlabel(f'PC1 – natężenie zabójstw ({ratio[0]:.1f}%)')
    ax.set_ylabel(f'PC2 – rozwój społ.-gosp. i dostęp do broni ({ratio[1]:.1f}%)')
    ax.legend(title='Region', fontsize=8.5, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    plt.show()

def biplot(pca: decomposition.PCA, scores: pd.DataFrame, loadings_df: pd.DataFrame, groups,
           k: float = None):
    ratio = pca.explained_variance_ratio_ * 100
    load = loadings_df[['PC1', 'PC2']]
    if k is None:
        k = scores[['PC1', 'PC2']].abs().max().max() / load.abs().max().max()

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=120)
    sns.scatterplot(
        x=scores['PC1'], y=scores['PC2'], hue=np.asarray(groups),
        palette='tab10', s=60, alpha=0.4, edgecolor='white', linewidth=0.6, ax=ax,
    )
    ax.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    ax.axvline(0, color='grey', linestyle='--', linewidth=0.8)

    for var, (l1, l2) in load.iterrows():
        ax.annotate('', xy=(k * l1, k * l2), xytext=(0, 0),
                    arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
        ax.text(k * l1 * 1.1, k * l2 * 1.1, config.SHORT_NAMES.get(var, var),
                fontsize=9, fontweight='bold', ha='center', va='center')

    ax.set_title(f'Biplot PC1–PC2 (wektory zmiennych przeskalowane ×4)',
                 fontsize=13, fontweight='bold', pad=14)
    ax.set_xlabel(f'PC1 – natężenie zabójstw ({ratio[0]:.1f}%)')
    ax.set_ylabel(f'PC2 – rozwój społ.-gosp. i dostęp do broni ({ratio[1]:.1f}%)')
    ax.legend(title='Region', fontsize=8, title_fontsize=9, loc='lower right', frameon=True, facecolor='white')
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    fig.tight_layout()
    plt.show()
    