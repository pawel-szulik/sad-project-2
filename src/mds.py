import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
from sklearn.isotonic import IsotonicRegression


def distance_matrix(data: pd.DataFrame, metric: str = 'euclidean', index=None) -> pd.DataFrame:
    d = squareform(pdist(data, metric=metric))
    return pd.DataFrame(d, index=index, columns=index)


def classical_mds(dist: pd.DataFrame, n_components: int = 2) -> tuple[pd.DataFrame, np.ndarray]:
    D2 = dist.values ** 2
    n = D2.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J

    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]

    coords = eigvecs[:, :n_components] * np.sqrt(eigvals[:n_components])
    cols = [f'Dim{i+1}' for i in range(n_components)]
    return pd.DataFrame(coords, index=dist.index, columns=cols), eigvals


def nonmetric_mds(dist: pd.DataFrame, n_components: int = 2, n_init: int = 10,
                  random_state: int = 42) -> tuple[pd.DataFrame, float]:
    """Niemetryczne MDS Kruskala (odpowiednik isoMDS). Zwraca współrzędne i Stress-1."""
    model = MDS(
        n_components=n_components, metric_mds=False, metric='precomputed',
        init='random', n_init=n_init, max_iter=1000, random_state=random_state,
        normalized_stress=True,
    )
    coords = model.fit_transform(dist.values)
    cols = [f'Dim{i+1}' for i in range(n_components)]
    return pd.DataFrame(coords, index=dist.index, columns=cols), model.stress_


def plot_configuration(coords: pd.DataFrame, groups, ax=None, title: str = 'Konfiguracja MDS',
                       n_labels: int = 0, legend: bool = True):
    """Mapa 2D krajów z MDS. Podaj `ax`, żeby narysować kilka map obok siebie."""
    show = ax is None
    if show:
        fig, ax = plt.subplots(figsize=(11, 6.5), dpi=120)

    x, y = coords.columns[:2]
    sns.scatterplot(
        x=coords[x], y=coords[y], hue=np.asarray(groups),
        palette='tab10', s=60, alpha=0.85, edgecolor='white', linewidth=0.6, ax=ax, legend=legend,
    )
    ax.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    ax.axvline(0, color='grey', linestyle='--', linewidth=0.8)

    dist = np.hypot(coords[x], coords[y])
    for name in dist.nlargest(n_labels).index:
        ax.annotate(name, (coords.loc[name, x], coords.loc[name, y]),
                    xytext=(4, 4), textcoords='offset points', fontsize=8)

    ax.set_title(title, fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if legend:
        ax.legend(title='Region', fontsize=8, title_fontsize=9, loc='lower right', frameon=True, facecolor='white')
    ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if show:
        plt.tight_layout()
        plt.show()


def kruskal_stress(dist: pd.DataFrame, coords: pd.DataFrame, metric: bool = True) -> float:
    """Stress-1 Kruskala: sqrt(sum((d - d_hat)^2) / sum(d^2)), d = odległości na mapie.
    metric=True:  d_hat = oryginalne odległości,
    metric=False: d_hat = monotoniczne (izotoniczne) przekształcenie oryginalnych odległości."""
    delta = squareform(dist.values, checks=False)
    d = pdist(coords.values)
    if metric:
        d_hat = delta
    else:
        d_hat = IsotonicRegression().fit_transform(delta, d)
    return float(np.sqrt(np.sum((d - d_hat) ** 2) / np.sum(d ** 2)))


def kruskal_rating(stress: float) -> str:
    """Ocena dopasowania według skali Kruskala (1964)."""
    if stress < 0.025:
        return 'doskonałe'
    if stress < 0.05:
        return 'bardzo dobre'
    if stress < 0.1:
        return 'dobre'
    if stress < 0.2:
        return 'dostateczne'
    return 'słabe'


def stress_table(results: dict) -> pd.DataFrame:
    """results: {nazwa: (macierz odległości, współrzędne)} -> tabela Stress-1 z oceną."""
    rows = {}
    for name, (dist, coords) in results.items():
        s = kruskal_stress(dist, coords, metric=False)
        rows[name] = {'Stress-1': round(s, 4), 'Ocena (Kruskal)': kruskal_rating(s)}
    return pd.DataFrame(rows).T


def compare_configurations(configs: dict, groups):
    """configs: {tytuł: współrzędne}. Rysuje mapy obok siebie ze wspólną legendą."""
    fig, axes = plt.subplots(1, len(configs), figsize=(8 * len(configs), 6.5), dpi=120)
    for i, (ax, (title, coords)) in enumerate(zip(np.atleast_1d(axes), configs.items())):
        plot_configuration(coords, groups, ax=ax, title=title, legend=(i == 0))

    first = np.atleast_1d(axes)[0]
    handles, labels = first.get_legend_handles_labels()
    first.get_legend().remove()
    fig.legend(handles, labels, title='Region', loc='lower center', ncol=4, fontsize=9,
               title_fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    plt.show()


def procrustes_disparity(coords_a: pd.DataFrame, coords_b: pd.DataFrame) -> float:
    """Rozbieżność Procrustesa (0 = identyczny kształt) po dopasowaniu skali, obrotu i odbicia."""
    return float(procrustes(coords_a.values, coords_b.values)[2])
