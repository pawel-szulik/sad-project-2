import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from matplotlib import ticker
from scipy import stats
from sklearn.preprocessing import StandardScaler


def load_data(path):
    df = pd.read_csv(path, sep=',', decimal='.')
    return df

def plot_correlation(df: pd.DataFrame):
    corr = df.corr(method="spearman").round(2)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=120)

    sns.heatmap(
        corr,
        mask=mask,
        ax=ax,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 9.5},
        linewidths=1.5,
        linecolor="white",
        cbar=False,
        square=True,
    )

    ax.set_facecolor("white")
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_title("Macierz korelacji Spearmana", fontsize=14, fontweight="bold", pad=16)

    fig.tight_layout()
    plt.show()


def evaluate_feature_variants(df: pd.DataFrame, variants: dict) -> pd.DataFrame:
    rows = []
    for cols in variants.values():
        sub = df.dropna(subset=cols)
        rows.append({
            "n_features": len(cols),
            "n_countries": len(sub),
            "pct_retained": round(len(sub) / len(df) * 100, 1),
            "n_regions": sub["region"].nunique(),
        })
    return pd.DataFrame(rows, index=pd.Index(variants.keys(), name="variant"))


def compare_region_coverage(df: pd.DataFrame, variants: dict) -> pd.DataFrame:
    data = {"total_raw": df["region"].value_counts()}
    for name, cols in variants.items():
        data[name] = df.dropna(subset=cols)["region"].value_counts()
    return pd.DataFrame(data).fillna(0).astype(int)

def plot_share_vs_homicide(df: pd.DataFrame):
    cols = [
        "avg_2013_2022_homicide_rate",
        "avg_2013_2022_firearm_share_of_homicides_pct",
        "region",
    ]
    sub = df.dropna(subset=cols)

    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=120)
    sns.scatterplot(
        data=sub,
        x="avg_2013_2022_homicide_rate",
        y="avg_2013_2022_firearm_share_of_homicides_pct",
        hue="region",
        palette="tab10",
        alpha=0.85,
        s=75,
        edgecolor="white",
        linewidth=0.6,
        ax=ax,
    )

    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())

    ax.set_ylim(-4, 100)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(decimals=0))

    ax.grid(True, which="major", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("avg_2013_2022_homicide_rate (log)", fontsize=10, labelpad=8)
    ax.set_ylabel("avg_2013_2022_firearm_share_of_homicides_pct", fontsize=10, labelpad=8)
    ax.tick_params(axis="both", labelsize=9)

    ax.legend(
        title="Region",
        title_fontsize=9.5,
        fontsize=8.5,
        loc="upper left",
        frameon=True,
        facecolor="white"
    )

    ax.set_title(
        "Udział broni palnej w zabójstwach a ogólny wskaźnik zabójstw (2013–2022)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    fig.tight_layout()
    plt.show()


def describe_distributions(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    sub = df[cols]
    return pd.DataFrame({
        "min": sub.min().round(2),
        "median": sub.median().round(2),
        "mean": sub.mean().round(2),
        "max": sub.max().round(2),
        "skew": np.round(stats.skew(sub, nan_policy="omit"), 3),
    }, index=cols)


def plot_distributions(df: pd.DataFrame, cols: list):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        data = df[col].dropna()
        sns.histplot(
            data,
            kde=True,
            ax=ax,
            bins=18,
            color="steelblue",
            edgecolor="white",
            linewidth=0.8,
            alpha=0.85,
        )

        median_val = data.median().round(2)
        ax.axvline(
            median_val,
            color="firebrick",
            linestyle="--",
            linewidth=1.5,
            label=f"Mediana: {median_val}".replace(",", " "),
        )

        ax.set_title(col, fontsize=10, fontweight="bold", pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("Liczba państw", fontsize=9)
        ax.tick_params(axis="both", labelsize=8.5)

        ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if "gdp" in col:
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}".replace(",", " ")))

        ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="white")

    for idx in range(len(cols), len(axes)):
        fig.delaxes(axes[idx])

    fig.suptitle("Rozkłady analizowanych zmiennych", fontsize=14, fontweight="bold")
    fig.tight_layout()
    plt.show()

def preprocess_features(
    df: pd.DataFrame,
    meta_cols: list,
    feature_cols: list,
    skewed_cols: list,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_clean = df.dropna(subset=feature_cols).reset_index(drop=True)
    x_trans = df_clean[feature_cols].copy()
    for col in skewed_cols:
        x_trans[col] = np.log1p(x_trans[col])
    scaler = StandardScaler()
    x_scaled = pd.DataFrame(
        scaler.fit_transform(x_trans),
        columns=feature_cols,
    )
    out_df = pd.concat([df_clean[meta_cols], x_scaled], axis=1)
    return out_df, x_scaled


def bartlett_sphericity_test(x: pd.DataFrame) -> pd.DataFrame:
    n, p = x.shape
    corr_matrix = np.corrcoef(x, rowvar=False)
    det_corr = np.linalg.det(corr_matrix)
    chi_square = -((n - 1) - (2 * p + 5) / 6) * np.log(det_corr)
    dof = int(p * (p - 1) / 2)
    p_value = float(stats.chi2.sf(chi_square, dof))

    return pd.DataFrame(
        {
            "chi_square": [round(float(chi_square), 4)],
            "df": [dof],
            "p-value": [f"{p_value:.2e}"],
        },
        index=["Test sferyczności Bartletta"],
    )


def kmo_test(x: pd.DataFrame) -> pd.DataFrame:
    corr = np.corrcoef(x, rowvar=False)
    inv_corr = np.linalg.inv(corr)
    diag = np.diag(inv_corr)
    partial_corr = -inv_corr / np.sqrt(np.outer(diag, diag))
    np.fill_diagonal(partial_corr, 0.0)

    corr_sq = corr ** 2
    np.fill_diagonal(corr_sq, 0.0)
    partial_sq = partial_corr ** 2

    kmo_per_item = np.sum(corr_sq, axis=0) / (np.sum(corr_sq, axis=0) + np.sum(partial_sq, axis=0))
    kmo_total = np.sum(corr_sq) / (np.sum(corr_sq) + np.sum(partial_sq))

    values = list(kmo_per_item.round(4)) + [round(float(kmo_total), 4)]
    index = list(x.columns) + ["KMO_TOTAL"]

    return pd.DataFrame({"KMO": values}, index=index)


