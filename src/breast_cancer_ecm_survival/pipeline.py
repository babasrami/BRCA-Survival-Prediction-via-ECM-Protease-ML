from __future__ import annotations

import json
import os
import re
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sksurv.ensemble import GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
from sksurv.util import Surv

warnings.filterwarnings('ignore')


@dataclass
class Config:
    data_path: str = 'Data.xlsx'
    base_dir: str = 'results_survival_pipeline'
    output_dir: str = 'Results'
    random_state: int = 1000
    test_size: float = 0.30
    cv_folds: int = 5
    min_subtype_n: int = 30
    top_n_features: int = 15
    fig_dpi: int = 600
    single_col_width: float = 7.0
    double_col_width: float = 10.5
    fig_height_std: float = 5.2

    @property
    def dir_tables(self) -> str:
        return os.path.join(self.base_dir, 'tables')

    @property
    def dir_models(self) -> str:
        return os.path.join(self.base_dir, 'models')

    @property
    def dir_figures(self) -> str:
        return os.path.join(self.base_dir, 'figures')

    @property
    def dir_logs(self) -> str:
        return os.path.join(self.base_dir, 'logs')

    @property
    def dir_output_figs(self) -> str:
        return os.path.join(self.output_dir, 'figures')

    @property
    def dir_output_tabs(self) -> str:
        return os.path.join(self.output_dir, 'tables')


@dataclass
class DataBundle:
    raw_df: pd.DataFrame
    model_df: pd.DataFrame
    raw_protein_df: pd.DataFrame
    ptpm_cols: List[str]
    status_col: str
    time_col: str
    subtype_col: Optional[str]
    age_col: Optional[str]
    stage_col: Optional[str]
    scaler: StandardScaler


def ensure_output_dirs(config: Config) -> None:
    for directory in [
        config.base_dir,
        config.dir_tables,
        config.dir_models,
        config.dir_figures,
        config.dir_logs,
        config.output_dir,
        config.dir_output_figs,
        config.dir_output_tabs,
    ]:
        os.makedirs(directory, exist_ok=True)


def setup_plot_style(config: Config) -> None:
    sns.set_style('whitegrid')
    plt.rcParams.update(
        {
            'figure.dpi': 150,
            'savefig.dpi': config.fig_dpi,
            'font.size': 10,
            'axes.titlesize': 11,
            'axes.labelsize': 10,
            'legend.fontsize': 9,
            'xtick.labelsize': 9,
            'ytick.labelsize': 9,
        }
    )


def detect_columns(df: pd.DataFrame) -> Tuple[str, str, Optional[str], Optional[str], Optional[str], List[str]]:
    """Identify survival, subtype, age, stage, and protease expression columns."""
    colmap = {str(c).lower().strip(): c for c in df.columns}
    status_col = next(
        (
            colmap[k]
            for k in ['vital_status', 'event', 'os_status', 'status']
            if k in colmap
        ),
        None,
    )
    time_col = next(
        (
            colmap[k]
            for k in ['os_days', 'time', 'days_to_death', 'days']
            if k in colmap
        ),
        None,
    )
    subtype_col = next(
        (
            colmap[k]
            for k in ['pam50', 'molecular_subtype', 'subtype']
            if k in colmap
        ),
        None,
    )
    age_col = colmap.get('age')
    stage_col = colmap.get('stage')

    if status_col is None or time_col is None:
        raise ValueError(
            f'Survival columns not found. Detected status={status_col}, time={time_col}'
        )

    ptpm_cols = [c for c in df.columns if ('MMP' in str(c) or 'ADAM' in str(c)) and '_pTPM' in str(c)]
    if not ptpm_cols:
        ptpm_cols = [
            c
            for c in df.columns
            if ('MMP' in str(c) or 'ADAM' in str(c)) and c not in [status_col, time_col]
        ]

    return status_col, time_col, subtype_col, age_col, stage_col, ptpm_cols


def parse_stage_to_ordinal(series: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Convert free-text TNM stage strings to ordinal integers (I=1 … IV=4)."""
    roman_map = {'I': 1, 'II': 2, 'III': 3, 'IV': 4}
    extracted = (
        series.astype(str)
        .str.extract(r'Stage\s*([IVX]+)', flags=re.IGNORECASE)[0]
        .str.upper()
    )
    stage_ord = extracted.map(roman_map).fillna(0).astype(float)
    stage_raw = extracted.fillna('Unknown')
    return stage_ord, stage_raw


def preprocess_dataset(data_path: str) -> DataBundle:
    """Load the cohort and prepare scaled modelling inputs."""
    raw_df = pd.read_excel(data_path)
    status_col, time_col, subtype_col, age_col, stage_col, ptpm_cols = detect_columns(raw_df)

    tmp = raw_df.copy()

    status_map = {
        'dead': 1,
        'died': 1,
        'deceased': 1,
        '1': 1,
        'true': 1,
        'alive': 0,
        'living': 0,
        '0': 0,
        'false': 0,
    }
    tmp['event'] = tmp[status_col].astype(str).str.lower().str.strip().map(status_map)
    tmp['event'] = tmp['event'].fillna(pd.to_numeric(tmp[status_col], errors='coerce'))
    tmp['time'] = pd.to_numeric(tmp[time_col], errors='coerce')
    tmp = tmp.dropna(subset=['time', 'event']).copy()
    tmp = tmp[tmp['time'] > 0].copy()
    tmp['event'] = tmp['event'].astype(int)

    if age_col:
        age_numeric = pd.to_numeric(tmp[age_col], errors='coerce')
        tmp['age'] = age_numeric.fillna(age_numeric.median())
    else:
        tmp['age'] = 0.0

    tmp['Subtype'] = tmp[subtype_col].fillna('Unknown').astype(str) if subtype_col else 'Unknown'

    if stage_col:
        tmp['stage_ordinal'], tmp['stage_raw'] = parse_stage_to_ordinal(tmp[stage_col])
    else:
        tmp['stage_ordinal'] = 0.0
        tmp['stage_raw'] = 'Unknown'

    core_cols = ['time', 'event', 'age', 'stage_ordinal', 'stage_raw', 'Subtype']
    raw_protein_df = tmp[core_cols + ptpm_cols].copy()

    model_df = tmp[core_cols + ptpm_cols].copy()
    for col in ptpm_cols:
        model_df[col] = np.log1p(pd.to_numeric(model_df[col], errors='coerce').fillna(0))

    scale_cols = ptpm_cols + ['age', 'stage_ordinal']
    scaler = StandardScaler()
    model_df[scale_cols] = scaler.fit_transform(model_df[scale_cols])

    return DataBundle(
        raw_df=raw_df,
        model_df=model_df,
        raw_protein_df=raw_protein_df,
        ptpm_cols=ptpm_cols,
        status_col=status_col,
        time_col=time_col,
        subtype_col=subtype_col,
        age_col=age_col,
        stage_col=stage_col,
        scaler=scaler,
    )


def make_y(df: pd.DataFrame):
    return Surv.from_dataframe('event', 'time', df)


def prepare_xy(df: pd.DataFrame, features: List[str]):
    return df[features].values, make_y(df)


def save_figure(fig, filename: str, config: Config, paper_copy: bool = True) -> str:
    out_path = os.path.join(config.dir_figures, filename)
    fig.tight_layout()
    fig.savefig(out_path, dpi=config.fig_dpi, bbox_inches='tight')
    plt.close(fig)
    if paper_copy:
        shutil.copy2(out_path, os.path.join(config.dir_output_figs, filename))
    return out_path


def save_table(df: pd.DataFrame, filename: str, config: Config) -> str:
    out_path = os.path.join(config.dir_tables, filename)
    df.to_csv(out_path, index=False)
    shutil.copy2(out_path, os.path.join(config.dir_output_tabs, filename))
    return out_path


def univariate_cox_analysis(model_df: pd.DataFrame, protein_cols: List[str]) -> pd.DataFrame:
    results = []
    for protein in protein_cols:
        test_df = model_df[['time', 'event', protein]].dropna().copy()
        if test_df.empty or test_df[protein].std() == 0:
            continue
        try:
            cph = CoxPHFitter()
            cph.fit(test_df, duration_col='time', event_col='event')
            summary_row = cph.summary.iloc[0]
            coef = float(summary_row['coef'])
            se = float(summary_row['se(coef)'])
            pval = float(summary_row['p'])
            results.append(
                {
                    'Protein': protein.replace('_pTPM', ''),
                    'Feature': protein,
                    'HR': float(np.exp(coef)),
                    'HR_lower': float(np.exp(coef - 1.96 * se)),
                    'HR_upper': float(np.exp(coef + 1.96 * se)),
                    'coef': coef,
                    'p_value': pval,
                    'concordance': float(cph.concordance_index_),
                    'significant': bool(pval < 0.05),
                    'log_p': float(-np.log10(max(pval, 1e-300))),
                }
            )
        except Exception:
            continue

    if not results:
        return pd.DataFrame(
            columns=[
                'Protein',
                'Feature',
                'HR',
                'HR_lower',
                'HR_upper',
                'coef',
                'p_value',
                'concordance',
                'significant',
                'log_p',
            ]
        )
    return pd.DataFrame(results).sort_values(['p_value', 'Protein']).reset_index(drop=True)


def subtype_cox_analysis(model_df: pd.DataFrame, protein_cols: List[str], min_n: int) -> pd.DataFrame:
    rows = []
    counts = model_df['Subtype'].value_counts()
    for subtype, n in counts.items():
        if str(subtype).lower() == 'unknown' or n < min_n:
            continue
        sub = model_df[model_df['Subtype'] == subtype].copy()
        res = univariate_cox_analysis(sub, protein_cols)
        if res.empty:
            continue
        res.insert(0, 'Subtype', subtype)
        res.insert(1, 'Subtype_N', n)
        rows.append(res)
    return pd.concat(rows, axis=0, ignore_index=True) if rows else pd.DataFrame()


def make_volcano_plot(univ: pd.DataFrame, config: Config) -> Optional[str]:
    if univ.empty:
        return None
    df = univ.copy()
    df['log2_HR'] = np.log2(df['HR'])
    df['neg_log10_p'] = -np.log10(df['p_value'].clip(lower=1e-300))

    colors = np.where(
        (df['p_value'] < 0.05) & (df['log2_HR'] > 0),
        'firebrick',
        np.where((df['p_value'] < 0.05) & (df['log2_HR'] < 0), 'royalblue', 'gray'),
    )

    fig, ax = plt.subplots(figsize=(config.single_col_width, config.fig_height_std))
    ax.scatter(
        df['log2_HR'],
        df['neg_log10_p'],
        c=colors,
        s=28,
        alpha=0.8,
        edgecolors='black',
        linewidth=0.3,
    )
    ax.axhline(-np.log10(0.05), linestyle='--', linewidth=1, color='black')
    ax.axvline(0, linestyle=':', linewidth=1, color='black')

    for _, row in df.head(8).iterrows():
        ax.annotate(
            row['Protein'],
            (row['log2_HR'], row['neg_log10_p']),
            xytext=(4, 4),
            textcoords='offset points',
            fontsize=8,
        )

    ax.set_xlabel('log₂(HR)')
    ax.set_ylabel('−log₁₀(p-value)')
    ax.set_title('Univariate Cox Screening of ECM Proteases')
    return save_figure(fig, 'volcano_univariate_cox.png', config)


def make_forest_plot(univ: pd.DataFrame, config: Config, n: int = 15) -> Optional[str]:
    if univ.empty:
        return None
    df = univ.head(n).copy().sort_values('HR')
    xerr = np.vstack([df['HR'] - df['HR_lower'], df['HR_upper'] - df['HR']])
    y = np.arange(len(df))

    fig, ax = plt.subplots(
        figsize=(config.single_col_width, max(4.8, 0.35 * len(df) + 1.2))
    )
    ax.errorbar(df['HR'], y, xerr=xerr, fmt='o', color='black', ecolor='black', capsize=3)
    ax.axvline(1.0, linestyle='--', color='red', linewidth=1)
    ax.set_yticks(y)
    ax.set_yticklabels(df['Protein'])
    ax.set_xlabel('Hazard Ratio (95% CI)')
    ax.set_title('Top Proteins from Univariate Cox Screening')
    return save_figure(fig, 'forest_univariate_cox.png', config)


def make_correlation_heatmap(model_df: pd.DataFrame, univ: pd.DataFrame, config: Config, n: int = 20) -> Optional[str]:
    proteins = univ.head(n)['Feature'].tolist()
    if len(proteins) < 2:
        return None

    corr = model_df[proteins].corr(method='spearman')
    labels = [c.replace('_pTPM', '') for c in corr.columns]

    fig, ax = plt.subplots(figsize=(config.double_col_width, 8.5))
    sns.heatmap(corr, cmap='coolwarm', center=0, xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title('Spearman Correlation Heatmap of Top Proteases')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    return save_figure(fig, 'correlation_heatmap.png', config)


def make_correlation_network(model_df: pd.DataFrame, ptpm_cols: List[str], config: Config, threshold: float = 0.40) -> Tuple[Optional[str], pd.DataFrame]:
    corr = model_df[ptpm_cols].corr(method='pearson')

    graph = nx.Graph()
    short = {c: c.replace('_pTPM', '') for c in ptpm_cols}
    for c in ptpm_cols:
        graph.add_node(short[c])
    for i, c1 in enumerate(ptpm_cols):
        for c2 in ptpm_cols[i + 1 :]:
            r = corr.loc[c1, c2]
            if pd.notna(r) and abs(r) >= threshold:
                graph.add_edge(short[c1], short[c2], weight=float(abs(r)), sign=float(np.sign(r)), r=float(r))

    if graph.number_of_edges() == 0:
        return None, corr

    pos = nx.kamada_kawai_layout(graph, weight='weight')

    def _family_color(name: str) -> str:
        if name.startswith('ADAMTSL'):
            return '#7BAFD4'
        if name.startswith('ADAMTS'):
            return '#E07B54'
        if name.startswith('ADAM'):
            return '#6AAB8E'
        return '#B07CC6'

    pos_color = '#2A9D8F'
    neg_color = '#E76F51'
    node_colors = [_family_color(n) for n in graph.nodes()]
    edge_colors = [pos_color if graph[u][v]['sign'] > 0 else neg_color for u, v in graph.edges()]
    edge_widths = [1.0 + 3.5 * graph[u][v]['weight'] for u, v in graph.edges()]

    fig, ax = plt.subplots(figsize=(config.double_col_width + 1, 9.5))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    nx.draw_networkx_edges(graph, pos, width=edge_widths, edge_color=edge_colors, alpha=0.72, ax=ax)
    nx.draw_networkx_nodes(graph, pos, node_size=520, node_color=node_colors, edgecolors='#444444', linewidths=0.8, ax=ax)
    nx.draw_networkx_labels(graph, pos, font_size=7, font_color='#111111', font_weight='bold', ax=ax)

    for u, v in graph.edges():
        r_val = graph[u][v]['r']
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        dx, dy = x1 - x0, y1 - y0
        length = max(np.hypot(dx, dy), 1e-9)
        perp = np.array([-dy, dx]) / length * 0.022
        ax.text(
            mx + perp[0],
            my + perp[1],
            f'{r_val:+.2f}',
            fontsize=5.0,
            color='#222222',
            ha='center',
            va='center',
            bbox=dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.65),
        )

    legend_patches = [
        mpatches.Patch(facecolor='#E07B54', edgecolor='#444444', label='ADAMTS'),
        mpatches.Patch(facecolor='#7BAFD4', edgecolor='#444444', label='ADAMTSL'),
        mpatches.Patch(facecolor='#6AAB8E', edgecolor='#444444', label='ADAM'),
        mpatches.Patch(facecolor='#B07CC6', edgecolor='#444444', label='MMP'),
    ]
    edge_patches = [
        mpatches.Patch(facecolor=pos_color, edgecolor='none', label='Positive r'),
        mpatches.Patch(facecolor=neg_color, edgecolor='none', label='Negative r'),
    ]
    leg1 = ax.legend(
        handles=legend_patches,
        title='Protease family',
        loc='lower left',
        fontsize=8,
        title_fontsize=8,
        framealpha=0.85,
        edgecolor='#cccccc',
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=edge_patches,
        title='Edge direction',
        loc='lower right',
        fontsize=8,
        title_fontsize=8,
        framealpha=0.85,
        edgecolor='#cccccc',
    )

    ax.set_title(f'Co-expression Network of ECM Proteases (|r| ≥ {threshold:.2f})', fontsize=11, fontweight='bold', pad=12)
    ax.axis('off')
    return save_figure(fig, 'correlation_network.png', config), corr


def choose_top_protein_features(univ: pd.DataFrame, n: int) -> List[str]:
    return univ.head(n)['Feature'].tolist()


def fit_and_score_models(train_df: pd.DataFrame, test_df: pd.DataFrame, feature_sets: Dict[str, List[str]], random_state: int) -> pd.DataFrame:
    model_specs = {
        'CoxPH': lambda: CoxPHSurvivalAnalysis(),
        'CoxNet': lambda: CoxnetSurvivalAnalysis(l1_ratio=0.5, alpha_min_ratio=0.01, n_alphas=100, max_iter=200_000),
        'RSF': lambda: RandomSurvivalForest(
            n_estimators=100,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        'GBS': lambda: GradientBoostingSurvivalAnalysis(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.10,
            random_state=random_state,
        ),
    }

    rows = []
    for feature_name, features in feature_sets.items():
        if not features:
            continue
        X_train, y_train = prepare_xy(train_df, features)
        X_test, y_test = prepare_xy(test_df, features)

        for model_name, factory in model_specs.items():
            try:
                model = factory()
                model.fit(X_train, y_train)
                rows.append(
                    {
                        'Feature_Set': feature_name,
                        'Model': model_name,
                        'N_Features': len(features),
                        'C_Index_Train': float(model.score(X_train, y_train)),
                        'C_Index_Test': float(model.score(X_test, y_test)),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        'Feature_Set': feature_name,
                        'Model': model_name,
                        'N_Features': len(features),
                        'C_Index_Train': np.nan,
                        'C_Index_Test': np.nan,
                        'Error': str(exc),
                    }
                )

    perf = pd.DataFrame(rows)
    return perf.sort_values(['C_Index_Test', 'C_Index_Train'], ascending=False, na_position='last').reset_index(drop=True)


def make_model_comparison_plot(perf: pd.DataFrame, config: Config) -> Optional[str]:
    df = perf.dropna(subset=['C_Index_Test']).copy()
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(config.double_col_width, 5.5))
    sns.barplot(data=df, x='Model', y='C_Index_Test', hue='Feature_Set', ax=ax)
    ax.set_ylim(0, max(0.75, float(df['C_Index_Test'].max()) + 0.05))
    ax.set_ylabel('Test C-index')
    ax.set_title('Model Comparison Across Feature Sets')
    return save_figure(fig, 'model_comparison.png', config)


def train_final_rsf(model_df: pd.DataFrame, features: List[str], random_state: int):
    X, y = prepare_xy(model_df, features)
    rsf = RandomSurvivalForest(
        n_estimators=200,
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features='sqrt',
        random_state=random_state,
        n_jobs=-1,
        oob_score=True,
    )
    rsf.fit(X, y)
    return rsf


def cross_validate_final_rsf(model_df: pd.DataFrame, features: List[str], folds: int, random_state: int) -> pd.DataFrame:
    kf = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    X = model_df[features].values
    y = make_y(model_df)
    rows = []
    for fold, (tr, te) in enumerate(kf.split(X), start=1):
        model = RandomSurvivalForest(
            n_estimators=200,
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt',
            random_state=random_state + fold,
            n_jobs=-1,
        )
        model.fit(X[tr], y[tr])
        rows.append(
            {
                'Fold': fold,
                'C_Index_Train': float(model.score(X[tr], y[tr])),
                'C_Index_Test': float(model.score(X[te], y[te])),
            }
        )
    return pd.DataFrame(rows)


def make_cv_plot(cv_df: pd.DataFrame, config: Config) -> Optional[str]:
    if cv_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(config.single_col_width, config.fig_height_std))
    ax.plot(cv_df['Fold'], cv_df['C_Index_Test'], marker='o', label='Test')
    ax.plot(cv_df['Fold'], cv_df['C_Index_Train'], marker='s', label='Train')
    ax.axhline(cv_df['C_Index_Test'].mean(), linestyle='--', color='black', linewidth=1, label=f"Mean test = {cv_df['C_Index_Test'].mean():.3f}")
    ax.set_xlabel('Fold')
    ax.set_ylabel('C-index')
    ax.set_title('Five-Fold Cross-Validation of Final RSF')
    ax.legend(frameon=True)
    return save_figure(fig, 'rsf_crossvalidation.png', config)


def add_risk_scores(model_df: pd.DataFrame, rsf_model, features: List[str]) -> pd.DataFrame:
    out = model_df.copy()
    out['risk_score'] = rsf_model.predict(out[features].values)
    out['risk_group'] = pd.qcut(out['risk_score'], q=3, labels=['Low', 'Medium', 'High'], duplicates='drop')
    return out


def make_rsf_curves_by_risk_group(df: pd.DataFrame, model, features: List[str], config: Config) -> Optional[str]:
    fig, ax = plt.subplots(figsize=(config.single_col_width, config.fig_height_std))
    group_colors = {'Low': '#2A9D8F', 'Medium': '#E9C46A', 'High': '#E76F51'}

    for group in ['Low', 'Medium', 'High']:
        mask = df['risk_group'].astype(str) == group
        if mask.sum() == 0:
            continue
        sub = df.loc[mask, features].values
        surv_fns = model.predict_survival_function(sub)
        time_grid = surv_fns[0].x
        aligned = np.vstack([np.interp(time_grid, fn.x, fn.y) for fn in surv_fns])
        mean_surv = np.mean(aligned, axis=0)
        std_surv = np.std(aligned, axis=0)

        ax.step(time_grid, mean_surv, where='post', label=f'{group} (n={mask.sum()})', color=group_colors[group], linewidth=1.8)
        ax.fill_between(
            time_grid,
            np.clip(mean_surv - std_surv, 0, 1),
            np.clip(mean_surv + std_surv, 0, 1),
            alpha=0.15,
            color=group_colors[group],
            step='post',
        )

    ax.set_title('RSF Predicted Survival Curves by Risk Group')
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Predicted survival probability')
    ax.legend(frameon=True)
    ax.set_ylim(0, 1.05)
    return save_figure(fig, 'rsf_curves_by_risk_group.png', config)


def make_rsf_curves_by_stage(df: pd.DataFrame, model, features: List[str], config: Config) -> Optional[str]:
    fig, ax = plt.subplots(figsize=(config.single_col_width, config.fig_height_std))
    stages = [s for s in sorted(df['stage_raw'].astype(str).unique()) if s != 'Unknown']
    cmap = plt.get_cmap('viridis', len(stages) if stages else 1)

    for i, stage in enumerate(stages):
        mask = df['stage_raw'].astype(str) == stage
        if mask.sum() < 5:
            continue
        sub = df.loc[mask, features].values
        surv_fns = model.predict_survival_function(sub)
        time_grid = surv_fns[0].x
        mean_surv = np.mean(np.vstack([np.interp(time_grid, fn.x, fn.y) for fn in surv_fns]), axis=0)
        ax.step(time_grid, mean_surv, where='post', label=f'Stage {stage} (n={mask.sum()})', color=cmap(i), linewidth=1.8)

    ax.set_title('RSF Predicted Survival Curves by Clinical Stage')
    ax.set_xlabel('Time (days)')
    ax.set_ylabel('Predicted survival probability')
    ax.legend(frameon=True)
    ax.set_ylim(0, 1.05)
    return save_figure(fig, 'rsf_curves_by_stage.png', config)


def make_age_risk_scatter(df: pd.DataFrame, config: Config) -> Optional[str]:
    fig, ax = plt.subplots(figsize=(config.double_col_width, config.fig_height_std))
    sns.scatterplot(data=df, x='age', y='risk_score', hue='event', style='Subtype', alpha=0.7, ax=ax)
    ax.set_title('RSF Risk Score by Age, Event Status, and Subtype')
    ax.set_xlabel('Scaled age')
    ax.set_ylabel('Predicted RSF risk score')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0)
    return save_figure(fig, 'age_vs_risk.png', config)


def subtype_internal_performance(df: pd.DataFrame, model, features: List[str], min_n: int) -> pd.DataFrame:
    rows = []
    for subtype, n in df['Subtype'].value_counts().items():
        if str(subtype).lower() == 'unknown' or n < min_n:
            continue
        sub = df[df['Subtype'] == subtype].copy()
        try:
            X, y = prepare_xy(sub, features)
            rows.append({'Subtype': subtype, 'N': n, 'Events': int(sub['event'].sum()), 'C_Index': float(model.score(X, y))})
        except Exception:
            continue
    if not rows:
        return pd.DataFrame(columns=['Subtype', 'N', 'Events', 'C_Index'])
    return pd.DataFrame(rows).sort_values('C_Index', ascending=False)


def make_subtype_performance_plot(sub_df: pd.DataFrame, config: Config) -> Optional[str]:
    if sub_df.empty:
        return None
    fig, ax = plt.subplots(figsize=(config.single_col_width, config.fig_height_std))
    sns.barplot(data=sub_df, x='C_Index', y='Subtype', ax=ax)
    ax.set_xlim(0, max(1.0, sub_df['C_Index'].max() + 0.05))
    ax.set_title('Subtype-Specific Internal RSF Performance')
    ax.set_xlabel('C-index')
    ax.set_ylabel('')
    return save_figure(fig, 'subtype_performance.png', config)


def rsf_feature_importance(model, df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    X, y = prepare_xy(df, features)
    try:
        perm = permutation_importance(model, X, y, n_repeats=20, random_state=1000, n_jobs=1)
        imp = pd.DataFrame(
            {
                'Feature': features,
                'Importance_Mean': perm.importances_mean,
                'Importance_SD': perm.importances_std,
            }
        ).sort_values('Importance_Mean', ascending=False)
        imp['Feature_Label'] = imp['Feature'].str.replace('_pTPM', '', regex=False)
        return imp
    except Exception:
        return pd.DataFrame(columns=['Feature', 'Importance_Mean', 'Importance_SD', 'Feature_Label'])


def make_feature_importance_plot(imp: pd.DataFrame, config: Config, n: int = 15) -> Optional[str]:
    if imp.empty:
        return None
    top = imp.head(n).sort_values('Importance_Mean', ascending=True)
    fig, ax = plt.subplots(figsize=(config.single_col_width, max(4.8, 0.35 * len(top) + 1.2)))
    ax.barh(top['Feature_Label'], top['Importance_Mean'])
    ax.set_xlabel('Permutation importance')
    ax.set_ylabel('')
    ax.set_title('Final RSF Feature Importance')
    return save_figure(fig, 'rsf_feature_importance.png', config)


def predict_patient_survival(patient_row: pd.Series, model, features: List[str], time_points: Tuple[int, ...] = (365, 730, 1095, 1825)) -> pd.DataFrame:
    X = pd.DataFrame([patient_row[features].to_dict()])[features].values
    surv = model.predict_survival_function(X)[0]
    rows = []
    for t in time_points:
        idx = int(np.argmin(np.abs(surv.x - t)))
        sp = float(surv.y[idx])
        rows.append({'Time_Days': int(t), 'Time_Years': round(t / 365.25, 2), 'Survival_Probability': sp, 'Risk_Score': float(1 - sp)})
    return pd.DataFrame(rows)


def make_representative_patient_curves(df: pd.DataFrame, model, features: List[str], config: Config) -> Optional[str]:
    fig, axes = plt.subplots(1, 3, figsize=(config.double_col_width, 3.6), sharey=True)
    for ax, group in zip(axes, ['Low', 'Medium', 'High']):
        sub = df[df['risk_group'].astype(str) == group].copy()
        if sub.empty:
            ax.set_axis_off()
            continue
        patient = sub.sample(1, random_state=config.random_state).iloc[0]
        pred = predict_patient_survival(patient, model, features)
        ax.step(pred['Time_Days'], pred['Survival_Probability'], where='post')
        ax.set_title(f'{group} risk\nID {patient.name}')
        ax.set_xlabel('Days')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel('Predicted survival probability')
    return save_figure(fig, 'representative_patients.png', config)


def build_claim_checks(univ: pd.DataFrame, perf: pd.DataFrame, cv_df: pd.DataFrame) -> pd.DataFrame:
    checks = []

    def add(topic: str, claim: str, status: str, note: str) -> None:
        checks.append({'Topic': topic, 'Manuscript_Claim': claim, 'Status': status, 'Note': note})

    top5 = univ.head(5)['Protein'].tolist()
    add(
        'Overall Cox ranking',
        'ADAM15, ADAMTS8, MMP7, MMP15, ADAMTSL1 are top significant overall proteins.',
        'Consistent' if top5 == ['ADAM15', 'ADAMTS8', 'MMP7', 'MMP15', 'ADAMTSL1'] else 'Re-check',
        f'Observed: {top5}',
    )

    models = sorted(perf['Model'].dropna().unique().tolist()) if not perf.empty else []
    add(
        'Model families',
        'Four model families evaluated: CoxPH, CoxNet, RSF, GBS.',
        'Consistent' if {'CoxPH', 'CoxNet', 'RSF', 'GBS'} <= set(models) else 'Needs correction',
        f'Observed: {models}',
    )

    add(
        'Internal validation',
        'Final integrative RSF underwent five-fold cross-validation.',
        'Consistent' if len(cv_df) == 5 else 'Needs correction',
        f'Fold count: {len(cv_df)}',
    )

    return pd.DataFrame(checks)


def run_pipeline(config: Optional[Config] = None) -> Dict[str, object]:
    config = config or Config()
    ensure_output_dirs(config)
    setup_plot_style(config)

    bundle = preprocess_dataset(config.data_path)
    model_df = bundle.model_df.copy()
    ptpm_cols = bundle.ptpm_cols

    univ = univariate_cox_analysis(model_df, ptpm_cols)
    subtype_univ = subtype_cox_analysis(model_df, ptpm_cols, min_n=config.min_subtype_n)
    save_table(univ, 'univariate_cox_ranking.csv', config)
    save_table(subtype_univ, 'subtype_specific_cox.csv', config)

    make_correlation_heatmap(model_df, univ, config, n=20)
    make_correlation_network(model_df, ptpm_cols, config, threshold=0.40)
    make_volcano_plot(univ, config)
    make_forest_plot(univ, config, n=15)

    top_proteins = choose_top_protein_features(univ, n=config.top_n_features)
    clinical_features = ['age', 'stage_ordinal']
    feature_sets = {
        'Proteins_Only': top_proteins,
        'Clinical_Plus_Proteins': clinical_features + top_proteins,
    }

    train_df, test_df = train_test_split(
        model_df,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=model_df['event'],
    )
    perf = fit_and_score_models(train_df, test_df, feature_sets, random_state=config.random_state)
    save_table(perf, 'model_comparison.csv', config)
    make_model_comparison_plot(perf, config)

    final_features = clinical_features + top_proteins
    final_rsf = train_final_rsf(model_df, final_features, random_state=config.random_state)
    artifact = {'model': final_rsf, 'features': final_features, 'scaler': bundle.scaler, 'ptpm_cols': ptpm_cols}
    model_path = os.path.join(config.dir_models, 'final_integrative_rsf.joblib')
    joblib.dump(artifact, model_path)
    shutil.copy2(model_path, os.path.join(config.output_dir, 'final_integrative_rsf.joblib'))

    cv_df = cross_validate_final_rsf(model_df, final_features, folds=config.cv_folds, random_state=config.random_state)
    cv_summary = pd.DataFrame(
        [
            {
                'Mean_C_Index_Test': cv_df['C_Index_Test'].mean(),
                'SD_C_Index_Test': cv_df['C_Index_Test'].std(ddof=1),
                'Mean_C_Index_Train': cv_df['C_Index_Train'].mean(),
                'SD_C_Index_Train': cv_df['C_Index_Train'].std(ddof=1),
            }
        ]
    )
    save_table(cv_df, 'rsf_cv_folds.csv', config)
    save_table(cv_summary, 'rsf_cv_summary.csv', config)
    make_cv_plot(cv_df, config)

    risk_df = add_risk_scores(model_df, final_rsf, final_features)
    risk_summary = (
        risk_df.groupby('risk_group')
        .agg(
            N_Patients=('event', 'count'),
            N_Events=('event', 'sum'),
            Event_Rate=('event', 'mean'),
            Median_Survival_Days=('time', 'median'),
        )
        .reset_index()
    )
    save_table(risk_summary, 'risk_group_summary.csv', config)
    make_rsf_curves_by_risk_group(risk_df, final_rsf, final_features, config)
    make_rsf_curves_by_stage(risk_df, final_rsf, final_features, config)
    make_age_risk_scatter(risk_df, config)

    subtype_perf = subtype_internal_performance(risk_df, final_rsf, final_features, min_n=config.min_subtype_n)
    save_table(subtype_perf, 'subtype_internal_performance.csv', config)
    make_subtype_performance_plot(subtype_perf, config)

    imp = rsf_feature_importance(final_rsf, model_df, final_features)
    save_table(imp, 'rsf_feature_importance.csv', config)
    make_feature_importance_plot(imp, config, n=min(15, len(imp)))

    make_representative_patient_curves(risk_df, final_rsf, final_features, config)

    checks = build_claim_checks(univ, perf, cv_df)
    save_table(checks, 'claim_checks.csv', config)

    risk_path = os.path.join(config.dir_tables, 'analysis_dataset_with_risk.csv')
    risk_df.to_csv(risk_path, index=False)
    shutil.copy2(risk_path, os.path.join(config.dir_output_tabs, 'analysis_dataset_with_risk.csv'))

    report = {
        'n_patients': int(len(model_df)),
        'n_events': int(model_df['event'].sum()),
        'n_censored': int(len(model_df) - model_df['event'].sum()),
        'n_proteins': int(len(ptpm_cols)),
        'top_overall_proteins': univ.head(10)['Protein'].tolist(),
        'final_features': [f.replace('_pTPM', '') if f.endswith('_pTPM') else f for f in final_features],
        'best_model_row': perf.iloc[0].to_dict() if not perf.empty else {},
        'rsf_cv_mean_test_cindex': float(cv_df['C_Index_Test'].mean()),
        'rsf_cv_sd_test_cindex': float(cv_df['C_Index_Test'].std(ddof=1)),
        'output_dir': os.path.abspath(config.output_dir),
    }
    with open(os.path.join(config.output_dir, 'pipeline_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    return report


def main() -> None:
    report = run_pipeline(Config())
    print('Pipeline complete.')
    print(f"Outputs: {report['output_dir']}")


if __name__ == '__main__':
    main()
