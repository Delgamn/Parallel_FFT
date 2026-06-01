#!/usr/bin/env python3
"""
plot_all.py – генерирует полный набор графиков для дипломного проекта.
Все изображения сохраняются в подпапку plots/ (создаётся автоматически).
Использование: python3 plot_all.py results.csv
"""

import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import itertools

# ---------- настройки ----------
OUTPUT_DIR = "plots"

VERSION_COLORS = {
    'openmp': '#1f77b4',   # синий (для общих графиков всех версий)
    'mpi':    '#d62728',   # красный
    'hybrid': '#2ca02c'    # зелёный
}

# Цвета для отдельных графиков openmp и mpi, повторяющие цвета агрегированных графиков
AGG_COLORS = ['#d62728', '#1f77b4', '#2ca02c']  # зелёный, синий, красный

HYBRID_PALETTE = plt.cm.tab10.colors  # для гибридной версии (много комбинаций)

LINESTYLES = ['-', '--', '-.', ':']
MARKERS = ['o', 's', 'D', '^', 'v', '<', '>', 'p', '*', 'h']

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

def load_and_prepare(csv_file):
    df = pd.read_csv(csv_file)
    seq = df[df['version'] == 'sequential'][['N', 'time_ms']].rename(columns={'time_ms': 'seq_time'})
    df = df.merge(seq, on='N', how='left')
    df['speedup'] = df['seq_time'] / df['time_ms']
    df['eff'] = df['speedup'] / (df['np'] * df['omp_threads'])
    return df

def style_map_for_version(df, version):
    subset = df[df['version'] == version]
    combos = subset[['np', 'omp_threads']].drop_duplicates().sort_values(['np', 'omp_threads'])
    styles = {}
    cycle = itertools.product(LINESTYLES, MARKERS)
    for _, row in combos.iterrows():
        np_v, th_v = int(row['np']), int(row['omp_threads'])
        try:
            ls, mk = next(cycle)
        except StopIteration:
            ls, mk = '-', 'o'
        styles[(np_v, th_v)] = (ls, mk)
    return styles

def plot_version(ax1, ax2, df, version, hybrid_colors=False, use_agg_colors=False):
    """
    hybrid_colors: использовать расширенную палитру для гибридной версии.
    use_agg_colors: использовать цвета AGG_COLORS (зелёный, синий, красный) для openmp/mpi.
    """
    subset = df[df['version'] == version]
    if subset.empty:
        return
    styles = style_map_for_version(df, version)
    # Список комбинаций в том порядке, в котором они будут рисоваться
    combo_list = sorted(styles.keys())  # сортировка по (np, th)

    for idx, (np_v, th_v) in enumerate(combo_list):
        grp = subset[(subset['np'] == np_v) & (subset['omp_threads'] == th_v)]
        if grp.empty:
            continue
        ls, mk = styles[(np_v, th_v)]
        label = f"{version} (np={np_v}, th={th_v})"

        # Выбор цвета
        if hybrid_colors and version == 'hybrid':
            color = HYBRID_PALETTE[idx % len(HYBRID_PALETTE)]
        elif use_agg_colors and version in ('openmp', 'mpi'):
            color = AGG_COLORS[idx % len(AGG_COLORS)]
        else:
            color = VERSION_COLORS[version]

        ax1.plot(grp['N'], grp['speedup'], color=color, linestyle=ls, marker=mk,
                 markersize=4, alpha=0.85, linewidth=1.8, label=label)
        ax2.plot(grp['N'], grp['eff'], color=color, linestyle=ls, marker=mk,
                 markersize=4, alpha=0.85, linewidth=1.8, label=label)

def finalize_figure(fig, ax1, ax2, title1, title2, filename):
    ax1.set_xscale('log', base=2)
    ax1.set_xlabel('Размер массива N', fontsize=12)
    ax1.set_ylabel('Ускорение', fontsize=12)
    ax1.set_title(title1, fontsize=14)
    ax1.grid(True, linestyle=':', alpha=0.7)

    ax2.set_xscale('log', base=2)
    ax2.set_xlabel('Размер массива N', fontsize=12)
    ax2.set_ylabel('Эффективность', fontsize=12)
    ax2.set_title(title2, fontsize=14)
    ax2.grid(True, linestyle=':', alpha=0.7)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.88, 0.5),
               fontsize=9, framealpha=0.8)
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_aggregated_version(df, version, filename):
    subset = df[df['version'] == version]
    if subset.empty:
        return
    agg = subset.groupby('N').agg(
        max_speedup=('speedup', 'max'),
        mean_speedup=('speedup', 'mean'),
        min_speedup=('speedup', 'min'),
        max_eff=('eff', 'max'),
        mean_eff=('eff', 'mean'),
        min_eff=('eff', 'min')
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    # Ускорение
    ax1.plot(agg['N'], agg['max_speedup'], 'o-', color='green', label='Max speedup')
    ax1.plot(agg['N'], agg['mean_speedup'], 's--', color='blue', label='Mean speedup')
    ax1.plot(agg['N'], agg['min_speedup'], '^:', color='red', label='Min speedup')
    ax1.set_xscale('log', base=2)
    ax1.set_xlabel('N')
    ax1.set_ylabel('Ускорение')
    ax1.set_title(f'{version}: разброс ускорения')
    ax1.grid(True, linestyle=':', alpha=0.7)
    ax1.legend()

    # Эффективность
    ax2.plot(agg['N'], agg['max_eff'], 'o-', color='green', label='Max eff')
    ax2.plot(agg['N'], agg['mean_eff'], 's--', color='blue', label='Mean eff')
    ax2.plot(agg['N'], agg['min_eff'], '^:', color='red', label='Min eff')
    ax2.set_xscale('log', base=2)
    ax2.set_xlabel('N')
    ax2.set_ylabel('Эффективность')
    ax2.set_title(f'{version}: разброс эффективности')
    ax2.grid(True, linestyle=':', alpha=0.7)
    ax2.legend()

    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()

def plot_all_aggregated(df, filename):
    fig, ax = plt.subplots(figsize=(12, 7))
    for ver in ['openmp', 'mpi', 'hybrid']:
        subset = df[df['version'] == ver]
        if subset.empty:
            continue
        agg = subset.groupby('N').agg(
            max_sp=('speedup', 'max'),
            mean_sp=('speedup', 'mean'),
            min_sp=('speedup', 'min')
        ).reset_index()
        color = VERSION_COLORS[ver]
        ax.plot(agg['N'], agg['max_sp'], 'o-', color=color, label=f'{ver} max')
        ax.plot(agg['N'], agg['mean_sp'], 's--', color=color, label=f'{ver} mean')
        ax.plot(agg['N'], agg['min_sp'], '^:', color=color, label=f'{ver} min')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N')
    ax.set_ylabel('Ускорение')
    ax.set_title('Разброс ускорения по версиям')
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(fontsize=9)
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200)
    plt.close()

def main(csv_file):
    ensure_output_dir()
    df = load_and_prepare(csv_file)

    # 1. Отдельные графики для каждой версии
    for ver in ['openmp', 'mpi', 'hybrid']:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        hybrid_colors = (ver == 'hybrid')
        use_agg = (ver in ('openmp', 'mpi'))  # включаем цвета агрегированных графиков
        plot_version(ax1, ax2, df, ver,
                     hybrid_colors=hybrid_colors,
                     use_agg_colors=use_agg)
        finalize_figure(fig, ax1, ax2,
                        f'{ver}: ускорение', f'{ver}: эффективность',
                        f'{ver}_speedup_eff.png')

    # 2. Общий график всех версий (без агрегированных цветов)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 8))
    for ver in ['openmp', 'mpi', 'hybrid']:
        plot_version(ax1, ax2, df, ver, hybrid_colors=False, use_agg_colors=False)
    finalize_figure(fig, ax1, ax2,
                    'Ускорение относительно последовательной версии',
                    'Эффективность распараллеливания',
                    'all_speedup_eff.png')

    # 3. Агрегированные графики по версиям
    for ver in ['openmp', 'mpi', 'hybrid']:
        plot_aggregated_version(df, ver, f'{ver}_agg.png')

    # 4. Общий агрегированный график
    plot_all_aggregated(df, 'all_agg.png')

    print(f"Готово. Рисунки сохранены в папке '{OUTPUT_DIR}'.")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Использование: python3 plot_all.py results.csv")
    else:
        main(sys.argv[1])