#!/usr/bin/env python3
"""
plot_all.py – визуализация ускорения, эффективности и времени выполнения.
Генерирует:
  - отдельные графики для openmp, mpi, hybrid
  - общий график с FFTW
  - общий график без FFTW
  - график абсолютного времени выполнения (показательные конфигурации)
  - агрегированные графики разброса
Все изображения сохраняются в папку plots/.
"""

import sys, os, pandas as pd, matplotlib.pyplot as plt, itertools, numpy as np

OUTPUT_DIR = "plots"
VERSION_COLORS = {
    'openmp': '#1f77b4',
    'mpi':    '#d62728',
    'hybrid': '#2ca02c',
    'fftw':   'black'
}
HYBRID_PALETTE = plt.cm.tab10.colors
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
    if version == 'fftw':
        return {(1,1): ('-', 'x')}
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
    subset = df[df['version'] == version]
    if subset.empty:
        return
    styles = style_map_for_version(df, version)
    combo_list = sorted(styles.keys())
    for idx, (np_v, th_v) in enumerate(combo_list):
        grp = subset[(subset['np'] == np_v) & (subset['omp_threads'] == th_v)]
        if grp.empty:
            continue
        ls, mk = styles[(np_v, th_v)]
        label = f"{version} (np={np_v}, th={th_v})" if version != 'fftw' else "FFTW"
        if hybrid_colors and version == 'hybrid':
            color = HYBRID_PALETTE[idx % len(HYBRID_PALETTE)]
        elif use_agg_colors and version in ('openmp', 'mpi'):
            color = ['#d62728', '#1f77b4', '#2ca02c'][idx % 3]
        else:
            color = VERSION_COLORS[version]
        ax1.plot(grp['N'], grp['speedup'], color=color, linestyle=ls, marker=mk,
                 markersize=4, alpha=0.85, linewidth=1.8, label=label)
        if ax2 is not None:
            ax2.plot(grp['N'], grp['eff'], color=color, linestyle=ls, marker=mk,
                     markersize=4, alpha=0.85, linewidth=1.8, label=label)

def finalize_figure(fig, ax1, ax2, title1, title2, filename):
    ax1.set_xscale('log', base=2)
    ax1.set_xlabel('Размер массива N')
    ax1.set_ylabel('Ускорение')
    ax1.set_title(title1)
    ax1.grid(True, linestyle=':', alpha=0.7)
    if ax2 is not None:
        ax2.set_xscale('log', base=2)
        ax2.set_xlabel('Размер массива N')
        ax2.set_ylabel('Эффективность')
        ax2.set_title(title2)
        ax2.grid(True, linestyle=':', alpha=0.7)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.88, 0.5),
               fontsize=9, framealpha=0.8)
    plt.tight_layout(rect=[0, 0, 0.88, 1])
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_time_selected(df, selected, filename):
    """
    selected: список кортежей (version, np, th) – только эти конфигурации будут отрисованы.
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    # Получаем уникальные версии, чтобы назначить цвета
    versions_in_use = set(v for v, _, _ in selected)
    for ver in versions_in_use:
        subset = df[df['version'] == ver]
        if subset.empty:
            continue
        styles = style_map_for_version(df, ver)
        for np_v, th_v in [(np_v, th_v) for v, np_v, th_v in selected if v == ver]:
            grp = subset[(subset['np'] == np_v) & (subset['omp_threads'] == th_v)]
            if grp.empty:
                continue
            ls, mk = styles.get((np_v, th_v), ('-', 'o'))
            label = f"{ver} (np={np_v}, th={th_v})" if ver != 'fftw' else "FFTW"
            color = VERSION_COLORS.get(ver, 'gray')
            ax.plot(grp['N'], grp['time_ms'], color=color, linestyle=ls, marker=mk,
                    markersize=5, alpha=0.9, linewidth=1.8, label=label)

    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel('Размер массива N')
    ax.set_ylabel('Время выполнения, мс')
    ax.set_title('Абсолютное время выполнения БПФ (показательные конфигурации)')
    ax.grid(True, linestyle=':', alpha=0.7)
    handles, labels = ax.get_legend_handles_labels()
    # Легенда справа от графика, выровнена по левому краю
    fig.legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5),
               fontsize=9, framealpha=0.8)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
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
    ax1.plot(agg['N'], agg['max_speedup'], 'o-', color='green', label='Max')
    ax1.plot(agg['N'], agg['mean_speedup'], 's--', color='blue', label='Mean')
    ax1.plot(agg['N'], agg['min_speedup'], '^:', color='red', label='Min')
    ax1.set_xscale('log', base=2)
    ax1.set_xlabel('N'); ax1.set_ylabel('Ускорение')
    ax1.set_title(f'{version}: разброс ускорения')
    ax1.grid(True, linestyle=':', alpha=0.7); ax1.legend()
    ax2.plot(agg['N'], agg['max_eff'], 'o-', color='green', label='Max')
    ax2.plot(agg['N'], agg['mean_eff'], 's--', color='blue', label='Mean')
    ax2.plot(agg['N'], agg['min_eff'], '^:', color='red', label='Min')
    ax2.set_xscale('log', base=2)
    ax2.set_xlabel('N'); ax2.set_ylabel('Эффективность')
    ax2.set_title(f'{version}: разброс эффективности')
    ax2.grid(True, linestyle=':', alpha=0.7); ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=200)
    plt.close()

def main(csv_file):
    ensure_output_dir()
    df = load_and_prepare(csv_file)

    # 1. Отдельные графики для каждой версии
    for ver in ['openmp', 'mpi', 'hybrid']:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        hybrid_colors = (ver == 'hybrid')
        use_agg = (ver in ('openmp', 'mpi'))
        plot_version(ax1, ax2, df, ver, hybrid_colors=hybrid_colors, use_agg_colors=use_agg)
        finalize_figure(fig, ax1, ax2, f'{ver}: ускорение', f'{ver}: эффективность', f'{ver}_speedup_eff.png')

    # 2. Общий с FFTW
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 8))
    for ver in ['openmp', 'mpi', 'hybrid', 'fftw']:
        plot_version(ax1, ax2, df, ver, hybrid_colors=False, use_agg_colors=False)
    finalize_figure(fig, ax1, ax2, 'Ускорение (включая FFTW)', 'Эффективность', 'all_speedup_eff_with_fftw.png')

    # 3. Общий без FFTW
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 8))
    for ver in ['openmp', 'mpi', 'hybrid']:
        plot_version(ax1, ax2, df, ver, hybrid_colors=False, use_agg_colors=False)
    finalize_figure(fig, ax1, ax2, 'Ускорение (без FFTW)', 'Эффективность', 'all_speedup_eff_no_fftw.png')

    # 4. Время выполнения – показательные конфигурации
    selected = [
        ('sequential', 1, 1),
        ('openmp', 1, 1),
        ('openmp', 1, 4),
        ('mpi', 1, 1),
        ('mpi', 4, 1),
        ('hybrid', 1, 1),
        ('hybrid', 2, 2),
        ('hybrid', 4, 1),
        ('hybrid', 4, 4),
        ('fftw', 1, 1)
    ]
    plot_time_selected(df, selected, 'time_vs_N.png')

    # 5. Агрегированные графики
    for ver in ['openmp', 'mpi', 'hybrid']:
        plot_aggregated_version(df, ver, f'{ver}_agg.png')

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Использование: python3 plot_all.py results.csv")
    else:
        main(sys.argv[1])