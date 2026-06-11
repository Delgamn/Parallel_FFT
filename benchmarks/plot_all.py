#!/usr/bin/env python3
"""
plot_all.py – визуализация ускорения, эффективности и времени выполнения.
Каждый тип графика – на отдельном рисунке.
Легенда справа от графика, не у края.
Генерирует:
  - отдельные графики ускорения и эффективности для openmp, mpi, hybrid
  - общий график ускорения с FFTW и без FFTW (отдельные файлы)
  - общий график эффективности с FFTW и без FFTW (отдельные файлы)
  - график абсолютного времени выполнения
  - агрегированные графики разброса (max/mean/min) для каждой версии (отдельные файлы)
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

def plot_metric(ax, df, versions, metric, ylabel, title, filename, hybrid_colors=False, use_agg_colors=False):
    """Рисует кривые для указанного показателя (speedup или eff) на отдельных осях."""
    for ver in versions:
        subset = df[df['version'] == ver]
        if subset.empty:
            continue
        styles = style_map_for_version(df, ver)
        combo_list = sorted(styles.keys())
        for idx, (np_v, th_v) in enumerate(combo_list):
            grp = subset[(subset['np'] == np_v) & (subset['omp_threads'] == th_v)]
            if grp.empty:
                continue
            ls, mk = styles[(np_v, th_v)]
            label = f"{ver} (np={np_v}, th={th_v})" if ver != 'fftw' else "FFTW"
            if hybrid_colors and ver == 'hybrid':
                color = HYBRID_PALETTE[idx % len(HYBRID_PALETTE)]
            elif use_agg_colors and ver in ('openmp', 'mpi'):
                color = ['#2ca02c', '#1f77b4', '#d62728'][idx % 3]
            else:
                color = VERSION_COLORS[ver]
            ax.plot(grp['N'], grp[metric], color=color, linestyle=ls, marker=mk,
                    markersize=4, alpha=0.85, linewidth=1.8, label=label)
    ax.set_xscale('log', base=2)
    ax.set_xlabel('Размер массива N', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, linestyle=':', alpha=0.7)
    # Легенда справа от графика, не у края
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=9, framealpha=0.8)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_time_selected(df, selected, filename):
    """График абсолютного времени выполнения для выбранных конфигураций."""
    fig, ax = plt.subplots(figsize=(14, 7))
    for ver, np_v, th_v in selected:
        subset = df[(df['version'] == ver) & (df['np'] == np_v) & (df['omp_threads'] == th_v)]
        if subset.empty:
            continue
        styles = style_map_for_version(df, ver)
        ls, mk = styles.get((np_v, th_v), ('-', 'o'))
        label = f"{ver} (np={np_v}, th={th_v})" if ver != 'fftw' else "FFTW"
        color = VERSION_COLORS.get(ver, 'gray')
        ax.plot(subset['N'], subset['time_ms'], color=color, linestyle=ls, marker=mk,
                markersize=5, alpha=0.9, linewidth=1.8, label=label)
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.set_xlabel('Размер массива N')
    ax.set_ylabel('Время выполнения, мс')
    ax.set_title('Абсолютное время выполнения БПФ (показательные конфигурации)')
    ax.grid(True, linestyle=':', alpha=0.7)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=9, framealpha=0.8)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()

def plot_aggregated_metric(df, version, metric, ylabel, title, filename):
    """Рисует агрегированный график (max/mean/min) для одной метрики."""
    subset = df[df['version'] == version]
    if subset.empty:
        return
    agg = subset.groupby('N').agg(
        max_val=(metric, 'max'),
        mean_val=(metric, 'mean'),
        min_val=(metric, 'min')
    ).reset_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(agg['N'], agg['max_val'], 'o-', color='green', label='Max')
    ax.plot(agg['N'], agg['mean_val'], 's--', color='blue', label='Mean')
    ax.plot(agg['N'], agg['min_val'], '^:', color='red', label='Min')
    ax.set_xscale('log', base=2)
    ax.set_xlabel('N')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=9)
    plt.tight_layout(rect=[0, 0, 0.85, 1])
    filepath = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(filepath, dpi=200, bbox_inches='tight')
    plt.close()

def main(csv_file):
    ensure_output_dir()
    df = load_and_prepare(csv_file)

    # 1. Отдельные графики ускорения и эффективности для каждой версии
    for ver in ['openmp', 'mpi', 'hybrid']:
        hybrid_colors = (ver == 'hybrid')
        use_agg = (ver in ('openmp', 'mpi'))
        # Ускорение
        fig, ax = plt.subplots(figsize=(12, 7))
        plot_metric(ax, df, [ver], 'speedup', 'Ускорение',
                    f'{ver}: ускорение', f'{ver}_speedup.png',
                    hybrid_colors=hybrid_colors, use_agg_colors=use_agg)
        # Эффективность
        fig, ax = plt.subplots(figsize=(12, 7))
        plot_metric(ax, df, [ver], 'eff', 'Эффективность',
                    f'{ver}: эффективность', f'{ver}_eff.png',
                    hybrid_colors=hybrid_colors, use_agg_colors=use_agg)

    # 2. Общие графики (с FFTW и без) – отдельно ускорение, отдельно эффективность
    # С FFTW
    fig, ax = plt.subplots(figsize=(14, 8))
    plot_metric(ax, df, ['openmp', 'mpi', 'hybrid', 'fftw'], 'speedup', 'Ускорение',
                'Ускорение (включая FFTW)', 'all_speedup_with_fftw.png')
    fig, ax = plt.subplots(figsize=(14, 8))
    plot_metric(ax, df, ['openmp', 'mpi', 'hybrid', 'fftw'], 'eff', 'Эффективность',
                'Эффективность (включая FFTW)', 'all_eff_with_fftw.png')
    # Без FFTW
    fig, ax = plt.subplots(figsize=(14, 8))
    plot_metric(ax, df, ['openmp', 'mpi', 'hybrid'], 'speedup', 'Ускорение',
                'Ускорение (без FFTW)', 'all_speedup_no_fftw.png')
    fig, ax = plt.subplots(figsize=(14, 8))
    plot_metric(ax, df, ['openmp', 'mpi', 'hybrid'], 'eff', 'Эффективность',
                'Эффективность (без FFTW)', 'all_eff_no_fftw.png')

    # 3. График времени выполнения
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

    # 4. Агрегированные графики разброса – отдельно ускорение, отдельно эффективность для каждой версии
    for ver in ['openmp', 'mpi', 'hybrid']:
        plot_aggregated_metric(df, ver, 'speedup', 'Ускорение',
                               f'{ver}: разброс ускорения', f'{ver}_speedup_agg.png')
        plot_aggregated_metric(df, ver, 'eff', 'Эффективность',
                               f'{ver}: разброс эффективности', f'{ver}_eff_agg.png')

    print(f"Готово. Все рисунки сохранены в папке '{OUTPUT_DIR}'.")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Использование: python3 plot_all.py results.csv")
    else:
        main(sys.argv[1])