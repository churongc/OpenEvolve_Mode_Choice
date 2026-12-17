"""Plot the audited frozen B utility using saved final coefficients.
Requires numpy and matplotlib. No candidate execution, model calls or fitting.
Only development predictor rows are used; no test prediction or label analysis.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

MODES = ['walk', 'cycle', 'pt', 'car']
FEATURES = ['ASC_cycle', 'ASC_pt', 'ASC_car', 'beta_time_walk_per_hour',
            'beta_time_cycle_per_hour', 'beta_time_pt_per_hour', 'beta_time_car_per_hour',
            'beta_time_log', 'beta_cost_pt_car', 'beta_pt_access_hour', 'beta_pt_wait_hour',
            'car_license', 'car_ownership_any', 'car_ownership_two_plus']
AUDITED_SOURCE = 'bc55a65963fe376c99c55f906d322a022ad8561ba6912bba2c77ce483f8e1bb0'
LABELS = [r'$ASC_{cycle}$', r'$ASC_{PT}$', r'$ASC_{car}$',
          r'$\beta_{t,walk}$', r'$\beta_{t,cycle}$', r'$\beta_{t,PT}$', r'$\beta_{t,car}$',
          r'$\beta_{\log}$', r'$\beta_c$', r'$\beta_a$', r'$\beta_w$',
          r'$\beta_L$', r'$\beta_{O\geq1}$', r'$\beta_{O\geq2}$']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--assessment', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--splits', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    manifest, selection = read(root/'manifest.json'), read(root/'selection.json')
    assessment_path = args.assessment or root/'outer_assessment.json'
    d = read(assessment_path)
    if d.get('selection_sha256') != sha(root/'selection.json'):
        raise ValueError('Assessment does not match selection.')
    if selection['code_sha256'] != AUDITED_SOURCE or sha(root/'selected_policy.py') != AUDITED_SOURCE:
        raise ValueError('This script interprets the manually audited final B structure only.')
    if d['feature_names'] != FEATURES or d['refit'] != 'train_plus_validation' or d.get('changed_implementation'):
        raise ValueError('Unexpected final assessment specification.')
    data_path = args.data or Path(manifest['problem_settings']['lpmc_data'])
    splits_path = args.splits or Path(manifest['problem_settings']['lpmc_splits'])
    provenance = manifest['problem_provenance']
    for key, path in [('data_sha256', data_path), ('splits_sha256', splits_path)]:
        if provenance.get(key) and provenance[key] != sha(path):
            raise ValueError(f'Changed input: {path}')
    splits = read(splits_path)['splits']
    train, validation, test = [set(splits[k]) for k in ('train','validation','test')]
    if train & validation or train & test or validation & test:
        raise ValueError('Overlapping observation IDs in split definition.')
    development = train | validation
    values = {mode: [] for mode in MODES}
    seen = set()
    with data_path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            obs = row['obs_id']
            if obs not in development:
                continue
            if obs in seen:
                raise ValueError('Duplicate development observation ID.')
            seen.add(obs)
            for mode in MODES:
                values[mode].append(float(row[f'time_{mode}_min']))
    if seen != development:
        raise ValueError('Some development rows are missing.')

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = np.asarray(d['parameters'], dtype=float)
    if p.shape != (14,) or not np.isfinite(p).all():
        raise ValueError('Invalid coefficients.')
    output = args.output or root/'report_analysis'/'step04_utility'
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size':10, 'pdf.fonttype':42, 'ps.fonttype':42,
                         'axes.spines.top':False, 'axes.spines.right':False})
    fig, axes = plt.subplots(2,2,figsize=(9,6.5))
    coverage = []
    for j, (ax, mode) in enumerate(zip(axes.flat, MODES)):
        v = np.asarray(values[mode])
        if not np.isfinite(v).all() or (v < 0).any():
            raise ValueError('Invalid development times.')
        lower, upper = np.quantile(v, [.05,.95])
        minutes = np.linspace(0, float(v.max()), 500)
        t = minutes/60
        ax.axvspan(lower, upper, color='#e8eef4', label='Development p05-p95')
        ax.plot(minutes, p[3+j]*t+p[7]*np.log1p(t), lw=2, color='#3565a4')
        turn = float((-p[7]/p[3+j]-1)*60) if p[3+j] != 0 else None
        if turn is not None and turn < 0:
            turn = None
        slope = (p[3+j]+p[7]/(1+v/60))/60
        positive = int((slope > 0).sum())
        coverage.append(dict(mode=mode, n=len(v), min_minutes=float(v.min()), max_minutes=float(v.max()),
                             p05_minutes=float(lower), p95_minutes=float(upper),
                             stationary_point_minutes=turn, positive_time_slope_rows=positive,
                             positive_time_slope_pct=100*positive/len(v)))
        if turn is not None and 0 <= turn <= v.max():
            ax.axvline(turn, color='#bd602b', ls='--')
            ax.text(turn+2, .94, f'{turn:.1f} min', transform=ax.get_xaxis_transform(),
                    va='top', fontsize=9, color='#99471e')
        ax.set_title('PT' if mode=='pt' else mode.capitalize(), loc='left', fontweight='bold')
        ax.set_xlabel('Alternative travel time (minutes)')
        ax.set_ylabel('Time contribution to utility')
        ax.grid(axis='y', alpha=.2)
    axes[0,0].legend(frameon=False, fontsize=8)
    fig.suptitle('Selected utility: final refitted time effects', fontsize=14)
    fig.text(.02,.015,'Final coefficients fitted on train + validation; shading/ranges use development predictors only.\nPT: vary in-vehicle duration, keeping access/wait fixed. Other attributes fixed. Curves are not probabilities.',fontsize=8)
    fig.tight_layout(rect=[0,.075,1,.95])
    for ext in ('png','pdf'):
        fig.savefig(output/f'final_time_effects.{ext}', dpi=220)
    plt.close(fig)

    coefficients = [dict(feature=name, coefficient=float(value)) for name,value in zip(FEATURES,p)]
    for filename, rows in [('coefficients.csv',coefficients),('time_diagnostics.csv',coverage)]:
        with (output/filename).open('w',encoding='utf-8-sig',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    tex = r'''% Requires \usepackage{amsmath,amssymb,booktabs,graphicx}.
% Times are hours, costs GBP. Coefficients refitted on train + validation.
\begin{align}
'''
    terms = [f'{p[3]:+.4f}t_{{walk}}{p[7]:+.4f}\\ln(1+t_{{walk}})',
             f'{p[0]:+.4f}{p[4]:+.4f}t_{{cycle}}{p[7]:+.4f}\\ln(1+t_{{cycle}})',
             f'{p[1]:+.4f}{p[5]:+.4f}t_{{PT}}{p[7]:+.4f}\\ln(1+t_{{PT}}){p[8]:+.4f}c_{{PT}}{p[9]:+.4f}a{p[10]:+.4f}w',
             f'{p[2]:+.4f}{p[6]:+.4f}t_{{car}}{p[7]:+.4f}\\ln(1+t_{{car}}){p[8]:+.4f}c_{{car}}{p[11]:+.4f}L{p[12]:+.4f}\\mathbf1(O\\geq1){p[13]:+.4f}\\mathbf1(O\\geq2)']
    # Split long equations over two aligned lines for two-column paper layouts.
    for mode, term in zip(['walk','cycle','PT','car'],terms):
        if mode in ('PT','car'):
            split=term.index(f'{p[8]:+.4f}')
            tex+=f'V_{{{mode}}} &= '+term[:split]+r' \notag\\'+'\n'+r'&\quad '+term[split:]+r' \\'+'\n'
        else:
            tex+=f'V_{{{mode}}} &= '+term+r' \\'+'\n'
    tex+=r'''\end{align}
Here $t_j$, $a$ and $w$ are total mode time, PT access time and PT waiting time in hours;
$c_j$ is cost in GBP; $L$ is the license indicator; $O$ is the recorded ordinal household
car-ownership category. $ASC_{walk}=0$ and $P_j=\exp(V_j)/\sum_k\exp(V_k)$.
The PT total already includes access/waiting; their extra terms represent additional penalties.

\begin{table}[t]
\centering\small
\begin{tabular}{lr}
\toprule
Term & Coefficient \\
\midrule
'''
    tex+='\n'.join(f'{label} & {value:.4f}'+r' \\' for label,value in zip(LABELS,p))
    tex+=r'''
\bottomrule
\end{tabular}
\caption{Final coefficients refitted on training plus validation data.
No standard errors or significance tests are reported.}
\label{tab:final-coefficients}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{final_time_effects.pdf}
\caption{Time contributions to the final selected utilities, with other attributes fixed.
Shading marks development-data predictor percentiles 5--95. For PT, access and waiting
times are fixed while in-vehicle duration and total time change together.
The plotted ranges use development data only. Panels have different scales.}
\label{fig:final-time-effects}
\end{figure}

'''
    pt=coverage[2]
    tex+=(f'The combined linear and log-time effect has derivative '
          r'$\partial V_j/\partial t_j=\beta_{t,j}+\beta_{\log}/(1+t_j)$. '
          f'For PT, holding access and waiting fixed, the derivative becomes positive above '
          f'{pt["stationary_point_minutes"]:.1f} minutes. This region covers {pt["positive_time_slope_pct"]:.2f}\\% '
          'of development rows when their PT alternative times are considered, regardless of chosen mode. '
          'Thus, improved predictive performance does not establish global behavioral monotonicity. '
          'These are conditional model sensitivities, not causal estimates.\n')
    (output/'utility_draft.tex').write_text(tex,encoding='utf-8')
    notes=f'''# 中文阶段总结：最终效用及行为解释

## 系数来源

固定最终 B 结构，使用 outer_assessment.json 已保存的 train+validation 重拟合系数。
源码哈希与人工核对版本一致；本脚本没有执行候选、拟合或 test 预测。
只将训练及验证 ID 对应的四种方式时间用于范围、分位数和导数计数，不使用选择标签。
扫描合并 CSV 时跳过 test ID，既不取其时间值也不计算其表现。

## 解释

各方式的时间项为 b_j*t_j + b_log*ln(1+t_j)，t_j 以小时计。
对分钟的导数是 (b_j+b_log/(1+t_j))/60；一次项系数为正，不代表整个时间效应为正。
图显示效用中的时间贡献，不是完整效用，也不是选择概率；四个子图坐标尺度不同。

- 费用共享系数为 {p[8]:.6f}，仅作用于 PT/car；其他条件固定时增加费用会降低自身选择概率。
- PT 接驳与等待额外系数分别为 {p[9]:.6f}、{p[10]:.6f}，单位为每小时。
  总时间包含这些组成项，额外系数表达相对车内时间的附加惩罚。
- PT 约 {pt['stationary_point_minutes']:.2f} 分钟后出现时间贡献回升，指增加车内时间而接驳/等待固定的情况。
  增加接驳或等待时间时，还要加上相应额外系数，不能直接套用该转折点。
- 开发数据 {pt['n']} 条记录中，{pt['positive_time_slope_rows']} 条的 PT 备选时间在正导数区间，约 {pt['positive_time_slope_pct']:.3f}%。
  这是备选项时间覆盖率，不是实际 PT 乘客比例，不是异常行为比例，也不是因果证据。
- 驾照与车辆拥有类别项反映条件关联；驾照没有被当成汽车硬可用性限制，汽车也可能包含乘客。
- 模型没有全局单调性保证，不能将长时间回升解释为已经证实的人类偏好。
- 当前输出没有标准误、显著性、置信区间；收敛和满秩不等于行为合理或因果识别。

## 分方式诊断

'''
    for item in coverage:
        point='非负时间内无驻点' if item['stationary_point_minutes'] is None else f"驻点 {item['stationary_point_minutes']:.2f} 分钟"
        notes+=f"- {item['mode']}: {point}；开发最大时间 {item['max_minutes']:.2f} 分钟；正时间导数记录 {item['positive_time_slope_rows']}/{item['n']}。\n"
    notes+='''
## 报告中文草稿

最终模型在主要开发数据范围内呈现随时间增加而下降、边际惩罚逐渐减弱的时间效应，
并对公共交通接驳、等待时间施加额外惩罚。PT 的长时间区间仍存在效用随时间增加而上升的局限。
因此，本项目应将预测提升与行为合理性分别评估，不将预测最优等同于发现真实行为规律。
保留该局限用于讨论；不依据已看过的 test 结果重新改选模型。
'''
    (output/'utility_zh.md').write_text(notes,encoding='utf-8')
    summary=dict(assessment_sha256=sha(assessment_path), selected_source_sha256=AUDITED_SOURCE,
                 data_sha256=sha(data_path), splits_sha256=sha(splits_path),
                 coefficients=coefficients, development_time_diagnostics=coverage,
                 scope='Saved final coefficients and development predictors only; no fit or test evaluation.')
    (output/'utility_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    for item in coverage:
        print(item['mode'], 'turn_minutes=', item['stationary_point_minutes'],
              'positive_slope_rows=', item['positive_time_slope_rows'], '/', item['n'])
    print('Saved analysis:', output.resolve())


if __name__=='__main__':
    main()
