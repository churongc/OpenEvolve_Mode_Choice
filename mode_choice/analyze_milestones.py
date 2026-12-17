"""Export an audited single-run milestone table without executing candidates.
Uses Python standard library only. No model calls, model fitting, or test reads.
Structural descriptions below were manually audited against this run's source.
Hashes bind those descriptions to the inspected source, not arbitrary future runs.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

# AUDITED_SPECS is filled with the exact source SHA256 values of inspected files.
AUDITED_SPECS = {'0': {'sha256': '4b52b5abd4b12c94b831601f796f051b7f0dfee38daddcb1c115008d2cfe157e', 'features': 5, 'zh': '共享时间、共享费用、3 个常数项', 'en': 'Shared time and cost; three ASCs'}, '1': {'features': 8, 'zh': '方式特定时间、共享费用、3 个常数项', 'en': 'Mode-specific time; shared cost; three ASCs', 'sha256': 'd853eb8076c723a55e09c4fb45acdd96cd8766c8f6db0cceb547b06e337f97cf'}, '6': {'features': 10, 'zh': '方式特定时间＋PT 接驳和等待项', 'en': 'Mode-specific time and PT access/wait terms', 'sha256': '80188db4f9d5b224c9e75353482a72b9122ed7fc7d8d8d0266f6e42b0e835441'}, '8': {'features': 13, 'zh': '第 6 轮结构＋汽车驾照和车辆拥有类别项', 'en': 'Proposal 6 specification + car license/ownership terms', 'sha256': 'ce20c79d1909ce3cf5325bada815abd0ae819f0012d6d11a4921b73e8b1239a4'}, '14': {'features': 14, 'zh': '第 8 轮结构＋共享对数时间项（索引已修正）', 'en': 'Proposal 8 specification + shared log-time term', 'sha256': 'bc55a65963fe376c99c55f906d322a022ad8561ba6912bba2c77ce483f8e1bb0'}}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = args.output or root / "report_analysis" / "step02_milestones"
    manifest = load(root / "manifest.json")
    selection = load(root / "selection.json")
    if load(root / "status.json").get("stage") != "complete":
        raise ValueError("Expected a complete run.")
    selected = next(c for c in selection["candidates"] if c["code_sha256"] == selection["code_sha256"])
    selected_evidence = load(root / "evidence" / selected["evaluation"] / "result.json")
    candidates = {}
    for path in (root / "evaluation_attempts").glob("*/request.json"):
        request = load(path)
        index = request.get("context", {}).get("proposal_index")
        if request.get("phase") != "proposal" or index not in (1, 6, 8, 14):
            continue
        outcome = load(path.with_name("outcome.json"))
        if outcome.get("status") != "complete":
            continue
        if index in candidates:
            raise ValueError(f"Multiple complete evaluations at proposal {index}; inspect before using this audited table.")
        code_hash = hashlib.sha256(path.with_name("source.py").read_bytes()).hexdigest()
        if code_hash != request["code_sha256"] or code_hash != AUDITED_SPECS[str(index)]["sha256"]:
            raise ValueError(f"Source hash differs from manually audited proposal {index}.")
        key = outcome["result"]["details"]["evaluation"]
        candidates[index] = load(root / "evidence" / key / "result.json")
    baseline_candidates = [c for c in selection["candidates"]
                           if c["code_sha256"] == AUDITED_SPECS["0"]["sha256"]]
    if len(baseline_candidates) != 1:
        raise ValueError("Expected the audited simple baseline in frozen selection records.")
    baseline = load(root / "evidence" / baseline_candidates[0]["evaluation"] / "result.json")
    candidates[0] = baseline
    if set(candidates) != {0, 1, 6, 8, 14}:
        raise ValueError("One or more milestone evaluations are missing.")
    if selection["code_sha256"] != AUDITED_SPECS["14"]["sha256"]:
        raise ValueError("Frozen selection is not audited proposal 14.")

    rows = []
    for index in (0, 1, 6, 8, 14):
        evidence, spec = candidates[index], AUDITED_SPECS[str(index)]
        val, fit = evidence["validation"], evidence["fit"]
        if len(evidence["feature_names"]) != spec["features"] or fit["effective_rank"] != spec["features"]:
            raise ValueError(f"Unexpected dimension/rank at proposal {index}.")
        rows.append(dict(proposal=index, structure_zh=spec["zh"], structure_en=spec["en"],
                         declared_features=spec["features"], effective_rank=fit["effective_rank"],
                         validation_rows=val["n"], validation_nll=val["mean_nll"],
                         validation_accuracy_pct=100*val["accuracy"], fit_status=fit["fit_status"],
                         source_sha256=spec["sha256"]))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "milestones.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    headers = "| 阶段 | 结构概述 | 参数数／有效秩 | 验证 NLL | 验证准确率 |\n|---|---|---:|---:|---:|\n"
    body = "\n".join(f"| {'Baseline' if r['proposal']==0 else '第 '+str(r['proposal'])+' 轮'} | {r['structure_zh']} | {r['declared_features']}／{r['effective_rank']} | {r['validation_nll']:.6f} | {r['validation_accuracy_pct']:.2f}% |" for r in rows)
    by = {r['proposal']: r for r in rows}
    gain8 = by[8]['validation_accuracy_pct'] - by[6]['validation_accuracy_pct']
    gain14 = by[14]['validation_accuracy_pct'] - by[8]['validation_accuracy_pct']
    nll14 = by[8]['validation_nll'] - by[14]['validation_nll']
    notes = f"""# 中文阶段总结：关键候选的结构与预测表现

{headers}{body}

## 数据和读取范围

同一家庭分组划分；以上候选都只用训练集拟合，在同一验证集比较。
本脚本只读取已保存的证据，不执行候选代码、不重新拟合、不读取 test。
结构解释已人工核对实际源码，并用 SHA256 绑定到这些源码；不是根据特征名称自动猜测。
这是一轮搜索中的候选比较，不是独立重复实验，也不是预先设计的消融实验。
表中阶段按时间排序，不表示每一个候选都是上一行候选的直接子代。

## 值得保留的观察

1. 从共享时间系数改为方式特定时间系数后，第 1 轮验证 NLL 降低。
2. 第 6 轮具有方式特定线性时间、共享费用、PT 接驳和等待项，没有对数时间项。
3. 相比第 6 轮，第 8 轮增加了三个汽车特定项：驾照、I(O>=1)、I(O>=2)。
   两个源码的结构差别就是这三个项；所有参数均按同一拟合流程重新估计。
   准确率提高 {gain8:.2f} 个百分点；NLL 从 {by[6]['validation_nll']:.6f} 降到 {by[8]['validation_nll']:.6f}。
   这支持“本次候选比较中，加入这组属性伴随主要性能提升”，但不区分三个项各自贡献，也不是因果解释。
4. 第 14 轮相对第 8 轮增加一个各方式共享系数的 log(1+t_j) 特征；t_j 以小时计。
   两者其余实际特征一致。验证 NLL 再降低 {nll14:.6f}，准确率变化 {gain14:+.2f} 个百分点。
   按验证 NLL 选择最终模型，因此最终准确率并非全部候选中的最高值。
5. 第 12 轮曾发生列索引错位，费用覆盖 PT/car 的对数项，部分名称与内容不一致，且有空列。
   第 14 轮的修改明确修正了此错误，最终选中代码没有这个错位。
   这是一个观察到的实现修正案例，不证明框架可以自动发现所有语义错误。

## 效用结构（不是最终重拟合系数）

Baseline: V_j = ASC_j + beta_t*t_j + beta_c*c_j, ASC_walk=0。
第 1 轮: beta_t 改为 beta_(t,j)。
第 6 轮: 第 1 轮 + PT 特定 beta_a*a + beta_w*w；walk/cycle 零费用占位不形成单独参数。
第 8 轮: 第 6 轮 + car 特定 beta_L*L + beta_1*I(O>=1) + beta_2*I(O>=2)。
第 14 轮: 第 8 轮 + 各方式共享 beta_log*log(1+t_j)。
O 是数据中的车辆拥有类别，不直接当作车辆数量；驾照项是偏好/关联项，不是汽车硬可用性规则。

## 报告草稿（中文）

在本次搜索轨迹中，主要预测改善伴随着解释变量的扩展，而不仅是非线性函数形式的变化。
从包含方式特定时间及公共交通时间组成项的候选，扩展到加入汽车驾照和车辆拥有类别项的候选后，
验证准确率显著提高。最终线性与对数时间组合进一步改善了验证 NLL，但准确率略有下降。
因此，搜索结果应被描述为效用结构及变量组合的发现，而不是仅靠非线性时间变换带来全部提升。
以上是一次事后候选分析；不构成诊断反馈有效性的因果检验或跨运行稳定性的证据。

## 下一步

用已经保存的 outer_assessment.json 生成最终测试表；不要重新执行 --assess。
正式测试表的系数在 train+validation 上重拟合，与本表的搜索期训练系数区分。
"""
    (output / "milestones_zh.md").write_text(notes, encoding="utf-8")
    tex = r"""% Requires \usepackage{booktabs,tabularx}.
% A two-column paper can use table* instead of table.
\begin{table}[t]
\centering
\small
\begin{tabularx}{\linewidth}{lXrrr}
\toprule
Stage & Utility specification & $K$ & Val. NLL & Acc. (\%) \\
\midrule
"""
    for row in rows:
        label = "Baseline" if row['proposal'] == 0 else f"Proposal {row['proposal']}"
        tex += f"{label} & {row['structure_en']} & {row['declared_features']} & {row['validation_nll']:.4f} & {row['validation_accuracy_pct']:.2f}" + r" \\" + "\n"
    tex += r"""\bottomrule
\end{tabularx}
\caption{Selected milestones from one search on a fixed household-grouped split.
All coefficients are fitted on training data; metrics use the same validation set.
$K$ is the number of declared coefficients and equals the effective rank for these models.
Rows are chronological milestones, not a claim of consecutive parent--child lineage.
The final model is selected by validation NLL. This is a post-hoc candidate comparison,
not a preregistered ablation study.}
\label{tab:search-milestones}
\end{table}

"""
    tex += (f"The largest observed improvement among these milestones coincided with adding "
            f"car-specific license and household car-ownership category indicators (proposals 6 and 8): "
            f"validation NLL decreased from {by[6]['validation_nll']:.4f} to {by[8]['validation_nll']:.4f}, "
            f"and accuracy increased by {gain8:.2f} percentage points. "
            f"Adding a shared log-time term in the final correctly implemented specification "
            f"further reduced NLL to {by[14]['validation_nll']:.4f}, while accuracy decreased slightly. "
            "Thus, the observed gains involve both predictor inclusion and functional-form changes; "
            "they should not be attributed entirely to nonlinear time transformations. "
            "These single-run comparisons do not identify individual feature contributions or "
            "establish the causal effectiveness of diagnostic feedback.\n")
    (output / "milestones_draft.tex").write_text(tex, encoding="utf-8")
    (output / "milestones_provenance.json").write_text(json.dumps(dict(
        run=root.name, manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        rows=rows, scope="Saved train-fit / validation evidence only; no test read or execution."), indent=2, ensure_ascii=False), encoding="utf-8")
    print(headers+body)
    print("\nSaved analysis:", output.resolve())


if __name__ == "__main__":
    main()
