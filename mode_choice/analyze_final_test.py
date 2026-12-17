"""Export existing final assessment as report tables. Standard library only.
Never calls a model, imports candidate code, fits parameters, or evaluates test.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--assessment", type=Path, help="Existing outer_assessment.json; defaults to run directory")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run_dir.resolve()
    assessment_path = args.assessment or root / "outer_assessment.json"
    if not assessment_path.is_file():
        raise FileNotFoundError(f"Existing assessment not found: {assessment_path}. Locate the saved JSON; do not rerun --assess.")
    data, selection = load(assessment_path), load(root / "selection.json")
    if data.get("selection_sha256") != digest(root / "selection.json"):
        raise ValueError("Assessment and selection hashes differ; inspect before reporting.")
    if data.get("refit") != "train_plus_validation" or data.get("not_search_feedback") is not True:
        raise ValueError("Unexpected final-assessment protocol.")
    if data.get("changed_implementation"):
        raise ValueError("Implementation changes recorded in assessment; inspect before reporting.")
    selected = next(c for c in selection["candidates"] if c["code_sha256"] == selection["code_sha256"])
    evidence = load(root / "evidence" / selected["evaluation"] / "result.json")
    if evidence["feature_names"] != data["feature_names"]:
        raise ValueError("Selected feature names differ between search and assessment.")
    rows = []
    for stage, label, metrics, fit in [
        ("validation_search", "Simple MNL", evidence["reference_validation"], None),
        ("validation_search", "Selected model", evidence["validation"], evidence["fit"]),
        ("test_final", "Simple MNL", data["reference_test"], data["reference_fit"]),
        ("test_final", "Selected model", data["test"], data["fit"])]:
        for key in ("mean_nll", "accuracy"):
            if not math.isfinite(float(metrics[key])):
                raise ValueError("Nonfinite saved metric.")
        if not 0 <= metrics["accuracy"] <= 1 or metrics["mean_nll"] < 0:
            raise ValueError("Invalid metric range.")
        if fit is not None and not fit.get("converged"):
            raise ValueError("Saved fit is not converged; inspect before reporting.")
        rows.append(dict(stage=stage, model=label, fitted_on="train" if stage=="validation_search" else "train_plus_validation",
                         evaluation_rows=metrics["n"], declared_features=(len(data["feature_names"]) if label=="Selected model" else data["reference_fit"]["declared_features"]),
                         mean_nll=metrics["mean_nll"], accuracy_pct=100*metrics["accuracy"]))
    if data["reference_test"]["n"] != data["test"]["n"]:
        raise ValueError("Test row counts differ.")
    baseline, model = data["reference_test"], data["test"]
    gain = 100*(model["accuracy"]-baseline["accuracy"])
    reduction = 100*(baseline["mean_nll"]-model["mean_nll"])/baseline["mean_nll"]
    output = args.output or root / "report_analysis" / "step03_final_test"
    output.mkdir(parents=True, exist_ok=True)
    with (output/"performance.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table = "| 阶段 | 模型 | 参数数 | 样本数 | Mean NLL | 准确率 |\n|---|---|---:|---:|---:|---:|\n"
    table += "\n".join(f"| {'搜索期验证' if r['stage']=='validation_search' else '最终测试'} | {r['model']} | {r['declared_features']} | {r['evaluation_rows']} | {r['mean_nll']:.6f} | {r['accuracy_pct']:.2f}% |" for r in rows)
    notes = f"""# 中文阶段总结：冻结模型的最终测试结果

{table}

## 评估流程

搜索时，各候选只用 train 拟合系数，用 validation NLL 选择结构。
冻结最终结构后，baseline 和所选模型都在 train+validation 上重新估计系数，再在保留 test 上评估。
因此，验证与测试两组数字不仅样本不同，使用的拟合系数也不同；不能将其差异解释成严格的同一模型泛化差距。
本脚本只读取已有 JSON；没有调用模型、重新训练、重算 test 或更改选择。

## 核实的结论

测试准确率由 {100*baseline['accuracy']:.2f}% 提高到 {100*model['accuracy']:.2f}%，
按未舍入数据计算提高 {gain:.2f} 个百分点；测试 Mean NLL 相对降低 {reduction:.2f}%。
两者最终拟合状态分别为 {data['reference_fit']['fit_status']} 和 {data['fit']['fit_status']}。
稳定性警告：baseline={data['reference_fit'].get('stability',{}).get('warnings',[])}；
所选模型={data['fit'].get('stability',{}).get('warnings',[])}。
数值诊断通过不证明行为合理、因果识别或有限极大似然解必然存在。

## 可用于报告的中文段落

冻结搜索得到的效用结构后，我们将简单 MNL 和所选模型的系数分别在训练集与验证集合并数据上重新估计，
并使用保留的 {model['n']:,} 条测试记录进行最终评估。所选模型包含 {len(data['feature_names'])} 个参数，
测试准确率达到 {100*model['accuracy']:.2f}%，相比 5 参数 baseline 的 {100*baseline['accuracy']:.2f}% 提高 {gain:.2f} 个百分点；
测试 Mean NLL 从 {baseline['mean_nll']:.4f} 降至 {model['mean_nll']:.4f}，相对降低 {reduction:.2f}%。
结果表明，本案例中搜索发现的结构优于这一简单 baseline；不能据此声称优于充分设计的人工 MNL、所有传统模型，
或证明诊断反馈带来改善。当前汇总指标没有提供配对预测或家庭级误差，不能生成显著性或置信区间。

## 后续讨论

B 是先前探索设置中的选择，应记录选择发生在最终 test 之前，以及验证阶段的选择依据。
不根据已看到的测试结果继续挑选、修改模型。
下一步分析最终重拟合的效用曲线及其长时间 PT 回升问题。
"""
    (output/"final_test_zh.md").write_text(notes, encoding="utf-8")
    tex = r"""% Requires \usepackage{booktabs}.
\begin{table}[t]
\centering
\small
\begin{tabular}{lrrr}
\toprule
Model & $K$ & Test NLL & Test acc. (\%) \\
\midrule
"""
    for r in rows[2:]:
        tex += f"{r['model']} & {r['declared_features']} & {r['mean_nll']:.4f} & {r['accuracy_pct']:.2f}" + r" \\" + "\n"
    tex += r"""\bottomrule
\end{tabular}
\caption{Final held-out test performance after utility-structure selection.
For both models, coefficients are refitted on the combined training and validation data.
$K$ denotes the number of fitted coefficients. Test performance is not search feedback.}
\label{tab:final-test}
\end{table}

"""
    tex += (f"After freezing the selected utility specification, both models were refitted "
            f"on the combined training and validation data and evaluated on {model['n']:,} held-out test observations. "
            f"The selected model achieved {100*model['accuracy']:.2f}\\% accuracy, "
            f"compared with {100*baseline['accuracy']:.2f}\\% for the simple MNL baseline "
            f"(a {gain:.2f}-percentage-point improvement). Mean NLL decreased from "
            f"{baseline['mean_nll']:.4f} to {model['mean_nll']:.4f}, a relative reduction of {reduction:.2f}\\%. "
            "These results demonstrate improvement over this simple baseline in the selected case; "
            "they do not establish superiority over a carefully specified richer manual model, "
            "robustness across independent searches, or the causal benefit of diagnostic feedback.\n")
    (output/"final_test_draft.tex").write_text(tex, encoding="utf-8")
    summary = dict(assessment_sha256=digest(assessment_path), selection_sha256=data["selection_sha256"],
                   selected_code_sha256=selection["code_sha256"], accuracy_gain_pp=gain,
                   nll_relative_reduction_pct=reduction, rows=rows,
                   final_fit_status=data["fit"]["fit_status"],
                   scope="Exports existing assessment only; no model call, refit or test evaluation.")
    (output/"final_test_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(table)
    print(f"\nTest accuracy improvement: {gain:.2f} percentage points")
    print(f"Test NLL relative reduction: {reduction:.2f}%")
    print("Saved analysis:", output.resolve())


if __name__ == "__main__":
    main()
