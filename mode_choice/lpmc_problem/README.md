# LPMC integration — revision 4

只更新 `mode_choice/lpmc_problem/` 和父目录的 `__init__.py`。不修改 OpenEvolve、公共 harness、数据 CSV、现有划分、订阅配置或历史结果。评分仍为 `1 / (1 + validation_NLL / baseline_validation_NLL)`，参数仍由训练数据做无正则 MNL 最大似然拟合。

## 安装与先验检查（不调用 GPT，不消耗订阅额度）

等待正在运行的实验结束，或按现有 harness 暂停流程退出后，将 ZIP 内的 `mode_choice` 合并到项目根目录，覆盖任务文件。保留原来的 data、code、results、订阅 YAML 和 runs。请勿在实验仍运行时替换文件。

在 Ubuntu 的项目目录、原有 Python 环境中执行：

```bash
python -m mode_choice.lpmc_problem.selfcheck
python -m mode_choice.lpmc_problem.check
```

第一条检查合成数据上的数值方法、诊断和家庭分组逻辑。第二条通过现有隔离执行边界检查完整训练/验证流程。预期 baseline 验证 NLL 约 0.914881，logtime 约 0.895084。两条均不评估 test，不发送模型请求。后者会在 `mode_choice/results/lpmc_offline_check/` 写入新证据。

需要复查旧的最佳结构时，使用新的输出目录：

```bash
python -m mode_choice.lpmc_problem.review \
  --candidate runs/mode_choice/lpmc_luna_64_long_01/selected_policy.py \
  --output mode_choice/results/final_review_v4_01
```

此步骤同样离线，仅重新训练并检查 train/validation；不改旧实验，不运行 `--assess`。

## 拟合与稳定性

训练数据内做相对 walk 的效用变换、尺度处理和带列选主元的 QR 降秩，然后使用带线搜索的 Newton。必要时以同一目标继续 L-BFGS-B。移除的零列、共同列及相关列以原特征空间中的零系数记录，原声明特征数与有效秩分别保留。QR 相对秩阈值 1e-10。

主拟合要求有限目标、有限参数、QR 坐标中最大梯度 <=1e-6；总拟合预算 300 秒。真正失败的候选仍拒绝，保留失败诊断，不编造分数。不保证任意候选都能收敛。

小梯度也可能出现在弱识别或分离问题中，因此额外做最多 8 步更严格的继续优化，记录参数变化、预测概率变化及 Hessian 曲率。`numerical_converged` 与 `fit_status` 分开，稳定性风险会产生 warning。**这些是启发式诊断，不是有限 MLE 存在性、参数可识别性或统计稳定性的证明。** warning 本身不扣分、不拒绝候选，也不引入正则项；继续优化可能产生很小的预测差异。

## 动态反馈如何生成

`details["feedback"]` 是本地代码根据每个候选的实际拟合结果动态生成的文字，不是额外调用 LM 来分析。固定的是检测规则和文字格式，数值、触发事项、方向及区间来自当前候选。现有 harness 在候选被选为父候选时传递这段反馈；并非每次都发送整个历史。

三种开关：

| 参数 | 附加给 LM 的任务反馈 | 行为探针 |
|---|---|---|
| `--lpmc-feedback off` | 无 | 不运行 |
| `--lpmc-feedback metrics` | train/validation 指标、秩及拟合诊断 | 不运行 |
| `--lpmc-feedback diagnostic`（默认） | 上述内容及当前候选触发的行为诊断 | 运行 |

三组使用相同拟合器及 NLL 评分。off 仅关闭本任务新增的反馈，公共 harness 原本的分数反馈仍存在。metrics 也包含拟合诊断，适合比较“额外行为反馈”的贡献。

行为探针使用训练集预测变量：四种方式时间各变化 1 分钟，PT/car 费用变化 0.1 GBP，另检查 PT access/waiting 时间。PT 总时间与改变的分量同步；其他字段固定。常见范围取该变量 p05..p95，尾部样本与外推单独报告；范围边缘可用反向差分，但结果方向统一为属性增加。样本是刻意覆盖范围的检查点，**增加次数/检查次数不是总体发生比例**。in_range 仅表示相关变量在各自观察范围内，不保证联合状态真实可行。

诊断允许“时间惩罚逐渐钝化”，不要求二次项必须为负，不增加硬性单调约束或行为惩罚。时间/费用升高后自身概率升高只是提示。未检测到问题也不证明全局单调；探针执行失败记为 unavailable，不因此拒绝已有效评分的候选。这些检查不是因果估计。

walk/cycle 费用仍是零占位值，不编辑 CSV。显式输入字段白名单排除标签、ID、划分字段；后续恢复 household ID 也不会提供给候选程序。

## 从简单的 60% baseline 开始新实验

过去的 32 特征初始程序是 LM 从头生成的，简单 baseline 当时只是评分参照。要明确从 5 特征 baseline 开始：

```bash
python -m mode_choice.lpmc_problem.prepare_start \
  --output mode_choice/results/simple_start_v4_01
```

该命令离线生成并评分初始化包。随后先预览新的实验目录：

```bash
python -m evolve_harness \
  --problem mode_choice.lpmc_problem.problem:PROBLEM \
  --output runs/mode_choice/lpmc_feedback_v4_trial_01 \
  --llm-config mode_choice/luna_subscription_long.yaml \
  --initial-from mode_choice/results/simple_start_v4_01 \
  --lpmc-feedback diagnostic \
  --iterations 3
```

**上述预览不消耗模型额度；添加 `--run` 后才会真实调用模型并消耗订阅额度。** 本更新不改变模型服务、计费或回退设置。初次检查通过之前不要开始长搜索。初始化与修复可能增加调用数，iterations 不是严格调用上限。

数值协议有变化，后续请建立新实验，不要把新版任务接到旧 checkpoint 上并混用分数。比较反馈组时，固定初始化、拟合器、划分、模型、预算，并进行多次独立搜索；不同搜索种子仍复用同一验证集，不是独立数据验证。

## 家庭分组工具（需要真实 ID 映射）

现有数据缺少经核实的家庭 ID，本更新不会猜测或自动改变划分。取得覆盖全部 obs_id 的可靠映射 CSV（列名 `obs_id,household_id`）后，可先只审计：

```bash
python -m mode_choice.lpmc_problem.group_splits --mapping PATH_TO_VERIFIED_MAPPING.csv
```

添加 `--output mode_choice/data/splits_grouped_v4.json` 才创建新划分，不覆盖旧文件。默认 preserve-test 保留原始 test；若家庭跨原始 train/test，工具报错。`--policy full` 明确允许重新分组划分全数据，需要先决定实验设计；重新划分不能让过去已经看过的观测变成真正未见的数据。该工具按家庭随机分配，不保证方式比例完全一致。

使用新划分时，初始化和搜索均指定同一个 `--lpmc-splits` 路径；有自定义数据时也同时指定 `--lpmc-data`。家庭 ID 映射必须与处理后的 obs_id 对应，不能按未经核实的行号拼接。

## 离线比较与统计

每个有效候选保存数据/划分哈希和训练概率四舍五入到 8 位小数后的指纹。指纹一致仅说明这些训练行的离散化预测相同，不等于函数全局相同；不自动删除候选或改变档案策略。

```bash
python -m mode_choice.lpmc_problem.summarize \
  --run runs/mode_choice/lpmc_luna_64_long_01 \
  --output mode_choice/results/long_01_summary_v4.csv
```

汇总现有记录，不补跑拟合。旧记录缺失的新诊断留空；统计区分初始化、候选尝试和最终选择，重试也单独计数。若要比较明确知道关系的两个新版评分结果：

```bash
python -m mode_choice.lpmc_problem.compare_results \
  --parent-result PATH_TO_PARENT_RESULT.json \
  --candidate-result PATH_TO_CANDIDATE_RESULT.json \
  --output mode_choice/results/explicit_comparison_v4.json
```

工具核对同一数据、划分和拟合器，输出指标变化、增删特征名及诊断。相同名称仍可能对应改变的公式。目前任务 evaluate 接口不提供可靠的真实父候选身份，**没有自动注入父子差异提示**，也不把时间上前一个候选误当父候选。这是离线显式比较工具。

## 验证与尚存限制

交付前未调用 LM、未评估 test。合成测试检查梯度/Hessian、尺度和重复/零/共同列、分离警告、探针方向与 PT 一致性、家庭分组。实际 train/validation 回归复现 baseline/logtime；对已检查的最终结构作独立人工重建得到 NLL 0.699964043、准确率 72.76794%、有效秩 37（原声明 38），本次稳定性检查未发现 warning。该结果是复现，不是新增提升，也不是泛化保证。

反馈路由、off/metrics 开关及有界摘要已检查。助手环境不允许 bubblewrap 的 NETLINK_ROUTE 创建，完整隔离执行需在你的 Ubuntu 运行上述默认 check；未通过时请停止新推理并提供报错，不要绕过隔离。

四种方式全可用的假设保持不变；数据定义、可用性与家庭分组仍需结合项目目标核实。搜寻和最终选择反复使用同一个 validation，会有选择过拟合风险。最终实验设计与模型冻结后才使用保留 test；不要在调试中运行 --assess。
