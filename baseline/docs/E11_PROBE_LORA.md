# E11: Guideline Probe LoRA

> **状态**：脚手架已实现（2026-07-06）  
> **论文角色**：非对称 falsification 的**可训练**版本（替代 monolithic E8 5-class SFT）

---

## 1. 思路

Track 1 官方 4 类负标签 = 4 个 **二元 guideline probe**（ENT / SCO / CAU / CON）。

| 对比 | E8 monolithic | E11 Probe LoRA |
|------|---------------|----------------|
| 任务 | 5-class 对称分类 | 4× violated / not_violated |
| 默认 | 易塌缩为 Supported | 全 NO → **Supported** |
| 证据 | v0 full bundle | **Hybrid top-5**（与 E5 对齐） |
| 融合 | 直接输出类 | **PROBE_PRIORITY** 非对称融合 |

---

## 2. 数据

每句生成 **4 条** SFT 样本（每 probe 一条）：

```
gold 含 Entity     → ENT probe: violated，其余 not_violated
gold 仅 Supported → 四个 probe 均 not_violated
```

训练集：`train3033` + balance（每 probe violated 过采样至 120）  
验证集：`dev300`，不做 balance

```bash
bash scripts/run_e11.sh build
# -> outputs/lora/e11/train_probe_sft.jsonl
# -> outputs/lora/e11/dev_probe_sft.jsonl
```

---

## 3. 训练

单模型 multi-probe SFT（prompt 内嵌 probe 类型）：

```bash
bash scripts/run_e11.sh train
# config: finetune/configs/qwen25_3b_lora_e11.yaml
# adapter: outputs/lora/checkpoints/qwen25_3b_e11/final/
```

---

## 4. 推理

每句跑 4 次 probe → `fuse_probe_verdicts()` → 最终标签：

```bash
bash scripts/run_e11.sh infer
bash scripts/run_e11.sh eval
```

输出：
- `outputs/dev300_lora_e11_probe.jsonl`
- `outputs/dev300_lora_e11_probe_decisions.jsonl`

---

## 5. 模块

| 文件 | 职责 |
|------|------|
| `finetune/probe_prompts.py` | probe SFT prompt + 解析 |
| `finetune/probe_dataset_builder.py` | hybrid top-5 数据 |
| `finetune/probe_balance.py` | violated 过采样 |
| `finetune/probe_fusion.py` | 4 probe → 1 label |
| `finetune/infer_probe_lora.py` | dev300 推理 |
| `scripts/build_probe_dataset.py` | 数据 CLI |
| `scripts/run_e11.sh` | 一键流水线 |
| `scripts/test_probe_e11.py` | 单元测试 |

---

## 6. 成功标准（dev300）

| 指标 | E8 v2a | E11 目标 |
|------|--------|----------|
| Macro-F1 | 0.215 | **≥ 0.28** |
| PEM | 0.687 | **≥ 0.65** |
| Score | 0.451 | **≥ 0.47** |

---

## 7. 后续

- [ ] 4 独立 adapter（每 probe 一个）vs 单模型 ablation  
- [ ] Stage-1 Supported gate + probe（E12 组合）  
- [ ] 与 E5 ensemble：probe 仅 override E5=Supported 且 violated  

---

*维护：`baseline/docs/E11_PROBE_LORA.md`*
