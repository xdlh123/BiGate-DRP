# 数据精确溯源说明（p3_data_provenance）

> 用途：可直接用于 Methods 章节的数据事实清单。
> 生成方式：`compare/cold_start_checks/scripts/fp_p3_provenance.py` 读取原始 CSV/NPY 实测，非人工誊抄；
> 文中所有计数、分位点、维度均由脚本现场统计，哈希由 `md5sum` 计算。
> 统计主机：容器 `gpu-container`，`/path/to/project/pre_train/data/raw/`（即 `/workspace/.../data/raw`）。

---

## 1. 响应数据：来源、合并与规模

### 1.1 原始文件（三份，实测）

| 文件 | 行数 | 唯一细胞系 | 唯一药物 | 字节数 | MD5 |
|---|---:|---:|---:|---:|---|
| `GDSC.csv` | 268,563 | 1,285 | 209 | 15,997,707 | `b96573bea87f0a12634e83f63d7e9a8d` |
| `CCLE.csv` | 16,705 | 1,285 | 13 | 1,119,643 | `5e77be446b0949b70e42a4cc0f60c27a` |
| `new_drugresponse.csv` | 285,268 | 1,285 | 222 | 16,983,653 | `19b47067b4f51240441a07eb23febb63` |

### 1.2 合并关系（可写进 Methods 的硬事实）

- **285,268 = 268,563 + 16,705**：`new_drugresponse.csv` 恰为 `GDSC.csv` 与 `CCLE.csv` 的**并集**，行数完全相加，无丢行。
- **药物数 222 = 209 + 13**：两文件的 `DRUG_ID` 集合**互斥**，CCLE 仅补充 13 种 GDSC 未覆盖的药物。
- **细胞系数 1,285**：两文件细胞系集合相同，CCLE 未引入新细胞系，只在同一批细胞系上补测了 13 种药物。
- **重复对 (DRUG_ID, CELL_ID) 数量 = 0**：GDSC 与 CCLE 的配对交集为空（overlap = 0），合并后亦无重复对。合并实现在 `pre_train/data/loader.py::build_label_index()`，以 `(drug_id, cell_id)` 为字典键，天然去重；实测未触发任何覆盖。
- **缺失值**：`value` 列 NaN 计数 = 0，合并前后均无空响应。

### 1.3 去重与异常值处理规则（据实说明，勿夸大）

| 环节 | 实际做法 | 备注 |
|---|---|---|
| 响应值去重 | 以 `(DRUG_ID, CELL_ID)` 为唯一键，重复则后者覆盖 | 实测重复 0，覆盖未发生 |
| 响应值异常值 | **未做截断、未剔除离群点**（保留原始极值 −10.437 / 11.414） | 论文中不应声称"已去除离群值" |
| 组学缺失值 | `np.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)`（`loader.py`） | 缺失被编码为 0，而非插补或掩码，需在 Methods 明示 |
| 细胞系筛选 | 未按组织/癌种二次筛选，1,285 全部保留 | — |

### 1.4 必须如实标注的两点局限

1. **GDSC1 / GDSC2 版本无法从文件内区分**：`GDSC.csv` 表头为 `DRUG_ID, CELL_ID, label, value, tissue, cancer_type`，**没有版本列**，也没有下载日期元信息。因此不能声称"分别使用 GDSC1 与 GDSC2 并做交叉校验"；只能写"GDSC 汇总表（单一文件，含 209 种药物）"。
2. **CCLE 的角色是"补药物"而非"补细胞系"**：它只增加 13 种药物、不增加细胞系。审稿人若问"CCLE 是否提供独立验证集"，答案是否定的。

---

## 2. log-IC50 的数值范围与单位

### 2.1 分布（全部 285,268 条）

| 统计量 | 数值 |
|---|---:|
| n | 285,268 |
| min | −10.43733 |
| max | 11.41377 |
| mean | 1.90007 |
| std（总体） | 2.58966 |
| p1 | −5.51681 |
| p5 | −3.31308 |
| p25 | 0.57198 |
| p50（中位数） | 2.39686 |
| p75 | 3.67946 |
| p95 | 5.21951 |
| p99 | 6.77186 |

分来源：GDSC 子集 n=268,563（mean 1.91425，std 2.62224，min/max 同全体）；CCLE 子集 n=16,705（mean 1.67215，std 1.98034，min −6.59596，max 6.99735）——CCLE 值域明显更窄，符合其仅覆盖 13 种药物的事实。

### 2.2 单位判定：**ln(µM)**（不是 log10）

判定依据（脚本内 `unit_check`）：

- 若按 **ln(µM)**：中位数 2.39686 → `exp(2.397) ≈ 11.0 µM`，落在常见 IC50 区间；
- 若按 **log10(µM)**：同一中位数 → `10^2.397 ≈ 249 µM`，接近"不敏感"上限，与实际药物筛选分布不符。

故报告中一律按 **原始 log-IC50（ln µM）** 尺度给出 `MSE / RMSE / MAE / PCC / R²`，未做任何反变换。指标尺度一致性由 `fp_collect.py` 与 `fp_build_summary.py` 统一控制。

---

## 3. 癌种与药物靶点通路

- **癌种（cancer types）：42 个**（`tissue` 之外的 `cancer_type` 列唯一值计数）。
  样本量前 10：Non-Small Cell Lung Carcinoma 21,534；Melanoma 16,428；Small Cell Lung Carcinoma 15,540；Colorectal Carcinoma 14,874；Breast Carcinoma 13,542；Other Solid Cancers 13,542；Ovarian Carcinoma 13,098；Glioblastoma 11,766；Pancreatic Carcinoma 10,212；Neuroblastoma 9,546。
- **靶点通路（target pathways）：23 个**，222 种药物**全部完成映射**（未映射 0）。
  药物数前 8：Other 35；Other, kinases 23；RTK signaling 22；PI3K/MTOR signaling 21；ERK MAPK signaling 14；Cell cycle 12；Mitosis 11；Chromatin histone acetylation 10。
  > 说明：`Other` 与 `Other, kinases` 合计 58 种药物属粗粒度归类，若审稿人要求"通路级可解释性"，这两类不可作为机制证据。

---

## 4. 细胞系多组学维度与基因图结构

### 4.1 特征维度（CSV 列数 − 1，首列为细胞系 ID，已核对表头首字段为空）

| 模态 | 描述符 | 原始特征维度 | 图分支基因节点 |
|---|---|---:|---:|
| 转录组 transcriptomics | driver / cpv | **594** / **98** | 594 / 98 |
| 蛋白组 proteomics | driver / cpv | **223** / **40** | — |
| 甲基化 methylation | driver / cpv | **490** / **90** | — |
| CRISPR-Cas9 | driver / cpv | **561** / **93** | — |

（CSV 实测列数：driver 595 / 224 / 491 / 562，cpv 99 / 41 / 91 / 94。）

### 4.2 基因节点与图

| 项 | 数值 | 文件 |
|---|---:|---|
| 驱动分支基因节点数 | **594** | `driver_genes.npy`（MD5 `b422fdc15ba162c98e749dbcdfb92938`） |
| 敏感性分支基因节点数 | **98** | `matched_genes.npy`（MD5 `c681f41b08ed410ebaa6c99ff68fe071`） |
| 细胞–基因邻接（驱动） | 1285 × 594 | `adj_cg_driver.npy` |
| 药物–基因邻接（驱动） | 222 × 594 | `adj_dg_driver.npy` |
| 细胞–基因邻接（敏感性） | 1285 × 98 | `cpv_cg.npy` |
| 药物–基因邻接（敏感性） | 222 × 98 | `cpv_dg.npy` |
| 基因嵌入维度（ESM-2） | **256** | `gene_embed_dim=256`（`models/model.py`） |

> 两个图分支的基因节点数不同（594 vs 98），因此模型对两条分支分别建图、分别用 ESM-2 嵌入投影到 `hidden_dim` 后融合；不存在"共享同一基因集"的假设。

---

## 5. 划分规模（以 Cold-Drug 为例，实测 npz）

`shared_splits/cold_drug_seed{0,42,256,114514,3407}.npz` 含 `cells / drugs / split` 三列（长度均 285,268）：

| 子集 | 配对数 | 药物数（seed 0） |
|---|---:|---:|
| train | 228,728 | 178 |
| val | 28,270 | 22 |
| test | 28,270 | 22 |

- **药物层面完全互斥**：train/val/test 三者 `DRUG_ID` 交集均为 **0**；细胞系 1,285 全部参与（按药物互斥，非细胞互斥）。
- 5 个种子仅划分不同，规模一致（train 228,728–228,729，val/test 28,269–28,270）。

---

## 6. 复现命令

```bash
# 溯源统计（容器内）
docker exec gpu-container bash -lc 'cd /path/to/project/pre_train && \
  python3 -u /path/to/project/compare/cold_start_checks/scripts/fp_p3_provenance.py'

# 原始文件哈希
cd /path/to/project/pre_train/data/raw && md5sum GDSC.csv CCLE.csv new_drugresponse.csv
```

---

## 7. 结论摘要（一句话版）

响应数据由 **GDSC（209 药）与 CCLE（13 药）两个文件按 `(DRUG_ID, CELL_ID)` 并集合并**而成，共 **285,268 条 / 1,285 细胞系 / 222 药物**，无重复、无缺失、无离群剔除；标签为 **ln(µM)** 尺度的 log-IC50（中位数 11.0 µM 可佐证）；覆盖 **42 癌种 / 23 靶点通路**；细胞系特征覆盖四组学（594/223/490/561 及 98/40/90/93），基因图分别为 **594（驱动，ESM-2 256 维）** 与 **98（敏感性）** 个节点。
