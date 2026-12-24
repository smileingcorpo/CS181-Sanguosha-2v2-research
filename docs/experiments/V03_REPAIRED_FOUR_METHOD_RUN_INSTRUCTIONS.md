# 修复版 v0.3 四路线并行实验：运行指令

统一前提：四台设备均使用 Git 提交 `59af422`，规则为 `v0.3`。每个人只写自己的输出目录，不要修改其他人的目录或共享 README。

统一输出根目录：

```text
generated_data/repaired_v03_parallel_59af422/
```

## 负责人一：增强版 MCTS

输出目录：`device_01_mcts`

说明：下面使用仓库现有的增强 MCTS 复核入口。该入口还会同时生成结构化概率和搜索对照结果；正式四算法统一决赛前，需使用统一评测入口固定 `budget=4096`、`horizon=24`。
```powershell
python -B -m experiments.evaluation.v03_enhanced_benchmark `
  --out generated_data/repaired_v03_parallel_59af422/device_01_mcts/enhanced_benchmark `
  --seed 2026121601 `
  --workers 6 `
  --struct-pairs 30 `
  --mcts-pairs 30 `
  --timed-pairs 30 `
  --search-pairs 30
```

## 负责人二：概率推断 + 对抗搜索

输出目录：`device_02_belief_search`

```powershell
python -B -m experiments.evaluation.expanded_search_study `
  --out generated_data/repaired_v03_parallel_59af422/device_02_belief_search/depth_sweep `
  --ruleset v0.3 `
  --pairs 40 `
  --seed 2026121602 `
  --depths 2 3 4 `
  --evaluators material_judgment `
  --opponents fixed probability `
  --samples 8 `
  --workers 4
```

## 负责人三：MAPPO

分别运行三次；每次只修改 `--seed` 和输出目录中的 seed 编号。

### seed 11

```powershell
python -B -m experiments.training.train_mappo `
  --out generated_data/repaired_v03_parallel_59af422/device_03_mappo/seed_11 `
  --steps 1000000 `
  --ruleset v0.3 `
  --seed 11 `
  --critic-mode centralized `
  --opponent balanced `
  --device cpu `
  --threads 1 `
  --n-envs 8 `
  --horizon 128 `
  --hidden 128 `
  --epochs 4 `
  --minibatch 256 `
  --learning-rate 3e-4 `
  --clip 0.2 `
  --entropy 0.01 `
  --gamma 1.0 `
  --gae-lambda 0.95 `
  --eval-every 50000 `
  --eval-pairs 30 `
  --final-pairs 100 `
  --validation-seed 90000000 `
  --test-seed 95000000 `
  --validation-opponents balanced `
  --final-opponents balanced random aggressive `
  --save-best-validation `
  --archive-full `
  --save-evaluation-rows
```

### seed 22

将上条命令中的：

```text
--out .../device_03_mappo/seed_11
--seed 11
```

替换为：

```text
--out .../device_03_mappo/seed_22
--seed 22
```

### seed 33

将上条命令中的：

```text
--out .../device_03_mappo/seed_11
--seed 11
```

替换为：

```text
--out .../device_03_mappo/seed_33
--seed 33
```

## 负责人四：论文参考 VDMA

分别运行三次；主方法使用 `vdma_core`。

### seed 11

```powershell
python -B -m experiments.training.paper_vdma.train `
  --out generated_data/repaired_v03_parallel_59af422/device_04_vdma/seed_11 `
  --mode vdma_core `
  --seed 11 `
  --ruleset v0.3 `
  --opponent balanced `
  --steps 1000000 `
  --n-envs 8 `
  --horizon 32 `
  --hidden 64 `
  --mix-hidden 32 `
  --gamma 0.999 `
  --actor-lr 1e-4 `
  --critic-lr 1e-3 `
  --entropy 0.01 `
  --target-every 400 `
  --eval-every 100000 `
  --eval-pairs 30 `
  --validation-seed 106800000 `
  --validation-opponents balanced fixed aggressive `
  --save-best-validation `
  --archive-full
```

### seed 22、seed 33

分别将上条命令中的：

```text
--out .../device_04_vdma/seed_11
--seed 11
```

替换为：

```text
--out .../device_04_vdma/seed_22
--seed 22
```

以及：

```text
--out .../device_04_vdma/seed_33
--seed 33
```

训练中断时，只能在原输出目录中追加 `--resume`，不能换用新的目录继续同一 seed。
