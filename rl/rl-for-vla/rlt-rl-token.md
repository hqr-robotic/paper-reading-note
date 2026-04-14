# [RL Token: Bootstrapping Online RL with Vision-Language-Action Models](https://pi.website/research/rlt)

> **Authors**: Charles Xu, Jost Tobias Springenberg, Michael Equi, Ali Amin, Adnan Esmail, Sergey Levine, Liyiming Ke
> **Affiliation**: Physical Intelligence
> **Venue**: arXiv 2026 (preprint)
> **Date Read**: 2026-04-14

## TL;DR

针对 VLA 微调困境（全模型 RL 不可行 vs. 小网络丢泛化），RLT 在冻结 VLA 之上训练 encoder-decoder 提取压缩表示（RL token），用轻量 actor-critic 头在线 RL 精调，仅需数分钟至数小时真机交互即可将关键阶段成功率提升 20%→65%、速度提升最高 3×。

---

## Motivation

### 核心问题

如何在保留大规模 VLA 泛化能力的同时，用**极少真机交互**高效 RL 精调关键阶段（最后 1mm 精度）？

### 背景缺口

| 已有方案 | 问题 |
|----------|------|
| VLA 全模型 RL 微调 [1-3] | 样本效率低、计算成本高，不适合快速在线适配 |
| 轻量 RL from scratch [4,5] (SERL/RL100) | 样本高效但丢失 VLA 泛化，需从头训练小网络 |
| 残差 RL / 潜空间调制 [26-30] | 单步 action（非 chunk）导致长视野稀疏奖励信用分配困难 |
| DAgger 类方法 | 速度上限受限于人类示教速度 |

**核心 gap**：缺少一种既能利用 VLA 预训练知识、又能以轻量在线 RL 快速精调的实用方法。

---

## Method

### 整体架构

```
冻结的 π0.6 VLA (SigLIP 400M + Gemma 4B + Action Expert 860M)
       │
       ▼
  VLA token embeddings z₁:M (N × 2048)
       │
       ▼
  ┌─────────────────────┐
  │ Encoder Transformer  │ ← 附加 learned embedding e_rl
  │  gφ([z₁:M, e_rl])   │
  └─────────┬───────────┘
            │
       z_rl (1 × 2048)  ← "RL Token"
            │
  ┌─────────┴───────────┐
  │ Decoder Transformer  │ ← 自回归重建 z₁:M
  │  dφ([z_rl, z̄₁:i-1]) │    Loss: Lro (Eq. 2)
  └─────────────────────┘

Phase 2 (Online RL): z_rl + proprioception → Actor + Critic
```

### 模块 A：RL Token 提取（Sec. IV-A）

- **输入**：冻结 VLA 最后一层 token embeddings `z₁:M`
- **Encoder**：小型 transformer，追加 learned token `e_rl`，输出在该位置的表示即为 `z_rl`（Eq. 1）

```
z_rl = gφ([z₁:M, e_rl])_{M+1}
```

- **Decoder**：自回归重建原始 embeddings，MSE 损失（Eq. 2，stop-gradient on VLA embeddings）

```
Lro = E_D [ Σᵢ ‖hφ(dφ([z_rl, z̄₁:i-1]))ᵢ - z̄ᵢ‖² ]
```

#### Lro 详解

**各符号含义**：

| 符号 | 含义 |
|------|------|
| `D` | 小规模任务示教数据集 |
| `z̄ᵢ = sg(zᵢ)` | 第 i 个 VLA embedding（stop-gradient，作为重建目标，梯度不回传 VLA） |
| `dφ` | decoder transformer |
| `hφ` | 线性投影头（decoder 输出 → embedding 空间） |
| `[z_rl, z̄_{1:i-1}]` | decoder 在位置 i 的可见输入：仅 z_rl + 前 i-1 个 GT embeddings |
| `‖·‖²` | MSE loss |

**自回归重建过程**（概念展开）：

```
decoder 概念上逐步还原 M 个 VLA token：
  step 1: 输入 [z_rl]               → 预测 z̄₁
  step 2: 输入 [z_rl, z̄₁]          → 预测 z̄₂
  step 3: 输入 [z_rl, z̄₁, z̄₂]     → 预测 z̄₃
  ...
  step M: 输入 [z_rl, z̄_{1:M-1}]   → 预测 z̄_M
```

**实际实现**：并非逐步 M 次 forward，而是标准 **causal masked transformer decoder**，一次前向并行算完全部 M 个位置：

```
decoder 输入:  [z_rl,  z̄₁,  z̄₂,  ...,  z̄_{M-1}]   ← 长度 M
decoder 输出:  [ẑ₁,   ẑ₂,   ẑ₃,  ...,  ẑ_M    ]   ← 长度 M
重建目标:      [z̄₁,   z̄₂,   z̄₃,  ...,  z̄_M    ]   ← 算 MSE
```

通过 **causal attention mask**（下三角矩阵）实现自回归约束，与 GPT 完全一致：

```
          z_rl  z̄₁  z̄₂  z̄₃  ...  z̄_{M-1}
ẑ₁  :    [1     0    0    0   ...    0    ]   ← 只看 z_rl
ẑ₂  :    [1     1    0    0   ...    0    ]   ← 只看 z_rl, z̄₁
ẑ₃  :    [1     1    1    0   ...    0    ]   ← 只看 z_rl, z̄₁, z̄₂
...
ẑ_M :    [1     1    1    1   ...    1    ]   ← 看全部
```

伪代码：

```python
decoder_input = concat([z_rl, z̄₁, z̄₂, ..., z̄_{M-1}])  # (M, D)
decoder_output = dφ(decoder_input, causal_mask=True)       # (M, D)
predictions = hφ(decoder_output)                            # (M, D)
targets = stack([z̄₁, z̄₂, ..., z̄_M])                     # (M, D)
Lro = mean( ‖predictions - targets‖² )
```

**设计意图**：decoder 必须从 `z_rl` 这一个向量出发还原所有 M 个 VLA embedding → 迫使 `z_rl` 尽可能压缩保留任务相关信息 → 成为 RL 的高质量紧凑状态表示。

#### Teacher Forcing

上述训练使用了 **teacher forcing**：decoder 每一步输入的前文是 ground truth `z̄_{1:i-1}`，而非自身上一步的预测。

**对比两种训练方式**：

```
Teacher Forcing（本文使用）:
  decoder 输入:  [z_rl,  z̄₁,  z̄₂,  z̄₃ ]   ← 全是 GT
  decoder 输出:  [ẑ₁,   ẑ₂,   ẑ₃,   ẑ₄ ]
  → 即使 ẑ₁ 预测很差，第 2 步输入仍是正确的 z̄₁

无 Teacher Forcing（自由生成）:
  step 1: 输入 [z_rl]             → 输出 ẑ₁
  step 2: 输入 [z_rl, ẑ₁]        → 输出 ẑ₂  ← 用自己的预测，错误会累积
  step 3: 输入 [z_rl, ẑ₁, ẑ₂]   → 输出 ẑ₃
```

**Teacher forcing 的优势**：

| 优点 | 说明 |
|------|------|
| 训练稳定 | 每步基于正确输入，不因早期预测差导致后续崩溃 |
| 收敛快 | 梯度信号质量高，每步在正确上下文中学习 |
| 可并行 | 输入一次拼好 + causal mask，一次 forward pass 完成 |

**通常的缺点是 exposure bias**（训练时没见过自己的错误预测，推理时可能雪崩），但在 RLT 中**完全不是问题**：decoder 只在训练阶段用来训练 RL token，训练完就丢弃，推理时只用 encoder 产出的 `z_rl`，根本不运行 decoder。

- **训练数据**：小规模任务专属示教数据（demo data D）
- **可选**：同时微调 VLA（权重 α > 0 时联合 `Lro + αLvla`）
- **训练步数**：2000-10000 gradient steps（Appendix B）
- **设计洞察**：bottleneck 结构迫使 z_rl 压缩保留任务相关信息 → 充当 RL 的"足够好"状态表示

### 模块 B：在线 Actor-Critic RL（Sec. IV-B）

冻结 VLA + RL token 后，训练轻量 actor-critic：

**Critic** `Qψ(x, a₁:C)`：
- 输入：`x = (z_rl, s_p)`（RL token + proprioception）+ action chunk `a₁:C`
- 训练：标准 off-policy TD learning（Eq. 3），TD3 双 Q 网络取最小值
- chunk-level C-step value estimate

**Actor** `πθ(·|x, ã₁:C)`：
- 条件输入：RL 状态 `x` + VLA 参考 action chunk `ã₁:C`
- 输出：精调后的 action chunk `a₁:C ∈ R^{C×d}`，C=10
- 损失（Eq. 5）：

```
Lπ(θ) = E[-Qψ(x, a₁:C) + β‖a₁:C - ã₁:C‖²]
```

  - 第一项：最大化 Q 值
  - 第二项：BC 正则化锚定到 VLA action

**Reference action dropout**：训练时 50% 概率将参考 action 设为零 → 防止 actor 简单复制 VLA action；推理时始终提供参考。

### 关键超参数

| 参数 | 值 | 来源 |
|------|-----|------|
| VLA chunk horizon H | 50 (1s @50Hz) | Sec. III |
| RL chunk length C | 10 | Sec. IV-B, Appendix |
| Action stride（子采样） | 2 步 | Sec. V (~25 samples/sec) |
| Actor/Critic 网络 | 2-layer MLP, hidden=256（简单任务）; 3-layer MLP, hidden=512（screw） | Appendix B |
| Reference dropout rate | 50%（训练），0%（推理） | Appendix B |
| β (BC regularizer) | 未给出具体值 `[NEED VERIFY]` | - |
| 奖励 | 稀疏二值（人工标注 success/failure） | Sec. III |
| Warmup | Nwarm 步 VLA rollout 填充 replay buffer | Algorithm 1 |

### 奖励设计（Sec. III）

**稀疏二值奖励，纯人工标注**，无任何 reward model / reward shaping / dense reward：

```
episode 执行中:
  t=0  t=1  t=2  ... t=T-1  t=T (终止)
  r=0  r=0  r=0  ... r=0    r=1 (成功) 或 r=0 (失败)
                              ↑
                         人类按按钮，标注成功/失败
```

这么稀疏的奖励能 work 的原因：

| 设计 | 如何缓解稀疏奖励 |
|------|----------------|
| Action chunk (C=10) | 决策粒度从单步缩到 chunk，TD 回传距离缩短 10× |
| 仅在 critical phase 训练 | RL horizon 只有 5-20s（250-1000 步），而非全任务 30-120s |
| BC 正则化 `β‖a-ã‖²` | 不需从零探索，始终在 VLA 示范附近微调 |
| Warmup 用 VLA 数据 | Replay buffer 一开始就有成功 episode → Critic 第一步就有正信号 |
| 人类 intervention | 失败时人类可接管 → buffer 中有更多高质量 trajectory |

### 完整系统流程（Algorithm 1, Sec. V）

#### 阶段一：RL Token 训练（离线）

```
输入：任务专属 demo 数据 D（离线收集）
训练目标：Lro(ϕ) + α·Lvla(θ_vla)
  - α = 0 → VLA 完全冻结，只训 RL token (encoder-decoder 参数 ϕ)
  - α > 0 → VLA 同时微调（在 demo 数据上 supervised fine-tuning）
训练步数：2000-10000 steps
输出：冻结的 VLA (θ_vla) + 冻结的 RL token (ϕ)
```

#### 阶段二：Actor-Critic 训练（在线）

**2a. Warmup（预填充 replay buffer）**

```
纯 VLA 执行 Nwarm 步（actor-critic 尚未参与）
  → 所有 transition 存入 replay buffer B
  → 确保 critic 从一开始就有 VLA 的成功数据可学习
```

**2b. Online RL Loop（交替 收集 ↔ 训练）**

```
重复多轮 {

  ── 数据收集（一个 episode）──────────────────────

  VLA 控制（容易阶段：抓取、搬运...）
     │
     ├─→ [人类按"切换"按钮] ──→ RL 策略接管（关键阶段）
     │                              │
     │                    遇到困难 ──┤
     │                              ├─→ [人类按"介入"按钮] → 遥操作纠正
     │                              │     （可选，不保证 episode 成功）
     │                              │
     │                    episode 结束 ←──────────┘
     │                              │
     │                    [人类标注 成功(r=1) / 失败(r=0)]
     │
     └─→ 所有 transition 存入 replay buffer B
         （含 VLA 段、RL 段、人工介入段）

  ── 训练更新 ────────────────────────────────────

  从 B 采样 batch → 更新 critic (Q₁, Q₂) + actor (πθ)
  重复 G 轮（高 update-to-data ratio 提升样本效率）

}
```

**人类操作员在阶段二的三个操作**：

| 操作 | 触发方式 | 作用 |
|------|---------|------|
| 切换到 RL | 手动按钮 | 判断"快到关键阶段了"，从 VLA 切到 RL policy |
| 介入遥操作 | 手动按钮（可选） | RL 出问题时接管纠正，高质量 correction 数据存入 buffer |
| 标注成功/失败 | 手动按钮 | 提供 episode 级稀疏奖励，是 reward 的唯一来源 |

> **注意**：人工介入是为了提供更好的 transition 数据，不是为了保证每个 episode 都成功。失败的 episode（r=0）同样存入 replay buffer。

#### 阶段三：自动切换微调（可选，用于部署）

```
训练阶段收集的数据中，人类每次按"切换"按钮的时刻都被记录
  → 用这些时刻作为标签，微调 VLA 额外预测："现在是否该切换到 RL？"
  → 测试时 VLA 每步输出 action + 切换预测
  → 预测"是" → 自动切到 RL policy，无需人工
```

---

## Experiments

### 任务设定（Fig. 3, Sec. VI-A）

| 任务 | 精度需求 | 关键阶段 | 控制频率 |
|------|----------|----------|----------|
| Screw installation | 亚毫米对齐 | 螺丝旋入 | 50 Hz |
| Zip tie fastening | 毫米级双臂协调 | 穿入锁扣 | 50 Hz |
| Ethernet insertion | 毫米级位置+角度 | 插入网口 | 50 Hz |
| Charger insertion | 厘米级对齐 | 插入电源插座 | 50 Hz |

评估分两种设定：
- **Critical-phase evaluation**：从关键阶段前的 partial state 开始，50 episodes/task
- **Full-task evaluation**：从 home position 开始完整执行，VLA 处理前序阶段，RL 处理关键阶段

### 核心结果对照表（Claim ↔ Evidence）

| Claim | Evidence | 来源 |
|-------|----------|------|
| RLT 显著提升关键阶段速度（最高 3×） | Ethernet: median 228→66 steps; charger/ethernet throughput ~3× 提升 | Fig. 4, Fig. 9 |
| RLT 可大幅提升成功率 | Screw: 20%→65%; Zip tie: ~25%→~85%（critical phase） | Fig. 5 |
| RLT 可超越人类遥操作速度 | Ethernet: 50% RL episodes 快于所有 teleop demos（median 66 vs 146） | Fig. 9 |
| RLT 优于单步 RL 方法 | HIL-SERL, PLD 在 50Hz/sparse reward 下失败 | Fig. 6 |
| RLT 优于 DAgger | DAgger 成功率接近但 throughput 远低于 RLT | Fig. 6 |
| RLT 优于 DSRL | DSRL 成功率高但 throughput 显著低于 RLT | Fig. 6 |
| 每个组件都有贡献（消融） | w/o RL token: throughput -50%; w/o chunk: 无法匹配 base; w/o BC reg: 最大单项下降; w/o pass-through: 学习变慢 | Fig. 7, Fig. 8 |
| 仅需数分钟数据 | Ethernet: ~5 min 数据即超越 base policy（实际实验~40min） | Fig. 7 |
| RL 产生新策略（非模仿） | 出现 "wiggle+施压" 插入行为，demo 中未出现 | Sec. VI-C Q4, Fig. 9 |

### Baselines 对比细节（Sec. VI-B, Appendix）

| Baseline | 描述 | 结果 |
|----------|------|------|
| DAgger | VLA + intervention 数据 fine-tune | 成功率接近 RLT，但 throughput 远低（受限于人类速度） |
| HIL-SERL | RLPD 初始化 + intervention，单步 action | 高频 50Hz + 无 action bounding box → 失败 |
| PLD | 单步 online RL | 稀疏奖励 + 长 horizon → 失败 |
| DSRL | 预测 latent action (1,32) 重复到 (50,32) | 成功率高但 throughput 显著低于 RLT |

---

## Thoughts

### 可借鉴点（按优先级）

**P0 — 直接可用**：

1. **RL Token 架构设计**：用 encoder-decoder bottleneck 从冻结 foundation model 提取压缩表示 → 通用范式，可迁移到任何冻结大模型 + 轻量下游任务头场景
2. **Action chunk RL**：chunk-level TD learning 有效缩短稀疏奖励下的信用分配视野 → 高频控制下的关键技巧
3. **Reference action conditioning + dropout**：条件化 VLA action 并加 dropout → 平衡"利用先验"与"学会改进"

**P1 — 值得实验验证**：

4. **BC 正则化锚定**：`β‖a - ã‖²` 将 RL 探索限制在 VLA distribution 附近 → 安全稳定的真机 RL
5. **关键阶段聚焦训练**：仅在 critical phase 做 RL，前序阶段由 VLA 处理 → 大幅减少交互需求

**P2 — 启发性**：

6. **从 VLA 到 RL 的"分层劳动"理念**：VLA 负责感知+泛化，RL 负责精调+速度 → 适合各种 foundation model + downstream refinement 场景

### 局限与反例

**论文承认的局限**：

- 依赖**人类在环**（reward 标注、intervention、切换时机）→ 无法完全自主
- 仅在 4 个任务上测试，全部为 insertion-type 精细操作 → 泛化性未验证
- 关键阶段聚焦假设任务可分解为 "easy part (VLA) + hard part (RL)" → 对连续高难度任务可能不适用

**潜在失效模式**：

- **状态分布偏移**：当前序 VLA 行为变化（如 VLA 更新）时，RL policy 在 critical phase 的输入分布可能改变 → 需 robust 训练
- **RL token 信息损失**：bottleneck 压缩可能丢失某些 subtask 关键信息 → 在更复杂任务上可能表现下降
- **chunk 长度 C 与任务 horizon 的匹配**：C=10 在 50Hz 下=0.2s，对需要更长或更短决策周期的任务可能不是最优
- **稀疏奖励局限**：即使有 chunk 缩短视野，对超长 critical phase（>20s）稀疏奖励可能仍不足
- **对 π0.6 架构的耦合**：方法设计（action expert, diffusion chunk）与 π0.6 强耦合，迁移到 autoregressive-token VLA（如 RT-2, OpenVLA）需要适配
- **Full-task 性能下降明显**：从 critical-phase-only 到 full-task，成功率显著下降（Fig. 5）→ VLA→RL 切换的鲁棒性是瓶颈

---

## 复现清单

### 数据需求

- [ ] 任务专属示教数据（用于 RL token 训练 + VLA 微调）— 具体数量未给出 `[NEED VERIFY]`
- [ ] 在线 RL 数据：关键阶段数分钟（Ethernet ~5min）到数小时（Screw）
- [ ] 人工稀疏奖励标注（success/failure）

### 模型依赖

- [ ] **π0.6 VLA**（SigLIP 400M + Gemma 4B + Action Expert 860M）— 非开源 `[NEED VERIFY]`
- [ ] Encoder-decoder transformer（轻量）
- [ ] Actor: 2-layer MLP (256) 或 3-layer MLP (512)
- [ ] Critic: TD3 双 Q 网络，同 actor 规模

### 训练设置

- [ ] RL token 训练：2000-10000 steps，冻结 VLA（或 α>0 联合微调）
- [ ] Online RL：50Hz 控制，C=10 chunk，stride=2 子采样
- [ ] TD3 风格 off-policy，target network
- [ ] Reference action dropout 50%（训练），推理时不 dropout
- [ ] BC 正则化系数 β — **具体值未给出** `[NEED VERIFY]`
- [ ] Update-to-data ratio G — **具体值未给出** `[NEED VERIFY]`
- [ ] 学习率、batch size — **未给出** `[NEED VERIFY]`

### 硬件

- [ ] 双臂机器人 + 电动螺丝刀 + 腕部广角相机（最多 4 路相机输入）
- [ ] 人类操作员（提供 intervention + success/failure 标注 + 切换时机）

### 预期风险

- **π0.6 不开源**：复现最大障碍，需替换为开源 VLA（如 OpenVLA）或联系作者
- **人类在环依赖**：warmup、intervention、reward 标注、切换时机均依赖人类 → 自动化程度有限
- **超参缺失**：β, G, lr, batch size 等关键超参未完整披露

---

## 下一步行动计划

### 48h 内

- [ ] 确认是否有开源 VLA 可替代 π0.6（OpenVLA + diffusion action head）
- [ ] 梳理 RL token encoder-decoder 的最小实现（transformer 几层、维度）
- [ ] 列出所有未披露超参数，决定是否联系作者或自行搜索

### 1 周内

- [ ] 用开源 VLA 在 simulation（如 RLBench/ManiSkill）复现 RL token 训练流程
- [ ] 实现 chunk-level TD3 + BC regularizer + reference dropout
- [ ] 对比实验：RL token vs ResNet encoder vs 直接用 VLA last-layer feature（均值池化）

### 2 周内

- [ ] 在 sim 任务上完成 RLT 全流程验证，对比 base VLA / DAgger / 残差 RL
- [ ] 消融 β 值、chunk length C、dropout rate 对性能的影响
- [ ] 评估方法对不同 VLA backbone 的可迁移性
