# VLA Paper Reading Notes

Personal reading notes on **Vision-Language-Action (VLA)** related papers.

## Directory Structure

```
├── foundation-models/           # 基础模型
│   ├── vla/                     #   Vision-Language-Action (π0, RT-2, OpenVLA, Octo...)
│   ├── vlm/                     #   Vision-Language Model backbone (PaLM-E, LLaVA...)
│   └── diffusion-policy/        #   Diffusion Policy / Flow Matching 策略
│
├── rl/                          # 强化学习
│   ├── online-rl/               #   Online / Real-world RL (SERL, RL100, SAC, TD3...)
│   ├── offline-rl/              #   Offline RL / Batch RL (IQL, CQL, Decision Transformer...)
│   ├── rl-for-vla/              #   RL 微调 VLA (RLT, DPPO, SimpleVLA-RL, π*0...)
│   ├── reward-model/            #   Reward Model / Reward Shaping / RLHF for robotics
│   └── rl-theory/               #   RL 理论 (credit assignment, exploration, sample efficiency...)
│
├── data-and-training/           # 数据与训练
│   ├── datasets/                #   数据集 (Open X-Embodiment, DROID, RH20T...)
│   ├── scaling/                 #   Scaling laws, 大规模训练策略
│   └── data-augmentation/       #   数据增强, 数据生成
│
├── representation/              # 表征学习
│   ├── visual-encoder/          #   视觉编码器 (SigLIP, DINOv2, R3M...)
│   ├── multimodal/              #   多模态融合表征
│   └── state-representation/    #   状态表征 / 压缩表征
│
├── manipulation/                # 操作
│   ├── grasping/                #   抓取
│   ├── dexterous/               #   灵巧操作 / 手指操控
│   └── contact-rich/            #   接触丰富任务 (insertion, assembly...)
│
├── sim-to-real/                 # Sim-to-Real 迁移
├── navigation/                  # 导航与规划
└── misc/                        # 其他
```

## Note Template

Each note follows this format:

- **Title & Link**: Paper title + arXiv/conference link
- **TL;DR**: One-sentence summary
- **Motivation**: What problem does this paper solve?
- **Method**: Key technical contributions
- **Experiments**: Main results and takeaways
- **Thoughts**: Personal comments and insights

## How to Use

Browse by topic directory, or check the [Paper List](PAPER_LIST.md) for a quick overview.
