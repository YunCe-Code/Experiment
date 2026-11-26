# 实验一：共享引导 vs 独立引导，多步机制诊断

本版将攻击统一在 utils/eila.py，实验入口只负责数据、对照、评价和记录。原 main.py 不变；utils/eila.py 已重构为唯一攻击实现。
只分析框架：第一阶段共享方案保留原算法的 logits 融合再计算 CE，各模型权重固定为 1/N；独立方案各自 CE。
第二阶段统一等权融合归一化梯度、sign 更新、预算/像素裁剪，从干净图像开始，**无 PCGrad**。
第一阶段没有改成平均各模型 CE：CE(mean(logits), y) 与 mean(CE(logits,y)) 不等价。本版使用前者，仅关闭自适应权重。

## 环境与运行

使用已有可运行 ImageNet 实验环境，需要 torch、torchvision、timm、PyYAML。
先用同一环境运行下面的 CPU 单元测试（无需下载模型）：

```bash
python -m unittest discover -s tests -v
```

进入 EILA 目录。先检查两张图能跑通：

```bash
cd EILA
python experiment1.py --data-root /data/imagenet --output ./exp1_smoke --samples 2 --batch-size 1 --workers 0 --iters1 2 --iters2 3 --checkpoints 0 1 3
```

再运行正式先导实验：

```bash
python experiment1.py --data-root /data/imagenet --output ./exp1_200 --samples 200 --batch-size 4 --surrogates resnet18 vit_t --targets resnet50 deit_t --iters1 10 --iters2 50 --checkpoints 0 5 10 20 30 40 50 --grad-norm mean_abs --seed 1 --device cuda:0
```

默认 eps=8/255、alpha=1/255，与上传核心类默认值一致。请按你之前真正使用的实验配置显式调整。
默认 hook：resnet18=layer3.0，vit_t=blocks.6。选其他层时传 `--layers layer3.0 blocks.6`，层名相对于原始网络，不含外层 normalization。
只加载指定代理/目标，目标禁止与代理同名。输入采用上传版本的 square Resize(224,224)，扰动在 resize 后的像素空间优化。
默认 `--preprocessing legacy` 复现上传代码的手动 mean/std，包括其对模型名称的分类；这不保证与所有 timm checkpoint 的推荐预处理一致。
可改用 `--preprocessing pretrained` 从各 checkpoint 的 pretrained_cfg 读取 mean/std；该选项仍保留 square resize，不等同于完整官方验证变换。两组必须使用同一选项。

模型名来自 configs/checkpoint.yaml 与 test.yaml。默认 timm pretrained=True，需已有缓存或网络下载。
已有本地模型时传 `--local-checkpoints checkpoints.json`，JSON 如 `{"resnet18":"/path/resnet18.pth","vit_t":"/path/vit_t.pth"}`。
未在 JSON 中指定的模型仍使用 pretrained=True。支持 raw state_dict 或 state_dict/model 包装，去除 module. 前缀，strict=True 加载，不会静默随机初始化。

## 标签、样本与配对

ImageFolder 的文件夹标签必须与模型的 ImageNet 0..999 类别索引一致。
完整 1000 类目录应确保类别顺序正确；若只保留少量类别目录，必须提供 `--label-map labels.json`。
标签 JSON 可用相对图片路径或文件夹名作键，如 `{"n01440764":0}`。不能将子集文件夹重新编号的标签直接用于原 ImageNet 模型。
随机样本在 seed 下固定，manifest.json 保存图片 ID/路径。两种方案共享每张图片的同一随机初始化；每个独立代理也从该初始化开始。
第二阶段两组从同一个干净图像开始。只筛选展示干净正确样本会改变统计总体，本程序保存全部样本并分别统计干净正确条件下 ASR。
输出目录必须为空，以防混入旧结果。

## CSV 定义

所有原始 CSV 均按图片记录，不保存大梯度/特征。

- guidance.csv：第一阶段每个 guide 对全部代理的 CE、攻击 margin、clean_correct、adv_correct、attack_success。shared 的 guide_source=shared；independent 的 guide_source 是生成模型。
- gradient_cos.csv：每次更新前各代理**原始输入投影梯度**的两两 cos。零范数记 NaN。正尺度归一化不改变单个方向间 cos。
- updates.csv：step=t 表示 x_t -> x_(t+1)，包含 E、真实 delta_q、predicted_delta_q、梯度范数、实际步长范数和零梯度/零位移标记。
- features.csv：step=0..T，包括 projection、feature_norm、feature_cos、guide_norm。step=0 特征变化为零，feature_cos=NaN。guide_norm=0 时投影保持零，cos 无定义。
- evaluation.csv：在检查点记录代理和留出模型的 CE、margin、正确性。强制含 step=0 和 final。目标不参与引导/梯度/更新。

定义 q_j 是**每张图**的投影损失输入梯度（用 loss.sum() 求导），Delta=x_(t+1)-x_t：

```
E_j = dot(q_j, Delta) / (alpha * ||q_j||_1)
predicted_delta_q = dot(q_j, Delta)
delta_q = Q_j(x_(t+1)) - Q_j(x_t)
projection = dot(h_j(x_t)-h_j(x), unit_guide_j)
margin = max_{k!=y} logit_k - logit_y
```

E 正值表示一阶支持，负值表示损害；零位移且梯度非零时 E=0，零梯度时 E=NaN。
真实 delta_q 不由一阶近似替代。误分类率包含干净已错样本；ASR 分母仅为该评价模型的干净正确图片，零分母记 NaN。

结束后自动生成 *_summary.csv 与 joint_progress_summary.csv。
后者按**同一图片同一步**统计所有代理 delta_q>0、E>0 的比例，停滞步骤保留在分母中，并另报 zero_step_rate。
NaN 不参与数值均值，同时保存 valid_n。两种机制的原始投影目标不同，不可仅用跨模式绝对 projection 大小断言攻击更好。
也可重新汇总：`python summarize_experiment1.py ./exp1_200`。

## 成本和解释边界

每步为真实 delta_q 额外执行一次各代理的 no-grad forward；目标仅检查点评价。按 CPU/GPU 显存适当减小 batch-size。
默认不保存最终图片张量；传 --save-final 时写 final/*.pt（含 clean、labels、IDs、final）。
step=0 两组梯度是在**同一位置**的纯引导比较。后续默认各自在自身轨迹上，因此差异也包含位置效应；本版不额外加入跨轨迹交换引导诊断，以保持第一轮范围固定。

建议先看梯度 cos、E/真实进展、特征方向/幅度和留出模型最终效果之间的对应关系；不预设 shared 在每个指标上更好。
实验提供所测图片/模型集合上的机制证据，不直接证明未知模型总体期望优势。

## 本次重构：唯一攻击核心

- `EILA/utils/eila.py`：第一阶段 guide 生成、两类特征引导、第二阶段梯度归一化/融合、sign、裁剪和完整迭代；可选 observer 只接收状态，不返回或选择攻击方向。
- `EILA/utils/experiment1.py`：配对调用 EILA，observer 计算 cos/E/投影变化、留出评价与 CSV，无攻击更新实现。
- `EILA/experiment1.py`：命令行、模型、数据、配对初始化与结果汇总。
- 原六模型 main.py 调用兼容，EILA 类默认仍为 legacy_weighted + PCGrad；实验入口**显式固定** uniform_logits + use_pcgrad=False，避免旧入口与实验入口的默认行为混淆。
- 非六模型列表调用须指定 model_names 和 layers；字典调用以键为模型名。EILA 实例使用完应 close()，或使用 with EILA(...)。

ImageNet 默认 `--data-root /data/imagenet`：若存在 `/data/imagenet/val`，自动使用它；否则将 root 本身视为验证集 ImageFolder。若 root 只有 train/ 而无 val/，会报错而非误用训练集。也可直接指定 `/data/imagenet/val`。需要已经按类别目录整理的验证集，未分类扁平目录需先整理。

先运行：

```bash
cd EILA-main/EILA
python experiment1.py --output ./exp1_smoke --samples 2 --batch-size 1 --workers 0 --iters1 2 --iters2 3 --checkpoints 0 1 3
```

这是重构，不改变上一修正版的实验更新规则。测试包含开启/关闭 observer 的输出一致性，以及 batch 一致性、等权 logits 目标、零引导、数据目录解析。

验证结果：6 项 CPU 单元测试通过；另对重构前版本进行了 3 个随机种子 × 两种归一化的多步精确对照，两种模式最终输出和五类原始 CSV 完全一致。真实 ImageNet 权重与数据未在本机运行。原 get_dataset.py 的默认根目录也同步改为 /data/imagenet，并使用相同的 val/ 解析规则。
