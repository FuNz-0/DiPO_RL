<div align="center">

<h1>DiPO</h1>

<p><b>Disentangled Perplexity Policy Optimization<br/>for Fine-grained Exploration–Exploitation Trade-Off</b></p>

<p>
<a href="#-tldr"><img alt="RLVR" src="https://img.shields.io/badge/Task-RLVR-6f42c1"></a>
<a href="#-results"><img alt="Benchmarks" src="https://img.shields.io/badge/Eval-AIME%20%7C%20MATH%20%7C%20BFCLv3-e8590c"></a>
<img alt="Venue" src="https://img.shields.io/badge/NeurIPS-2026-b5179e">
<img alt="Framework" src="https://img.shields.io/badge/Built%20on-veRL-1c7ed6">
</p>

*In RLVR, huge numbers of rollouts sit at the two extremes — all-wrong groups that get no signal, and all-correct groups that get no signal either. DiPO gives those dead groups a direction using perplexity, and improves reasoning and tool-calling accuracy across model scales.*

[Overview](#-tldr) · [Motivation](#-two-dead-zones-in-rlvr) · [How it works](#-how-it-works) · [Results](#-results) · [Citation](#-citation)

</div>

---

## 🔥 TL;DR

- **Problem.** GRPO-style group advantages vanish on extreme groups. When all $G$ rollouts of a query are wrong (hard) or all are right (easy), the normalized advantage is exactly zero — a large share of every batch produces no gradient at all, precisely where exploration (hard) and exploitation (easy) are needed most.
- **Observation.** Perplexity carries the missing signal: trajectories the policy is *unsure* about (high PPL) are exploring, confident ones (low PPL) are exploiting. But raw PPL is a noisy, coarse signal — using it directly as a reward destabilizes training.
- **Idea.** DiPO disentangles the PPL space into an **exploitation** and an **exploration** subspace, then reallocates **exactly one reward per dead group** — flipping the max-PPL sample so the policy is pushed to explore (hard group in the low-PPL space) or to commit (easy group in the high-PPL space).
- **Result.** Consistent gains over GRPO / DAPO / DAPO+EL / CDE on three base models: **+1.12**, **+1.56**, **+0.83** average points, **+2.92 / +4.92** on AIME24, and **+4.75** Multi-Turn accuracy on BFCLv3.

<div align="center">
<img src="assets/fig2-method.png" width="92%" alt="DiPO overview">
</div>

---

## 🎯 Two dead zones in RLVR

With $G$-sampling and a binary verifiable reward, the group-normalized advantage is

$$
\hat A_i=\frac{R(o_i,a)-\mathrm{mean}(\{R\})}{\mathrm{std}(\{R\})}.
$$

If every sample in the group is wrong (mean $=0$) or every sample is right (mean $=1$), the denominator kills the signal: $\hat A_i = 0$ for all $i$. These are the **hard** and **easy** groups, and they are not a corner case — the easy and hard bands together occupy a substantial share of every batch throughout DAPO training (Figure 1a). The result is two distinct pathologies:

1. **Dead gradients.** The groups that most need exploration (all wrong) and consolidation (all correct) are exactly the ones that contribute nothing.
2. **Undirected shaping.** Existing PPL-reward methods push *all* hard samples toward high PPL and *all* easy samples toward low PPL. That is too coarse: it wastes exploration on hard samples that are already exploring, and forces exploitation onto easy samples that are already confident.

<div align="center">
<img src="assets/fig1-motivation.png" width="92%" alt="Motivation: extreme groups and PPL distribution">
</div>

The key empirical fact (Figure 1b–c): the PPL distributions of correct and incorrect rollouts **overlap heavily**, yet they are not identical — error samples have a heavier high-PPL tail. So there exists a threshold that separates *regions*, but a single global "PPL = good/bad" rule is statistically unsound. This is exactly the gap DiPO fills.

---

## 🧩 How it works

DiPO is a thin, drop-in layer on top of DAPO. It never touches the verifiable reward; it only decides **where** to inject a perplexity signal and **how much**.

**1. Find the boundary.** An online estimate over the last two batches picks the perplexity threshold that best separates correct from incorrect rollouts, and is only activated when the correlation is statistically convincing. The two sides become an *exploitation space* (EiS, low PPL) and an *exploration space* (ErS, high PPL).

**2. Target the dead groups.** Only two of the four cells are actionable — the ones where the policy is doing the wrong thing:

| Group (uniform reward) | in **EiS** (low PPL) | in **ErS** (high PPL) |
|:---|:---|:---|
| **Hard** — all wrong | 🎯 *confidently wrong*: reward the **max-PPL** sample → explore | — already exploring; leave untouched |
| **Easy** — all correct | — already exploiting; leave untouched | 🎯 *lucky but unsure*: penalize the **max-PPL** sample → commit |

**3. Flip exactly one label.** Inside a targeted group, only the single highest-PPL rollout changes its reward. The auxiliary objective is added with a small coefficient ($\alpha = 0.1$), and by construction it has **no overlap** with the verifiable objective — so it fills the holes where the gradient is zero and can never fight the real reward signal.

---

## 📊 Results

### Mathematical reasoning — ACC/mean@8 on six benchmarks

<div align="center">
<img src="assets/table1-math.png" width="94%" alt="Main results on mathematical reasoning">
</div>

| Model | GRPO | DAPO | DAPO w/ EL | CDE | **DiPO** | Δ vs DAPO |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen3-4B-Base | 48.92 | 49.43 | 50.01 | 49.08 | **50.55** | +1.12 |
| Qwen3-8B-Base | 53.24 | 53.23 | 53.90 | 53.37 | **54.79** | +1.56 |
| Qwen2.5-7B | 42.13 | 42.73 | 42.64 | 41.46 | **43.56** | +0.83 |

DiPO is the best average on **all three** model scales, and it is also the best method on the two hardest benchmarks:

| Benchmark | Qwen3-4B-Base (DAPO → DiPO) | Qwen3-8B-Base (DAPO → DiPO) |
|:---|:--:|:--:|
| AIME24 | 26.25 → **29.17** (+2.92) | 30.08 → **35.00** (+4.92) |
| AIME25 | 23.75 → **24.58** (+0.83) | 25.83 → **27.50** (+1.67) |

The gain grows with model capacity (4B: +1.12, 8B: +1.56), and it is concentrated where headroom actually exists — AIME-style competition problems — rather than on saturated benchmarks such as MATH (86.43 → 87.00) or MIN (44.34 → 44.76). Notably, DAPO w/ EL is a strong baseline that DiPO still beats by **+0.54 / +0.89** on 4B / 8B while adding no entropy-loss coefficient.

### Function calling — accuracy on BFCLv3

<div align="center">
<img src="assets/table2-fc.png" width="94%" alt="Results on BFCLv3 function calling">
</div>

| Model | Metric | ToolRL+GRPO | ToolRL+DAPO | **ToolRL+DiPO** |
|:---|:---|:--:|:--:|:--:|
| Qwen2.5-3B | Non-Live Acc | 81.58 | 82.19 | **83.42** |
| | Live Acc | 73.78 | 69.43 | **73.06** |
| | Multi-Turn Acc | 3.75 | 8.00 | **8.62** |
| Qwen2.5-7B | Non-Live Acc | 86.17 | **87.10** | 86.21 |
| | Live Acc | 74.90 | 76.31 | **76.83** |
| | Multi-Turn Acc | 18.12 | 19.75 | **24.50** |

The decisive improvement is **Multi-Turn** accuracy: 8.00 → **8.62** on 3B and 19.75 → **24.50** on 7B (+4.75, a ~24 % relative gain over DAPO). Multi-turn calling is the setting that punishes incoherent planning — one bad tool call or one premature stop ruins the whole trajectory — which is exactly what committing to a confident path is supposed to fix. Live Acc also improves on both scales; the only regression is a small drop on 7B Non-Live (86.21 vs 87.10).

### Where the improvement comes from

<div align="center">
<img src="assets/fig3-ppl-curves.png" width="96%" alt="PPL distributions and training curves">
</div>

- **Left.** After training, DAPO's correct and error PPL distributions still overlap almost completely — hard samples never regain exploration capacity. Under DiPO, error samples are pushed into the high-PPL region while correct samples stay low-PPL: the two regimes become *separable*, which is the state in which fine-grained decisions are meaningful at all.
- **Right.** DiPO and DAPO track each other early, then DAPO's curve flattens around step 400–500 while DiPO keeps climbing (AIME24 peaks at **35.00** vs **30.08**, AIME25 at **27.50** vs **25.83**). That plateau is the visible cost of zero-advantage groups; DiPO keeps an exploration valve open past the point where DAPO stalls.

---

## 🧠 Takeaways

1. **Zero-advantage groups are a real bottleneck**, not a bookkeeping detail — restoring signal to them is worth **+1 to +1.6** average points across model scales.
2. **The gain is largest where exploration matters**: AIME24 (+2.92 / +4.92) and multi-turn tool calling (+24 % relative), and it saturates on benchmarks that are already nearly solved.
3. **Perplexity should steer, not pay.** Using PPL to decide *which* rollout gets the one available reward slot keeps the reward distribution essentially intact, so training stays stable without an entropy-loss coefficient.
4. **Cheap to apply**: one threshold estimate per step, one flipped label per dead group, one coefficient — a drop-in on top of any GRPO/DAPO pipeline.

---

## 📌 Status

This repository currently hosts the paper presentation above (README + figures). The veRL-based training and evaluation code is being prepared for release in this repository.

<!-- TODO: add arXiv / OpenReview link when available -->

## 📚 Citation

```bibtex
@inproceedings{li2026dipo,
  title     = {DiPO: Disentangled Perplexity Policy Optimization for
               Fine-grained Exploration-Exploitation Trade-Off},
  author    = {Li, Xiaofan and Yang, Ming and Ma, Zhiyuan and Ma, Shichao and
               Du, Jintao and Cheng, Yu and Wang, Weiqiang and Zhang, Zhizhong and
               Tan, Xin and Qu, Yanyun and Ma, Lizhuang and Xie, Yuan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

<div align="center">
<sub>Figures and tables are reproduced from the paper for presentation purposes.</sub>
</div>
