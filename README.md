# When a larger cyclic visual cache covers fewer positions

**jianyingzhihe** · [Run the example](coverage.py) with `python coverage.py` (Python 3, no dependencies).

**每层多留 5 个图像位置（80 → 85），能从远处直接回看的位置却少了 157 个（256 → 99）。** 我们在 Gemma 3 的层排列上试了一条额外的规则。每层留多少个位置，下一层的起点就移动多少格。Gemma 3 默认不会这样轮换。程序只统计位置，不运行模型，也不测答题准确率。

**Keeping 85 image positions per layer instead of 80 reduces direct coverage from 256 positions to 99 in this example.** We apply an experimental cyclic rule to the Gemma 3 layer layout. Gemma 3 does not use this rule by default. The script counts positions without running a model.

## A counterexample for cyclic visual key-value (KV) cache retention

Consider a query far enough past an image that the local attention window excludes **every** image position. Only the global layers can directly attend to the original image positions from that query. Count a position once if at least one global layer retains it. A retained position might receive no attention, and information from an omitted position can travel through other states.

Use a Gemma 3 12B layout with 48 layers and one image represented by 256 positions. Number layers from zero. The global layers are 5, 11, 17, 23, 29, 35, 41 and 47.

Put the image positions in any fixed circular order shared by all layers. At layer `l`, keep `k` consecutive entries starting at `(l * k) % 256`, wrapping around. The budget also sets the stride. Increasing it changes **which** entries survive.

| Positions per layer | Positions covered across all 48 layers | Copies per position across all layers | Positions covered across 8 global layers | With the change below |
| ---: | ---: | ---: | ---: | ---: |
| 80 | 256 | 15 | 256 | 256 |
| 85 | 256 | 15–16 | 99 | 256 |

The global starts move by `6 * k` modulo 256. At 80 they move back 32 places, visiting eight equally spaced starts. At 85 they move back just two places, from 169 to 155. The eight windows then cover only positions 155 through 253 in the chosen order. All 157 remaining positions still occur at least 15 times elsewhere in the stack. Reordering the circle changes their identities but leaves these counts unchanged.

## Count only the layers that can read the distant image

Leave local layers unchanged. Keep the first global start `s`. For the global layer with zero-based **ordinal** `j`, start at `(s + j * k) % N`, where `N` is the number of image positions. This works even when global layers are irregularly spaced.

The first `m` such windows concatenate into `m * k` consecutive visits around the circle. They cover exactly `min(N, m * k)` distinct positions, the largest possible union for those slots. Every complete lap adds one visit per position, and the final partial lap adds at most one more. This guarantees balanced counts across the designated layers only.

## Does this apply to another cache policy?

Check which positions each global layer keeps for the **same input** at two budgets. If every layer keeps all its old positions and adds more, the combined coverage cannot shrink. Here the larger budget moves the starts, so it can drop old positions. This count alone cannot tell us whether a particular visual fact was lost or an answer changed.

## Context

- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) describes the local and global attention pattern. [Model configuration](https://modelscope.cn/models/LLM-Research/gemma-3-12b-it/resolve/master/config.json).
- [K-VEC](https://arxiv.org/abs/2606.29563) studies coverage across heads and layers. Here the all-layer union is already complete at both budgets.
- [HeadWiseKV](https://arxiv.org/abs/2609.02029) allocates history windows to heads in hybrid models. Here the comparison concerns the overlap of cyclic selections across global layers.
- [RRAttention](https://arxiv.org/abs/2602.05853) rotates sampled query positions across heads. This example concerns retained image keys and values across a subset of layers.
