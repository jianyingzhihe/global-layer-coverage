# A larger visual cache can cover fewer positions in global layers

**jianyingzhihe** · [Run the example](coverage.py) with `python coverage.py` (Python 3, no dependencies).

**每层多存 5 个图像位置，能从远处直接读取的位置却少了 157 个。**
这里的全局层指能直接回看远处图像的层。下面计算这些层合计保留了多少个不同的图像位置。例子使用 Gemma 3 的层排列和一条假设的缓存轮换规则。数字只表示位置覆盖，不能推断答题准确率。

## A counterexample for cyclic visual key-value (KV) cache retention

Consider a query far enough past an image that the local attention window excludes **every** image position. Only the global layers can directly attend to the original image positions from that query. Count a position once if at least one global layer retains it. A retained position might receive no attention, and information from an omitted position can travel through other states.

Use a Gemma 3 12B layout with 48 layers and one image represented by 256 positions. Number layers from zero. The global layers are 5, 11, 17, 23, 29, 35, 41 and 47. The following cache rule is an illustrative policy imposed on this layout. It is not a default Gemma feature.

Put the image positions in any fixed circular order shared by all layers. At layer `l`, keep `k` consecutive entries starting at `(l * k) % 256`, wrapping around. The budget also sets the stride. Increasing it changes **which** entries survive.

| Positions per layer | Positions covered across all 48 layers | Copies per position across all layers | Positions covered across 8 global layers | With the change below |
| ---: | ---: | ---: | ---: | ---: |
| 80 | 256 | 15 | 256 | 256 |
| 85 | 256 | 15–16 | 99 | 256 |

The global starts move by `6 * k` modulo 256. At 80 they move back 32 places, visiting eight equally spaced starts. At 85 they move back just two places, from 169 to 155. The eight windows then cover only positions 155 through 253 in the chosen order. All 157 remaining positions still occur at least 15 times elsewhere in the stack. Reordering the circle changes their identities but leaves these counts unchanged.

## Count only the layers that can read the distant image

Leave local layers unchanged. Keep the first global start `s`. For the global layer with zero-based **ordinal** `j`, start at `(s + j * k) % N`, where `N` is the number of image positions. This works even when global layers are irregularly spaced.

The first `m` such windows concatenate into `m * k` consecutive visits around the circle. They cover exactly `min(N, m * k)` distinct positions, the largest possible union for those slots. Every complete lap adds one visit per position, and the final partial lap adds at most one more. This guarantees balanced counts across the designated layers only.

The failure depends on coupling the stride to the budget. If every global layer instead retains a superset of its old positions when the budget increases, its union with the other global layers cannot shrink. This example establishes a property of index schedules. It makes no claim about lost visual facts, model accuracy, or speed.

## Context

- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) describes the local and global attention pattern. [Model configuration](https://modelscope.cn/models/LLM-Research/gemma-3-12b-it/resolve/master/config.json).
- [K-VEC](https://arxiv.org/abs/2606.29563) studies coverage across heads and layers. Here the all-layer union is already complete at both budgets.
- [HeadWiseKV](https://arxiv.org/abs/2609.02029) allocates history windows to heads in hybrid models. Here the comparison concerns the overlap of cyclic selections across global layers.
- [RRAttention](https://arxiv.org/abs/2602.05853) rotates sampled query positions across heads. This example concerns retained image keys and values across a subset of layers.
