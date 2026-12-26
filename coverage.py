"""每层保留更多图像位置时，核对能从远处直接读图的全局层合计覆盖了多少位置。

Count unique image positions retained in the global layers. No model is run.
Author: jianyingzhihe
"""

from collections import Counter


def visits(size, keep, starts):
    """按给定起点在环上取连续位置，逐个位置统计被保留的次数。"""
    return Counter(
        (start + offset) % size
        for start in starts
        for offset in range(keep)
    )


def compare(keep):
    """比较按全部层编号轮换和只按全局层出现顺序轮换。"""
    size = 256
    global_layers = range(5, 48, 6)
    original = [layer * keep % size for layer in range(48)]
    global_starts = [original[layer] for layer in global_layers]
    reordered = [(global_starts[0] + j * keep) % size for j in range(len(global_layers))]
    all_counts = visits(size, keep, original)
    before = visits(size, keep, global_starts)
    after = visits(size, keep, reordered)
    assert len(after) == min(size, len(global_layers) * keep)
    counts = [after[pos] for pos in range(size)]
    assert max(counts) - min(counts) <= 1
    return (len(all_counts), min(all_counts.values()), max(all_counts.values()),
            len(before), len(after))


if __name__ == "__main__":
    print("kept  all_unique  min_copies  max_copies  global_unique  global_by_ordinal")
    for k, expected in [(80, (256, 15, 15, 256, 256)), (85, (256, 15, 16, 99, 256))]:
        result = compare(k)
        if result != expected:
            raise RuntimeError((k, result, expected))
        print(k, *result, sep="          ")
