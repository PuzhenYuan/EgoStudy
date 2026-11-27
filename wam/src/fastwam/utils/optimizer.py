"""Optimizer parameter grouping without changing per-parameter hyperparameters."""


def zero_safe_param_groups(parameters, world_size, max_partition_numel=2**30):
    """Bound ZeRO-1/2 flattened FP32 partitions by splitting identical groups.

    Wan2.1 + ActionDiT has >17B trainable parameters: one group across eight
    ranks exceeds 2**31 elements per optimizer tensor. That update path produced
    non-finite Adam moments on our CUDA/ZeRO stack despite finite input grads.
    Smaller groups avoid it without changing AdamW's per-parameter update.
    The cap leaves room for ZeRO's alignment padding. Small models keep one group.
    """
    if world_size < 1 or max_partition_numel < 1:
        raise ValueError("world_size and max_partition_numel must be positive")
    limit = world_size * max_partition_numel
    groups, current, count = [], [], 0
    for parameter in parameters:
        size = parameter.numel()
        if size > limit:
            raise ValueError(f"One parameter has {size} elements, exceeding ZeRO group limit {limit}")
        if current and count + size > limit:
            groups.append({"params": current})
            current, count = [], 0
        current.append(parameter)
        count += size
    if current:
        groups.append({"params": current})
    return groups
