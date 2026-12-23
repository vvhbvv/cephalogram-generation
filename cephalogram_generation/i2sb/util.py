# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

def space_indices(num_steps, count):
    """Select evenly spaced indices, including both endpoints when count > 1."""
    if not 1 <= count <= num_steps:
        raise ValueError(f"Cannot select {count} steps from {num_steps} positions.")
    if count == 1:
        return [0]

    stride = (num_steps - 1) / (count - 1)
    index = 0.0
    steps = []
    for _ in range(count):
        steps.append(round(index))
        index += stride
    return steps


def unsqueeze_xdim(value, xdim):
    return value[(...,) + (None,) * len(xdim)]
