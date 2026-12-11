# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Experimental tail entry points do not import the architecture backend."""

import os
import subprocess
import sys


def test_kimi_k3_moe_tail_import_is_lazy():
    program = """
import importlib
import sys
api = importlib.import_module('flashinfer.kimi_k3_moe_tail')
for name in api.__all__:
    assert getattr(api, name).is_experimental
assert not any(name.startswith('flashinfer.experimental.kimi_k3_moe_tail') for name in sys.modules)
try:
    api.create_kimi_k3_moe_tail_workspace(None, 8, 128, 128, enable_chunking=False, backend='invalid')
except ValueError:
    pass
else:
    raise AssertionError('invalid backend was accepted')
assert not any(name.startswith('flashinfer.experimental.kimi_k3_moe_tail') for name in sys.modules)
"""
    subprocess.run(
        [sys.executable, "-c", program],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        check=True,
        timeout=120,
    )
