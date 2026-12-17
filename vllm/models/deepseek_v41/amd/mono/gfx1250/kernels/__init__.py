# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Ported from ROCm/ATOM c7217c23f (pull request 4542): atom/models/deepseek_v41/mono/gfx1250/kernels/__init__.py
# ruff: noqa
# fmt: off
"""The gfx1250 single-launch decode step's FlyDSL kernel: step.build (the step), its stage modules, and the shared
layouts / plans (layout, index_plan, moe_plan).
"""
