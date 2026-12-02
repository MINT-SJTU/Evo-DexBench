# Copyright 2026 Evo-DexBench Authors
# SPDX-License-Identifier: Apache-2.0

"""Forkserver preload module activating centralized SAPIEN rendering in CPU env children."""

from __future__ import annotations

import os

_ADDRESS = os.environ.get("EVODEX_RENDER_SERVICE")
if _ADDRESS:
    from dex_benchmark.evaluation.central_render import install_worker

    install_worker(_ADDRESS)
