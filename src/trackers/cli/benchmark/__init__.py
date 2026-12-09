# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Trackers benchmarked by ``trackers benchmark``.

Each key in :data:`BENCHMARK_COMMANDS` names a tracker run over a benchmark test set. McByte and McByte++ support
SoccerNet, MOT17, DanceTrack and SportsMOT. McByte++ uses the ``McByteV2Tracker`` class and the ``mcbytev2`` CLI
identifier.

McByte needs the ``mask`` extra and McByte++ needs ``edgetam``. Heavy imports are deferred until execution so CLI
discovery does not load inference dependencies.
"""

from trackers.cli.benchmark.mcbyte import benchmark_command
from trackers.cli.benchmark.mcbytev2 import benchmark_command as mcbytev2_benchmark_command

__all__ = ["BENCHMARK_COMMANDS", "benchmark_command", "mcbytev2_benchmark_command"]

BENCHMARK_COMMANDS = {
    "mcbyte": benchmark_command,
    "mcbytev2": mcbytev2_benchmark_command,
}
