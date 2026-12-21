"""
HolyWhisper Core Modules

Intentionally empty: eager re-exports would pull ``modules.core`` (and the main
torch/logging stack) into a ``multiprocessing`` ``spawn`` child that only needs
its own worker module (``modules.inference.engines.inference_worker``).
"""
