"""Inference engine implementations.

Intentionally empty of eager imports so a ``multiprocessing`` ``spawn`` child
can import its worker module without loading every engine and the parent
client first. Import submodules directly
(e.g. ``from modules.inference.engines.engine_factory import create_engine``).
"""
