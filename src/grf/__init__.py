"""Geometric Refinement with Feedback.

The numerical backend is loaded on demand, so command-line help and metric
utilities do not require loading CUDA extensions.
"""
from importlib import import_module

__version__ = "0.1.0"

_EXPORTS = {
    "GRFConfig": (".refinement", "GRFConfig"),
    "GRFRefiner": (".refinement", "GRFRefiner"),
    "InitialState": (".refinement", "InitialState"),
    "Observation": (".refinement", "Observation"),
    "RefinementPipeline": (".pipeline", "RefinementPipeline"),
    "make_initial_state": (".refinement", "make_initial_state"),
    "make_observation": (".refinement", "make_observation"),
    "result_to_dict": (".refinement", "result_to_dict"),
}
__all__ = tuple(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, symbol = _EXPORTS[name]
    value = getattr(import_module(module, __name__), symbol)
    globals()[name] = value
    return value
