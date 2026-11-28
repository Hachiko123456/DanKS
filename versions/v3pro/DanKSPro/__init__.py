"""Inference-only enhancements for the separately installed DanKS V3 package."""

GENERATION = "v3pro"
__all__ = ["GENERATION", "ProPolicy", "PureExactConfig"]


def __getattr__(name):
    if name == "ProPolicy":
        from .policy import ProPolicy
        return ProPolicy
    if name == "PureExactConfig":
        from .endgame.runtime import PureExactConfig
        return PureExactConfig
    raise AttributeError(name)
