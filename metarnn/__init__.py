"""MetaRNN public estimator and extension API."""

from ._version import __version__
from .architectures import register_architecture
from .models import ESTIMATORS, load_model

globals().update(ESTIMATORS)
__all__ = ["__version__", "register_architecture", "load_model"]
__all__.extend(ESTIMATORS)
