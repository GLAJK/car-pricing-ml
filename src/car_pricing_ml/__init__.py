"""car-pricing-ml: fair market price estimates for used cars in Egypt."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("car-pricing-ml")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0"

__all__ = ["__version__"]
