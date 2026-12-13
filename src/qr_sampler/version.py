"""The installed version of qr-sampler, in a module nothing else depends on.

The package root exports it as ``qr_sampler.__version__``. Modules inside the
package import it from here: the root imports most of the package, so a
module that imported the root for one string would import itself.
"""

from __future__ import annotations

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("qr-sampler")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]
