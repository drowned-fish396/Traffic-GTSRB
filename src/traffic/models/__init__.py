"""Model zoo. Importing this package registers every module in it (one file per network)."""
import importlib
import pkgutil

from traffic.models.factory import Param, build_model, count_params, get_spec, model_names, register_model  # noqa: F401

for _mod in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_mod.name}")
