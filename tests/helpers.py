"""Shared test fixtures (synthetic only)."""

from holdout_harness.plugins import load_builtin_plugins
from holdout_harness.registry import Registry


def full_registry() -> Registry:
    reg = Registry()
    for plugin in load_builtin_plugins():
        reg.register_plugin(plugin)
    return reg


def benchmark_for(domain: str):
    for plugin in load_builtin_plugins():
        if plugin.domain == domain:
            return plugin.benchmark()
    raise KeyError(domain)
