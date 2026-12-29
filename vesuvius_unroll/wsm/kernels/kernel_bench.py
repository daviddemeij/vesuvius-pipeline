from contextlib import ExitStack, contextmanager
from importlib import import_module

@contextmanager
def install(model, atlas, attention=None, convolutions=None):
    """Apply changes only for the lifetime of a single GPU graph capture."""
    with ExitStack() as stack:
        for name, option in (("attention", attention), ("convolutions", convolutions)):
            if option is None:
                continue
            module = import_module(f".{name}", package=__package__)
            if option not in module.options():
                raise ValueError(f"Unknown {name} option {option!r}")
            stack.enter_context(module.install(model, atlas, option))
        yield


def capture(model, atlas, first, *, attention=None, convolutions=None, replay_cls=None):
    """Build an opt-in predictor in a dedicated WSM worker, retaining graph inputs."""
    if replay_cls is None:
        from .packed import PackedReplay as replay_cls
    with install(model, atlas, attention, convolutions):
        predictor = replay_cls(model, atlas, first)
    # Graph nodes address the original weights even after capture. Keep them
    # alive for the lifetime of the graph, including any separate profile pass.
    predictor._graph_model = model
    return predictor


