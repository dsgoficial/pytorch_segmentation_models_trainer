"""Benchmark integration. Install the benchmark extra before selecting these modes."""


def require_harness(version="0.5.0"):
    """Return the installed harness after checking its protocol version."""
    try:
        import geo_eval_harness
    except ImportError as exc:
        raise ImportError(
            "Install with pip install 'pytorch_segmentation_models_trainer[benchmark]'"
        ) from exc
    if geo_eval_harness.__version__ != version:
        raise ValueError(
            f"Expected geo-eval-harness {version}, found {geo_eval_harness.__version__}"
        )
    return geo_eval_harness


def __getattr__(name):
    if name == "SmtBenchModel":
        from .bench_model import SmtBenchModel

        return SmtBenchModel
    raise AttributeError(name)
