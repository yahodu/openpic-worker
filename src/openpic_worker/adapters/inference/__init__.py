"""The inference adapters: the fake backend and the vendor-backed engine.

Each module satisfies ``openpic_worker.ports.inference.InferencePort``, and the one
factory here picks between them from ``INFERENCE_BACKEND`` (conventions §7).
"""
