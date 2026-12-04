"""The inference domain: the resolved model set, the device decision and one cache.

Everything here is engine-agnostic and vendor-free (conventions §7, §8): the model
set is a pure function of the registry documents, the device is a decision over a
probe, and the cache is the one place a model file is fetched. The adapters that
actually run a model live under ``openpic_worker.adapters.inference``.
"""
