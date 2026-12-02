"""The logging adapters: the sinks that speak a vendor (conventions §6.1, §6.6).

The port in ``openpic_worker.logging`` owns the record; a module here only ships
it, so the vendor name never leaves this package.
"""
