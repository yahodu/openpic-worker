"""The tenant-scoped repositories: one module per collection (conventions §1.2).

Each module exposes only the reads and the writes conventions §1.2 lists for its
collection, and every read answers a validated contract model rather than a raw
mapping.
"""
