"""The storage adapters: each store behind the two-object port (schema §11.2).

A module here owns one store or one key grammar, so no caller names a bucket and
swapping the store is one adapter plus one ``STORAGE_PROVIDER`` value.
"""
