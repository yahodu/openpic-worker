"""Test doubles that have behaviour, shared by the specs that need them.

Each module here stands in for a system the suite must not reach — a broker, a
service, a transport — and implements enough of its contract that a spec can
assert what the worker's caller observes instead of only what was sent.
"""
