"""The internal API adapters: one signer and one signed client (contract §0.3).

A module here owns one wire concern — the MAC and its headers, the route table,
or the transport and its classification — so no caller signs its own request and
no two call sites can sign slightly differently.
"""
