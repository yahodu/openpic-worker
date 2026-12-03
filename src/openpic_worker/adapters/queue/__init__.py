"""The queue adapters: each broker behind the four-method port (contract §10.4).

A module here owns one client library, so swapping Upstash for SQS is one
adapter module and one ``QUEUE_PROVIDER`` value.
"""
