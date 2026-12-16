"""Fixtures of the synthgen tests: the scripted fake teacher (scripts/posttrain/traces/fake_teacher.py)."""

from __future__ import annotations

import pytest

import synthgen_helpers  # noqa: F401  (puts scripts/posttrain/traces on sys.path)


@pytest.fixture
def fake_server():
    import fake_teacher

    servers = []

    def start(policy):
        srv, url = fake_teacher.serve(policy)
        servers.append(srv)
        return srv, url

    yield start
    for s in servers:
        s.shutdown()
