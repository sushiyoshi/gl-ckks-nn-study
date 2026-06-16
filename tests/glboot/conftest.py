"""Shared fixtures for glboot tests."""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from glboot import params  # noqa: E402

VECTORS = os.path.join(os.path.dirname(__file__), "vectors")


@pytest.fixture
def toy_a():
    return params.toy_a()


@pytest.fixture
def toy_b():
    return params.toy_b()


@pytest.fixture
def table1():
    return params.table1_ours()


@pytest.fixture
def vec_toy_a():
    with open(os.path.join(VECTORS, "toy_a.json")) as fh:
        return json.load(fh)
