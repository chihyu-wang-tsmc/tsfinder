import importlib.util as u

import atomistic_foundation


def test_version():
    assert atomistic_foundation.__version__ == "0.1.0"


def test_ml_stack_importable():
    assert u.find_spec("torch") and u.find_spec("mace") and u.find_spec("e3nn")
