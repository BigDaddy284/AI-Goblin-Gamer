import pytest

from ai_goblin_gamer.core import (
    AdapterError,
    Capability,
    CapabilityError,
    GoblinError,
    InvalidValueError,
    NotConnectedError,
)


@pytest.mark.parametrize(
    "error_type", [InvalidValueError, AdapterError, NotConnectedError, CapabilityError]
)
def test_every_error_is_a_goblin_error(error_type: type[Exception]) -> None:
    assert issubclass(error_type, GoblinError)


def test_invalid_value_error_is_a_value_error() -> None:
    assert issubclass(InvalidValueError, ValueError)


def test_not_connected_is_an_adapter_error() -> None:
    assert issubclass(NotConnectedError, AdapterError)


def test_capability_error_names_the_capability() -> None:
    err = CapabilityError(Capability.WRITE_MEMORY, "can't write")
    assert err.capability is Capability.WRITE_MEMORY
    assert str(err) == "can't write"
