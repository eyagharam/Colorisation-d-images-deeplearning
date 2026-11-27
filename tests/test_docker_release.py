import pytest

from src.ops.docker_release import release, startup_memory_block


def test_docker_operations_require_download_authorization(tmp_path):
    with pytest.raises(PermissionError):
        release(tmp_path / 'status.json')
    assert not (tmp_path / 'status.json').exists()


@pytest.mark.parametrize('ram,swap,low_memory,allowed', [
    (2400, 0, False, True),
    (1600, 8000, False, False),
    (1600, 8000, True, True),
    (900, 8000, True, False),
    (1600, 500, True, False),
])
def test_explicit_low_memory_mode_still_requires_physical_and_virtual_reserve(ram, swap, low_memory, allowed):
    blocked = startup_memory_block(ram * 2**20, swap * 2**20, low_memory)
    assert (blocked is None) is allowed
