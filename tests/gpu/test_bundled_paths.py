"""The GPU used for an occupancy check must also own the launch."""
import sys

from types import SimpleNamespace

import pytest

from easygraph.gpu import _bundled_paths as paths


class DriverError(RuntimeError):
    def __init__(self, status):
        super().__init__(status)
        self.status = status


class Function:
    def __init__(self, name, cooperative=True, failure=False):
        self.kernel = SimpleNamespace(ptr=name)
        self.enable_cooperative_groups = cooperative
        self.failure = failure

    def __call__(self, *args, **kwargs):
        if self.failure:
            raise DriverError(700)
        return self.kernel.ptr


@pytest.fixture
def virtual_cuda(tmp_path, monkeypatch):
    log = []
    image = tmp_path / "_frontiers.fatbin"
    state = SimpleNamespace(device=None, image=image, log=log, mode="ok")
    runtime = SimpleNamespace(is_hip=False, getDevice=lambda: state.device)

    class Module:
        def __init__(self, path, enable_cooperative_groups):
            assert enable_cooperative_groups and path == str(image)
            assert state.device is not None

        def get_function(self, name):
            log.append((state.device, name))
            if isinstance(state.mode, int):
                raise DriverError(state.mode)
            return Function(
                state.device, state.mode != "ordinary", state.mode == "failed"
            )

    driver = SimpleNamespace(CUDADriverError=DriverError)
    cuda = SimpleNamespace(runtime=runtime, driver=driver)
    monkeypatch.setitem(
        sys.modules, "cupy", SimpleNamespace(cuda=cuda, RawModule=Module)
    )
    monkeypatch.setattr(paths, "_BUNDLE", image)
    paths._load.cache_clear()
    yield state
    paths._load.cache_clear()


def test_device_changes_between_late_lookups(virtual_cuda):
    state = virtual_cuda
    source = Function("runtime")
    assert paths.selected(source, "bfs", 1, 4, 6, 0) is source
    state.image.touch()
    kernel = paths.selected(source, "bfs", 1, 4, 6, False)
    assert state.log == []
    for device in (1, 0, 1):
        state.device = device
        assert kernel.kernel.ptr == kernel() == device
    assert state.log == [(1, "eg_bfs_1_4_6_0"), (0, "eg_bfs_1_4_6_0")]


@pytest.mark.parametrize("mode", [209, 222, 500, "ordinary", "failed", 700, 2])
def test_only_unavailable_images_use_the_source(virtual_cuda, mode):
    state = virtual_cuda
    state.image.touch()
    state.mode = mode
    state.device = 2
    kernel = paths.selected(Function("runtime"), "sssp", 8, True)
    if mode in (209, 222, 500, "ordinary"):
        assert kernel.kernel.ptr == kernel() == "runtime"
    else:
        with pytest.raises(DriverError):
            kernel()
    assert state.log == [(2, "eg_sssp_8_1")]
