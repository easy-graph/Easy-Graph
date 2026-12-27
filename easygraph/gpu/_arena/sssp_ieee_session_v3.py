"""Install IEEE SSSP while keeping the session's normal query and journal path."""
from easygraph.gpu._arena.device_delta_ieee_v3 import DeviceResidentDeltaSSSP


def install_device_delta(session):
    if getattr(session.native_sssp, 'ieee_distances', False) is True:
        raise ValueError('IEEE SSSP already installed')
    session.native_sssp = DeviceResidentDeltaSSSP(session.native_sssp)
    session.native_sssp.ieee_distances = True
    return session
