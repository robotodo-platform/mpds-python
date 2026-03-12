# SPDX-License-Identifier: Apache-2.0

import av.codec.hwaccel


class mp_use_device:
    _hwaccel: av.codec.hwaccel.HWAccel | None = None
    _hwaccel_orig: av.codec.hwaccel.HWAccel | None = None

    def __init__(self, device: str | None = None, force: bool = False):
        self.__class__._hwaccel_orig = self.__class__._hwaccel
        if device is None:
            self.__class__._hwaccel = None
        else:
            self.__class__._hwaccel = av.codec.hwaccel.HWAccel(
                device_type=device, 
                allow_software_fallback=not force,
            )

    def __enter__(self):
        pass
    
    def __exit__(self, *_):
        self.__class__._hwaccel = self.__class__._hwaccel_orig


def mp_devices_available():
    return [
        *av.codec.hwaccel.hwdevices_available(),
        None,
    ]