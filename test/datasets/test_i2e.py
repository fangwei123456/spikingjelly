import io

import numpy as np
import torch


def test_unpack_event_data_decodes_shape_and_bits():
    from spikingjelly.datasets.i2e import _unpack_event_data

    shape = (2, 2, 3, 3)
    bits = np.array([1, 0, 0, 1, 0, 0, 1, 0, 0] + [0] * 27, dtype=np.uint8)
    raw = np.concatenate(
        [np.array(shape, dtype=np.uint16).view(np.uint8), np.packbits(bits)]
    )
    buffer = io.BytesIO()
    np.save(buffer, raw)

    event = _unpack_event_data({"data": buffer.getvalue()})

    assert event.shape == shape
    assert event.dtype == torch.float32
    assert set(event.flatten().tolist()) <= {0.0, 1.0}
    assert event[0, 0, 0, 0] == 1.0
    assert event[0, 0, 0, 2] == 0.0
