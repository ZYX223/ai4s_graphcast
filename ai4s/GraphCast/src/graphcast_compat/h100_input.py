"""NP16 Native input path for two single-sample microbatches on one H100."""

import ctypes
import os
from dataclasses import replace

import torch

from . import np16_pool


def disable_process_thp():
    # PR_SET_THP_DISABLE affects only this Linux training process.
    if ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def pooled_producer(producer):
    def prepare(request):
        old = np16_pool.enable()
        try:
            return producer(request)
        finally:
            np16_pool.restore(old)

    return prepare


def _map_batch(batch, move):
    feedback = tuple(
        replace(item, residual_to_absolute=move(item.name, item.residual_to_absolute))
        for item in batch.feedback_updates
    )
    fields = (
        "initial_input_features",
        "forcing_features",
        "target_absolute_features",
        "latitude_weights",
        "channel_weights",
        "diagnostic_channel_weights",
        "sample_weights",
    )
    return replace(
        batch,
        feedback_updates=feedback,
        **{key: move(key, value) for key in fields if (value := getattr(batch, key)) is not None},
    )


class PrefetchUpload:
    def __init__(self):
        self.buffers = {}
        self.stream = torch.cuda.Stream()
        self.done = None

    def _pin(self, index, name, value):
        key = index, name
        # Only forcing and targets grow with the rollout, up to twelve leads.
        variable = name in ("forcing_features", "target_absolute_features")
        if key not in self.buffers:
            shape = (12, *value.shape[1:]) if variable else value.shape
            self.buffers[key] = torch.empty(shape, dtype=value.dtype, pin_memory=True)
        buf = self.buffers[key]
        return (buf[: len(value)] if variable else buf).copy_(value)

    def stage(self, update):
        # Host buffers cannot be overwritten until both DMA copies complete.
        if self.done is not None:
            self.done.synchronize()
        pinned = [
            _map_batch(part.batch, lambda name, x, i=i: self._pin(i, name, x))
            for i, part in enumerate(update.microbatches)
        ]
        compute = torch.cuda.current_stream()

        def upload(name, value):
            tensor = value.to(self.stream.device, non_blocking=True)
            tensor.record_stream(compute)
            return tensor

        with torch.cuda.stream(self.stream):
            pending = [(_map_batch(host, upload), self.stream.record_event()) for host in pinned]
        self.done = pending[-1][1]
        return pending
