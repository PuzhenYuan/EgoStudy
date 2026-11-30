"""Convert independent recordings in workers and assign dataset indices in source order."""

import argparse
import os
import shutil
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .caption import Annotator
from .lerobot import EncodedVideo, validate_clip


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def add_worker_arguments(parser, caption_workers):
    parser.add_argument("--workers", type=positive_int, default=32, help="Conversion processes (default: 32)")
    parser.add_argument(
        "--caption-workers",
        type=positive_int,
        default=caption_workers,
        help=f"Maximum simultaneous caption requests (default: {caption_workers})",
    )


class RecordingWriter:
    """Keep frame arrays in the worker. Only episode metadata crosses the process queue."""

    def __init__(self, directory):
        self.directory = directory
        directory.mkdir()
        self.episodes = []

    def append(self, values, views, caption, source):
        validate_clip(values, views, caption, source)
        clip = self.directory / str(len(self.episodes))
        clip.mkdir()
        videos = {key: EncodedVideo.encode(clip / f"{key}.mp4", frames) for key, frames in views.items()}
        np.savez(clip / "frames.npz", **values)
        self.episodes.append((clip, videos, caption, source))

    def publish(self, writer):
        for clip, videos, caption, source in self.episodes:
            with np.load(clip / "frames.npz", allow_pickle=False) as frames:
                writer.append(dict(frames), videos, caption, source)
        shutil.rmtree(self.directory)


_caption_slots = None


def _init_worker(slots, gpus, next_gpu):
    global _caption_slots
    _caption_slots = slots
    if gpus:
        with next_gpu.get_lock():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpus[next_gpu.value % len(gpus)])
            next_gpu.value += 1


def _stage_recording(convert, source, directory, cache):
    writer = RecordingWriter(directory)
    with Annotator(cache, request_slots=_caption_slots) as annotator:
        convert(source, writer, annotator)
    return writer


def convert_sources(sources, convert, writer, cache, workers, caption_workers, *, gpus=None):
    """Run convert(source, writer, annotator) once per source, preserving its clip order."""
    workers = min(workers, len(sources))
    if workers <= 1:
        if gpus:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpus[0])
        with Annotator(cache) as annotator:
            for source in sources:
                convert(source, writer, annotator)
        return

    # Workers open their own HDF5, HTTP and renderer handles. Stage beside the
    # output so publishing encoded video only needs a filesystem rename.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    ctx = get_context("spawn")
    slots = ctx.BoundedSemaphore(min(workers, caption_workers))
    next_gpu = ctx.Value("i", 0) if gpus else None
    with TemporaryDirectory(dir=writer.root.parent) as tmp, ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(slots, gpus, next_gpu),
    ) as pool:
        jobs = enumerate(sources)

        def submit(job):
            index, source = job
            return pool.submit(_stage_recording, convert, source, Path(tmp) / str(index), cache)

        # Bound pending recordings even when an early recording is slow to finish.
        pending = deque(submit(job) for job in islice(jobs, 2 * workers))
        try:
            while pending:
                recording = pending.popleft().result()
                recording.publish(writer)
                job = next(jobs, None)
                if job is not None:
                    pending.append(submit(job))
        finally:
            for future in pending:
                future.cancel()
