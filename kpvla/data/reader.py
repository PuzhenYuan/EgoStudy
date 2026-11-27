import json
from functools import lru_cache

import av


def sampling_mode(config):
    names = ["uniform_random", "uniform_episode", "uniform_start", "uniform_temporal"]
    active = [n for n in names if config.get(n + "_sampling", False)]
    if len(active) > 1:
        raise ValueError("Temporal samplers are mutually exclusive: " + str(active))
    return active[0].replace("uniform_episode", "uniform_random") if active else "contiguous"


class Catalog:
    @lru_cache(maxsize=4)
    def tasks(self, ds):
        return {
            r["task_index"]: r["task"]
            for r in map(json.loads, (self.roots[ds] / "meta/tasks.jsonl").open())
        }

    def image(self, ds, ep, key, index):
        info = self.info[ds]
        path = self.roots[ds] / info["video_path"].format(
            episode_chunk=ep // info["chunks_size"], episode_index=ep, video_key=key
        )
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"
            stream.codec_context.thread_count = 1
            # Seek in timestamp units, then decode until the requested frame.
            time = index / info["fps"]
            container.seek(int(time / stream.time_base), stream=stream, backward=True)
            for frame in container.decode(stream):
                if float(frame.time) + 0.5 / info["fps"] >= time:
                    return frame.to_image()
        raise RuntimeError(f"Frame {index} missing in {path}")


def collate_examples(examples):
    return examples
