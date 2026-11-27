from typing import Iterator, Sized, Optional, Sequence

import torch
from torch.utils.data import Sampler


class ResumableEpochSampler(Sampler[int]):
    def __init__(
        self,
        dataset: Sized,
        seed: int,
        batch_size: int,
        num_processes: int,
        weights: Optional[torch.Tensor] = None,
        sampling_group_ranges: Optional[Sequence[Sequence[tuple[int, int]]]] = None,
        sampling_group_probabilities: Optional[Sequence[float]] = None,
    ):
        self.dataset = dataset
        self.seed = int(seed)
        self.batch_size = int(batch_size)
        self.num_processes = int(num_processes)
        self.epoch = 0
        self.epoch_offset = 0
        self.resume_batch_offset = 0
        self.weights = None if weights is None else torch.as_tensor(weights, dtype=torch.double)
        if self.weights is not None:
            if self.weights.ndim != 1 or self.weights.numel() != len(dataset):
                raise ValueError(
                    f"Sampler weights must have shape [{len(dataset)}], got {tuple(self.weights.shape)}"
                )
            if (
                not torch.isfinite(self.weights).all()
                or bool((self.weights < 0).any())
                or not self.weights.any()
            ):
                raise ValueError("Sampler weights must be finite and nonnegative with positive total mass")
        if self.weights is not None and sampling_group_ranges is not None:
            raise ValueError("weights and sampling_group_ranges are mutually exclusive")
        self.sampling_groups = None
        self.sampling_group_probabilities = None
        if sampling_group_ranges is not None:
            if sampling_group_probabilities is None:
                raise ValueError("sampling_group_probabilities are required with sampling_group_ranges")
            probabilities = torch.as_tensor(sampling_group_probabilities, dtype=torch.double)
            if probabilities.ndim != 1 or probabilities.numel() != len(sampling_group_ranges):
                raise ValueError("sampling_group_probabilities must have one value per sampling group")
            # Zero disables a family while retaining the complete dataset partition.
            # The sum-to-one check below also rejects an all-zero distribution.
            if not torch.isfinite(probabilities).all() or bool((probabilities < 0).any()):
                raise ValueError("Sampling group probabilities must be finite and non-negative")
            if not torch.isclose(probabilities.sum(), torch.tensor(1.0, dtype=torch.double)):
                raise ValueError(
                    f"Sampling group probabilities must sum to 1, got {probabilities.sum().item()}"
                )

            groups = []
            all_ranges = []
            for group_ranges in sampling_group_ranges:
                starts = []
                lengths = []
                for start, end in group_ranges:
                    start, end = int(start), int(end)
                    if not 0 <= start < end <= len(dataset):
                        raise ValueError(
                            f"Invalid sampling range [{start}, {end}) for dataset length {len(dataset)}"
                        )
                    starts.append(start)
                    lengths.append(end - start)
                    all_ranges.append((start, end))
                if not starts:
                    raise ValueError("Sampling groups cannot be empty")
                groups.append(
                    (
                        torch.tensor(starts, dtype=torch.long),
                        torch.tensor(lengths, dtype=torch.long).cumsum(0),
                    )
                )
            cursor = 0
            for start, end in sorted(all_ranges):
                if start != cursor:
                    raise ValueError(
                        "Sampling group ranges must partition the dataset exactly; "
                        f"expected range start {cursor}, got {start}"
                    )
                cursor = end
            if cursor != len(dataset):
                raise ValueError(
                    "Sampling group ranges must cover the complete dataset; "
                    f"covered {cursor}/{len(dataset)} samples"
                )
            self.sampling_groups = groups
            self.sampling_group_probabilities = probabilities

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def set_epoch_offset(self, epoch_offset: int):
        self.epoch_offset = int(epoch_offset)

    def set_resume_batch_offset(self, batch_in_epoch: int):
        self.resume_batch_offset = int(batch_in_epoch)

    def clear_resume_batch_offset(self):
        self.resume_batch_offset = 0

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator(device="cpu")
        g.manual_seed(self.seed + self.epoch + self.epoch_offset)
        sample_offset = 0
        if self.epoch == 0 and self.resume_batch_offset > 0:
            sample_offset = self.resume_batch_offset * self.batch_size * self.num_processes
        if self.sampling_groups is not None:
            return self._iter_grouped(g, sample_offset)
        if self.weights is None:
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = self._weighted_indices(g).tolist()
        if sample_offset > 0:
            indices = indices[sample_offset:]
        return iter(indices)

    def _iter_grouped(self, generator: torch.Generator, sample_offset: int) -> Iterator[int]:
        """Stream domain-first samples without constructing a dataset-sized index list."""
        chunk_size = 1 << 16
        remaining = len(self.dataset)
        skip = min(int(sample_offset), remaining)
        while remaining > 0:
            count = min(chunk_size, remaining)
            group_choices = torch.multinomial(
                self.sampling_group_probabilities,
                num_samples=count,
                replacement=True,
                generator=generator,
            )
            indices = torch.empty(count, dtype=torch.long)
            for group_index, (starts, cumulative_lengths) in enumerate(self.sampling_groups):
                positions = torch.nonzero(group_choices == group_index, as_tuple=False).flatten()
                if positions.numel() == 0:
                    continue
                local_indices = torch.randint(
                    int(cumulative_lengths[-1].item()),
                    (positions.numel(),),
                    generator=generator,
                )
                segment_indices = torch.searchsorted(cumulative_lengths, local_indices, right=True)
                previous_ends = torch.zeros_like(local_indices)
                has_previous = segment_indices > 0
                previous_ends[has_previous] = cumulative_lengths[segment_indices[has_previous] - 1]
                indices[positions] = starts[segment_indices] + local_indices - previous_ends

            if skip >= count:
                skip -= count
            else:
                yield from indices[skip:].tolist()
                skip = 0
            remaining -= count

    def _weighted_indices(self, generator: torch.Generator) -> torch.Tensor:
        """Sample arbitrary-size categorical weights without PyTorch's 2^24 limit."""
        max_categories = 1 << 24
        if self.weights.numel() <= max_categories:
            return torch.multinomial(
                self.weights,
                num_samples=len(self.dataset),
                replacement=True,
                generator=generator,
            )

        # Sampling a chunk proportional to its total mass, followed by an item
        # inside that chunk, is exactly equivalent to one flat multinomial draw.
        chunks = self.weights.split(max_categories)
        chunk_sums = torch.stack([chunk.sum() for chunk in chunks])
        chunk_choices = torch.multinomial(
            chunk_sums,
            num_samples=len(self.dataset),
            replacement=True,
            generator=generator,
        )
        indices = torch.empty(len(self.dataset), dtype=torch.long)
        for chunk_index, chunk_weights in enumerate(chunks):
            positions = torch.nonzero(chunk_choices == chunk_index, as_tuple=False).flatten()
            if positions.numel() == 0:
                continue
            local_indices = torch.multinomial(
                chunk_weights,
                num_samples=positions.numel(),
                replacement=True,
                generator=generator,
            )
            indices[positions] = chunk_index * max_categories + local_indices
        return indices

    def __len__(self) -> int:
        return len(self.dataset)
