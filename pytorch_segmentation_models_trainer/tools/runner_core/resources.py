"""Resource accounting shared by scheduled runners."""

from typing import Any, Dict, Optional


class ResourcePool:
    """Tracks GPU/CPU capacity for the scheduler — reserve/release only,
    all from the main scheduler thread (worker threads never touch this).

    A single accounting model covers both cases: reserving "the full
    capacity" of a GPU (the default when a step gives no ``vram_gb``) looks
    identical, bookkeeping-wise, to a multi-GPU step reserving N whole GPUs
    exclusively — both just mean "this GPU's free capacity drops to 0 until
    released". Bin-packing (`gpus: 1` with an explicit `vram_gb`) is the
    only case where a GPU's free capacity can be partially consumed and
    shared with other steps.
    """

    def __init__(self, resources_cfg) -> None:
        gpus_cfg = list(resources_cfg.get("gpus", []) or []) if resources_cfg else []
        self.capacity: Dict[int, float] = {
            int(g.id): float(g.vram_gb) for g in gpus_cfg
        }
        self.free: Dict[int, float] = dict(self.capacity)
        self.cpu_capacity: int = (
            int(resources_cfg.get("max_parallel_cpu_steps", 1)) if resources_cfg else 1
        )
        self.cpu_free: int = self.cpu_capacity

    def can_ever_satisfy(self, step) -> bool:
        """Static feasibility check — could this step *ever* run, given
        the configured resources? Used at construction time so an
        unsatisfiable request fails fast instead of stalling the scheduler."""
        gpus_needed = int(step.get("gpus", 0) or 0)
        if gpus_needed == 0:
            return True
        if gpus_needed > len(self.capacity):
            return False
        if gpus_needed == 1:
            vram = step.get("vram_gb", None)
            if vram is None:
                return len(self.capacity) > 0
            return any(cap >= float(vram) for cap in self.capacity.values())
        return True

    def try_reserve(self, step) -> Optional[Dict[str, Any]]:
        """Attempt to reserve this step's resources right now.

        Returns a reservation token to pass back to :meth:`release`, or
        ``None`` if not currently available (caller should retry later).
        """
        gpus_needed = int(step.get("gpus", 0) or 0)

        if gpus_needed == 0:
            if self.cpu_free > 0:
                self.cpu_free -= 1
                return {"type": "cpu"}
            return None

        if gpus_needed == 1:
            vram = step.get("vram_gb", None)
            if vram is None:
                candidates = [
                    gid for gid, cap in self.capacity.items() if self.free[gid] == cap
                ]
                if not candidates:
                    return None
                gid = candidates[0]
                self.free[gid] = 0.0
                return {"type": "gpu", "ids": [gid], "full": True}
            need = float(vram)
            candidates = sorted(
                (gid for gid, free in self.free.items() if free >= need),
                key=lambda g: self.free[g],
            )
            if not candidates:
                return None
            gid = candidates[0]  # best-fit: tightest free slot that still fits
            self.free[gid] -= need
            return {"type": "gpu", "ids": [gid], "full": False}

        # Multi-GPU (exclusive): needs `gpus_needed` completely idle GPUs.
        candidates = [
            gid for gid, cap in self.capacity.items() if self.free[gid] == cap
        ]
        if len(candidates) < gpus_needed:
            return None
        chosen = candidates[:gpus_needed]
        for gid in chosen:
            self.free[gid] = 0.0
        return {"type": "gpu", "ids": chosen, "full": True}

    def release(self, step, reservation: Dict[str, Any]) -> None:
        if reservation["type"] == "cpu":
            self.cpu_free += 1
            return
        if reservation["full"]:
            for gid in reservation["ids"]:
                self.free[gid] = self.capacity[gid]
        else:
            gid = reservation["ids"][0]
            self.free[gid] += float(step.vram_gb)
