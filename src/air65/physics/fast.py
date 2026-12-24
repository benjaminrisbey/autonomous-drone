"""Sim for very many drones on an NVIDIA GPU: the same flight, about 50 times quicker.

The GPU spends most of plain Sim's time waiting for Python to ask for the next small sum. Here
torch.compile joins one physics step's sums together, and a CUDA graph records a whole radio frame,
so that Python asks once a frame. The first step takes several seconds to set that up.
"""

from typing import Any, override

import torch
from torch import Tensor

from .params import Drone, Value
from .sim import STATE, Sim


class FastSim(Sim):
    """Used like Sim, with two differences.

    step() writes the new state into the same tensors, so clone any you want to keep. And the
    recording reads the drones' numbers (quad, battery, controller) where they are, so assigning a
    new tensor has no effect. Use set_mass() for the mass. Any other number has to be changed in
    place, along with what Sim.__init__ works out from it, such as _inertia.
    """

    def __init__(
        self, drone: Drone[Value], n: int, device: str | torch.device = "cuda", **kwargs: Any
    ) -> None:
        super().__init__(drone, n, device=device, **kwargs)
        if self.device.type != "cuda":
            raise ValueError("FastSim needs an NVIDIA GPU; use Sim on anything else")
        self._homes = [
            (owner, name, getattr(owner, name).clone())
            for owner, names in ((self, STATE), (self.controller, self.controller.STATE))
            for name in names
        ]
        self._sticks = torch.zeros(n, 4, device=self.device, dtype=self.dtype)
        self._graph: torch.cuda.CUDAGraph | None = None

    @override
    @torch.no_grad()
    def step(self, sticks: Tensor) -> None:
        graph = self._graph if self._graph is not None else self._record()
        self._go_home()
        self._sticks.copy_(sticks)
        graph.replay()

    def _go_home(self) -> None:
        """Puts the state back in the tensors the recording uses, if a reset replaced any."""
        for owner, name, home in self._homes:
            value = getattr(owner, name)
            if value is not home:
                home.copy_(value)
                setattr(owner, name, home)

    def _record(self) -> torch.cuda.CUDAGraph:
        self._go_home()
        before = [home.clone() for _, _, home in self._homes]
        substep = torch.compile(self._substep)

        def frame() -> None:
            self.controller.take_sticks(self._sticks)
            for _ in range(self.substeps):
                substep()
            self._go_home()

        for _ in range(3):  # compiling must be over before the recording starts
            frame()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            frame()
        for (_, _, home), value in zip(self._homes, before, strict=True):
            home.copy_(value)
        self._graph = graph
        return graph


def quickest(drone: Drone[Value], n: int, device: str | torch.device = "cuda") -> Sim:
    """FastSim on a GPU, and on the processor a Sim that has been compiled."""
    if torch.device(device).type == "cuda":
        return FastSim(drone, n, device=device)
    sim = Sim(drone, n, device=device)
    sim.compile()
    return sim
