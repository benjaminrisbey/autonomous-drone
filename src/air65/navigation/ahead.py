"""Works out where each drone will be when the next thing it is sent takes effect.

What the filter believes is about the moment the last picture was taken. Since then the drone has
been sent more sticks, and some of them haven't even reached it yet. A second copy of the filter's
model flies all of those, so a policy can fly as if there were no delay.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from air65.physics.sim import STATE, Sim
from air65.pilots.policy import to_sticks

from .estimator import Filter

LOOK_EVERY = 3  # radio frames between two looks at whether it has flown through its next gate
SUBSTEPS = 5  # physics steps in a radio frame: as good as the simulator's 10 over so short a time


def between(newer: Tensor, middle: Tensor, older: Tensor, off: Tensor) -> Tensor:
    """The `middle` one of three actions (n, 4) sent after each other, moved by a share `off` (n,)
    of a frame towards the older one or, if negative, towards the newer one."""
    off = off[:, None]
    return middle + torch.where(off < 0, off * (middle - newer), off * (older - middle))


class Ahead:
    """What it works out can be read like a simulator's state."""

    def __init__(self, filter_: Filter, frames: int, substeps: int = SUBSTEPS) -> None:
        """`frames` is the longest delay it can look past, in radio frames."""
        own = filter_.model
        self.filter, self.frames = filter_, frames
        self.model = m = Sim(filter_.drone, own.n, substeps=substeps, device=own.device)
        parts: list[tuple[object, object, str]] = [(m, own, name) for name in STATE]
        parts += [(m.controller, own.controller, name) for name in m.controller.STATE]
        # Whose, copied from whom, what, and the tensor it is kept in between flights.
        self._parts = [(mine, its, name, getattr(mine, name).clone()) for mine, its, name in parts]
        self._sent = own.position.new_zeros(own.n, frames + 1, 4)
        self._at, self._still = own.position.new_zeros(2, own.n).unbind()
        self._lefts = torch.arange(frames + 1, device=own.device).unbind()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._trail: list[Tensor] = []
        self.next_gate = torch.zeros(own.n, dtype=torch.long, device=own.device)

    @property
    def position(self) -> Tensor:
        return self.model.position

    @property
    def velocity(self) -> Tensor:
        return self.model.velocity

    @property
    def attitude(self) -> Tensor:
        return self.model.attitude

    @property
    def rate(self) -> Tensor:
        return self.model.rate

    @property
    def voltage(self) -> Tensor:
        """As the drone last reported it."""
        return self.filter.voltage

    @torch.no_grad()
    def compile(self) -> None:
        """Makes it over ten times quicker for one drone on the processor, if Sim.compile() could do
        as much for the simulator. That takes up to half a minute."""
        self._frame = torch.compile(self._frame)
        for _ in range(3):
            self._fly()

    @torch.no_grad()
    def fly(
        self,
        sent: Tensor,
        at: Tensor,
        still: Tensor,
        next_gate: Tensor,
        after: Callable[[Tensor, Tensor, Tensor], Tensor],
    ) -> None:
        """Flies on from what the filter believes. `sent` (n, k, 4) are the actions sent, newest
        first, `at` (n,) is the one of them that the filter flew last, and for `still` (n,) more
        frames nothing they were sent has any effect. `after(from, to, gate)` says which gate comes
        next after such a move."""
        self._sent.copy_(sent[:, : self.frames + 1])
        self._at.copy_(at.clamp(0, self.frames))
        self._still.copy_(still)
        for _, its, name, home in self._parts:
            home.copy_(getattr(its, name))
        self.model.set_mass(self.filter.model.quad.mass_kg)
        self.model.set_drag(torch.exp(self.filter.drag))
        if self._sent.is_cuda:
            graph = self._graph if self._graph is not None else self._record()
            graph.replay()
        else:
            self._trail = self._fly()
        self.next_gate = next_gate
        for start, end in zip(self._trail, self._trail[1:], strict=False):
            self.next_gate = after(start, end, self.next_gate)

    def _record(self) -> torch.cuda.CUDAGraph:
        """Has the GPU do the whole flight without waiting for Python, as FastSim does a frame."""
        homes = [home for *_, home in self._parts]
        before = [home.clone() for home in homes]

        def put_back() -> None:
            for home, value in zip(homes, before, strict=True):
                home.copy_(value)

        self._frame = torch.compile(self._frame)
        self._fly()  # compiling must be over before the recording starts
        put_back()
        self._graph = graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._trail = self._fly()
        put_back()
        return graph

    def _fly(self) -> list[Tensor]:
        """Flies on from the state it has been given. Returns places that it came through."""
        self._go_home()
        trail = [self.model.position.clone()]
        for left in range(self.frames, 0, -1):
            # The newest action is still to come: the last of those sent has to do.
            last = [self._sent[:, max(i, 0)] for i in (left - 2, left - 1, left)]
            self._frame(*last, self._lefts[left])
            if (left - 1) % LOOK_EVERY == 0:
                trail.append(self.model.position.clone())
        for (*_, home), value in zip(self._parts, self._state(), strict=True):
            home.copy_(value)
        self._go_home()
        return trail

    def _frame(self, newer: Tensor, middle: Tensor, older: Tensor, left: Tensor) -> None:
        """Flies the frame that has `left` frames to go to the end, counting itself. The actions are
        the three that may be in force."""
        m, before = self.model, self._state()
        whole = (self._at + 0.5).floor()  # it can only fly whole frames
        goes = (whole >= left) & (whole - left + 1 > self._still)
        m.controller.take_sticks(to_sticks(between(newer, middle, older, self._at - whole)))
        for _ in range(m.substeps):
            m.step_physics(m.controller.step(torch.rad2deg(m.rate)))
        for (mine, _, name, _), old in zip(self._parts, before, strict=True):
            new = getattr(mine, name)
            setattr(mine, name, torch.where(goes.view(-1, *[1] * (new.dim() - 1)), new, old))
        # The model stops dead when it touches the floor. It may just have been too low.
        m.crashed = torch.zeros_like(m.crashed)

    def _state(self) -> list[Tensor]:
        return [getattr(mine, name) for mine, _, name, _ in self._parts]

    def _go_home(self) -> None:
        for mine, _, name, home in self._parts:
            setattr(mine, name, home)
