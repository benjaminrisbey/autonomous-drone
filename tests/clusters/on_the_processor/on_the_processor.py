"""Lets train-circuit learn on the processor, slowly, where there is no graphics card. Python runs
this by itself, before anything else, where both files here are among the installed packages."""

import sys

if "train-circuit" in sys.orig_argv:
    from functools import partial

    from air65.physics import fast, sim
    from air65.trials import racers

    vars(fast)["FastSim"] = partial(sim.Sim, device="cpu")
    vars(racers)["Given"] = partial(racers.Given, device="cpu")
