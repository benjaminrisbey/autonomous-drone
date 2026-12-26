"""How many numbers a pilot is told, and of what. Nothing here needs torch, so that the site on the
internet can tell of it on a small server."""

MOTION = 11  # numbers about the drone itself, before those about the gates
ITSELF = 6  # numbers about the drone that only a filter can work out: Sight.itself()

# Round a circuit of pipes.
GATES_TOLD = 3
PIPES_TOLD = 6  # the nearest ones
GUIDE_TOLD_M = (0.3, 0.7, 1.2, 2.0)  # places this far on along the guide
CIRCUIT_LOOK = MOTION + 12 * GATES_TOLD + 3 * PIPES_TOLD + 3 * len(GUIDE_TOLD_M)
