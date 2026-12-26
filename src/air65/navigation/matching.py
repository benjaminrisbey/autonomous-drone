"""Tells which of the detector's answers is which point on the map, such as the joints of pipes.

The joints all look alike, and now and then the detector makes one up. After a hard turn with none
in view the drone can be further out than two joints are apart. So this looks for whole stories: if
this answer is that joint, the drone is there, and then the other answers have to be those joints.
An answer only counts if it belongs to the same joint in nearly every likely story.
"""

import math

import torch
from torch import Tensor

from air65.vision.camera import HEIGHT, WIDTH
from air65.vision.detector import SURE, Found

from .slopes import small

STORIES = 8  # how many are followed up, from the likeliest pairs of an answer and a point
SURELY = 0.99  # how sure a pair has to be
# What the detector does, see eyes.py: the share of the points in the picture that it finds,
# how many it makes up in each picture, and the few errors that are far larger, in pixels.
FINDS, MAKES_UP, WILD, WILD_PX = 0.8, 0.47, 0.07, 3.1
# What it says for a pair that the answer is there at all, and not made up.
FOR_IT = math.log(FINDS / (1 - FINDS)) + math.log(WIDTH * HEIGHT / MAKES_UP) - math.log(2 * math.pi)
IN_VIEW = math.log(1 - FINDS)  # and for each point that ought to be seen: it may be missed
BENDS = 0.1  # how far a point may be from having moved in a straight line, for each pixel it moved
EDGE = 2.0  # standard errors: a point expected this far outside the picture may still be in it
NEVER = -1e6


def tell_apart(
    found: Found, spot: Tensor, shared: Tensor, noise: Tensor, usable: Tensor
) -> tuple[Tensor, Tensor]:
    """Which answer (n, k) belongs to which point, and whether any surely does.

    `spot` (n, k, 2) is where the points should be in the picture. `shared` (n, 2 k, 2 k) is the
    covariance of the errors in that: most of it they have in common, as it is the drone that is
    elsewhere. `noise` (n, k) is the squared error that each has for itself, in pixels^2, and
    `usable` (n, k) says which points can be seen at all."""
    n, k = spot.shape[:2]
    answers, near = found.spot.shape[1], usable[:, None]
    shared = shared.view(n, k, 2, k, 2).permute(0, 3, 1, 2, 4)  # that of every point with this one
    own = shared.diagonal(dim1=1, dim2=2).permute(0, 3, 1, 2)
    first = _odds(found, spot[:, None], own[:, None], noise[:, None], near).flatten(1)
    score, pair = first.topk(min(STORIES, first.shape[1]))
    many = score.shape[1]
    rows = torch.arange(n, device=spot.device)[:, None].expand(n, many)
    each = torch.arange(many, device=spot.device).expand(n, many)
    here, spread = spot[:, None].expand(-1, many, -1, -1), own[:, None]
    blur = noise[:, None].expand(-1, many, -1)
    whose = torch.full((n, many, answers), k, device=spot.device)  # the point; k is none

    # Two pairs pin the drone down well enough: a likely one, and what then fits best.
    fits, odds, before = score > NEVER / 2, first, None
    score = score.masked_fill(~fits, 0.0)
    for last in (False, True):
        answer, point = pair // k, pair % k
        with_it = shared[rows, point]  # (n, many, k, 2, 2)
        if before is not None:  # part of it is known already
            with_it = with_it - small(before[0], before[1][rows, each, point][:, :, None].mT)
        its = with_it[rows, each, point] + torch.diag_embed(
            blur[rows, each, point][..., None].expand(-1, -1, 2)
        )
        gain = small(with_it, _inverse(its)[:, :, None]) * fits[..., None, None, None]
        off = found.spot[rows, answer] - here[rows, each, point]
        here = here + small(gain, off[:, :, None, :, None])[..., 0]
        spread, before = spread - small(gain, with_it.mT), (gain, with_it)
        whose = whose.scatter(2, answer[..., None], torch.where(fits, point, k)[..., None])
        blur = noise[:, None] + (BENDS * (here - spot[:, None]).norm(dim=-1)).square()
        odds = _odds(found, here, spread, blur, near)
        gone = (whose[..., None] == torch.arange(k, device=spot.device)).any(2, keepdim=True)
        odds = odds.masked_fill(gone | (whose < k)[..., None], NEVER)
        if not last:
            more, pair = odds.flatten(2).max(-1)
            fits = more > 0
            score = score + more.clamp(min=0)

    # All the others at once: each answer goes to the point it fits best, if that has no better one.
    more, point = odds.max(-1)
    fits = odds.argmax(2).gather(2, point) == torch.arange(answers, device=spot.device)
    fits = fits & (more > 0)
    score, whose = score + (more * fits).sum(-1), torch.where(fits, point, whose)
    # A story also says what else ought to be in the picture. It is less likely if that isn't there.
    told = (whose[..., None] == torch.arange(k, device=spot.device)).any(2)
    score = score + IN_VIEW * (told | _surely_in(here, spread, blur) & near).sum(-1)
    nothing = IN_VIEW * (_surely_in(spot, own, noise) & usable).sum(-1)
    return _agreed(score, nothing, whose, k)


def nearest(
    found: Found, spot: Tensor, usable: Tensor, spread: Tensor, trust_px: float = 5.0
) -> tuple[Tensor, Tensor]:
    """The same by nothing but which is nearest: a point gets the answer nearest to it if no other
    point is nearer to that. `spread` (n, k) is how far off it may be, in pixels, and `trust_px` how
    much further off an answer may be without cause, before it is taken for something else."""
    gap = (found.spot[:, :, None] - spot[:, None]).norm(dim=-1)
    reach = (trust_px + 3 * spread).clamp(max=60.0)
    never = (found.sure <= SURE)[..., None] | ~usable[:, None] | (gap > reach[:, None])
    cost = (gap / reach[:, None]).masked_fill(never, 1e9)
    best, which = cost.min(1)  # for each point
    back = cost.argmin(2).gather(1, which)  # and that answer's own first choice
    return which, (best < 1e8) & (back == torch.arange(spot.shape[1], device=back.device))


def _inverse(a: Tensor) -> Tensor:
    """Of symmetric 2 by 2 matrices."""
    x, y, z = a[..., 0, 0], a[..., 0, 1], a[..., 1, 1]
    turned = torch.stack((z, -y, -y, x), -1).unflatten(-1, (2, 2))
    return turned / (x * z - y * y)[..., None, None]


def _odds(found: Found, here: Tensor, spread: Tensor, blur: Tensor, near: Tensor) -> Tensor:
    """How much speaks for each answer being each point rather than made up, (n, many, answers, k):
    the logarithm of how many times likelier that is, with the points `here` (n, many, k, 2), give
    or take their covariance `spread` and `blur`."""
    x, y, z = spread[..., 0, 0] + blur, spread[..., 0, 1], spread[..., 1, 1] + blur
    size = here.new_tensor([WIDTH, HEIGHT])
    edge = EDGE * torch.stack((x, z), -1).clamp(min=0).sqrt()
    there = ((here > -edge) & (here < size + edge)).all(-1) & near
    across, down = (found.spot[:, None, :, None] - here[:, :, None]).unbind(-1)

    def misfit(x: Tensor, z: Tensor) -> Tensor:
        area = (x * z - y * y).clamp(min=1e-6)
        a, b, c = ((v / area)[:, :, None] for v in (z, y, x))
        far = a * across * across - 2 * b * across * down + c * down * down
        return 0.5 * (far + area.log()[:, :, None])

    wild = misfit(x + WILD_PX**2, z + WILD_PX**2) - math.log(WILD)
    odds = FOR_IT - torch.minimum(misfit(x, z), wild)
    return odds.masked_fill((found.sure <= SURE)[:, None, :, None] | ~there[:, :, None], NEVER)


def _surely_in(here: Tensor, spread: Tensor, blur: Tensor) -> Tensor:
    """Which points (..., k, 2) are in the picture even if they are a standard error off."""
    edge = (spread.diagonal(dim1=-2, dim2=-1) + blur[..., None]).clamp(min=0).sqrt()
    return ((here > edge) & (here < here.new_tensor([WIDTH, HEIGHT]) - edge)).all(-1)


def _agreed(score: Tensor, nothing: Tensor, whose: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """What nearly all the stories (n, many, answers) agree on, each weighed by how likely it is.
    One more, as likely as `nothing`, is that every answer is made up."""
    again = (whose[:, :, None] == whose[:, None]).all(-1).tril(-1).any(-1)  # told already
    score = score.masked_fill(again, NEVER)
    score = torch.cat((score, nothing[:, None]), 1)
    whose = torch.cat((whose, torch.full_like(whose[:, :1], k)), 1)
    likely, best = score.softmax(1), score.argmax(1)
    point = whose[torch.arange(len(whose), device=whose.device), best]
    sure = ((whose == point[:, None]) * likely[..., None]).sum(1) > SURELY
    point = torch.where(sure, point, k)
    answer = torch.arange(point.shape[1], device=point.device).expand_as(point)
    which = point.new_zeros(len(point), k + 1).scatter(1, point, answer)
    return which[:, :k], torch.zeros_like(which, dtype=torch.bool).scatter(1, point, True)[:, :k]
