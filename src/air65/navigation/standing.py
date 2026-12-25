"""Where a drone stands before it takes off, from its first pictures.

It was put down somewhere near where it was told, and turned a little: by a few centimetres and
degrees, or by much more. Even a little is enough to take one joint of the pipes for its neighbour,
and the filter then goes on believing that. Standing still there is time to look for the one place
on the whole floor where everything it sees is where it should be.

A level camera on the floor sees how high above it a thing appears, so for a thing of known height
it knows how far away that is. Two things in the picture then make a place: that is worked out for
pairs of them and all that they could be, the likeliest places are compared with the whole picture,
and the best of those are searched finely. If two places far apart fit about as well, it stands near
where it was told, if that is one of them, or else it can't know.
"""

import math

import torch
from torch import Tensor

from air65.physics import quat
from air65.vision.camera import Lens
from air65.vision.detector import SURE, Found

# m and degrees each way: round a place, then finer.
SEARCHES = ((0.16, 9.0), (0.045, 2.5), (0.012, 0.7))
TRIES = 7  # along each of north, east and heading
# How unlikely a picture is from a place, as minus the logarithm of its probability.
OFF_PX = 2.0  # typical error of where a thing is, by its place on the plan and the camera's angle
STRANGE = 4.5  # for a thing in the picture that belongs to nothing
HIDDEN = 1.7  # for a thing that should be in it and isn't: behind a pipe, or missed
BY_HAND_M, BY_HAND_DEG = 0.08, 5.0  # and typical errors of a hand that puts it on its mark
PICTURES = 12  # that are put together: it stands still, so what is real is in most of them
SAME_PX, OFTEN = 4.0, 0.34  # at the same spot, in at least this share of them
SEEN, MOST = 32, 16  # things in one of them, and in them together

PAIRS = 10  # of things in the picture
LIKELY = 384  # places that are compared with the whole picture
RISES = 0.08  # the least slope, up or down, at which a thing still tells how far away it is
RIVALS = 6  # places that are searched finely, the told one among them
APART_M, APART_DEG = 0.3, 15.0  # nearer places are the same one
CLEAR = 5.5  # by how much the others must be less likely
AS_TOLD = 5.0  # but by the mark is right if it is no less likely than this
NEEDS = 4  # things in the picture, to be sure of any other place
FITS, FITS_BY_MARK = 2.2, 2.5  # for each thing: what fits worse than this is no place at all
LOW_M = 0.1  # a camera on the floor doesn't see things that lie on it
OUTSIDE_M = 2.0  # how far beyond the pipes it may stand
AT_ONCE = 128  # drones


@torch.no_grad()
def put_together(spots: Tensor, sure: Tensor) -> Found:
    """One picture out of several (n, PICTURES, seen, 2) of the same view. What only a few show is
    left out, and what most show is where they show it on average."""
    n, pictures = spots.shape[:2]
    if n > AT_ONCE:  # each takes some megabytes
        parts = zip(spots.split(AT_ONCE), sure.split(AT_ONCE), strict=True)
        some = [put_together(*part) for part in parts]
        spot, often = (torch.cat([getattr(x, name) for x in some]) for name in ("spot", "sure"))
        return Found(spot, spot, often)
    real = (sure > SURE).flatten(1)
    which = torch.arange(pictures, device=spots.device).repeat_interleave(spots.shape[2])
    at = spots.flatten(1, 2)
    near = (at[:, :, None] - at[:, None]).norm(dim=-1) < SAME_PX
    near = near & real[:, None] & real[:, :, None]
    one_hot = torch.nn.functional.one_hot(which, pictures).to(at)
    rows, found = torch.arange(n, device=at.device), []
    for _ in range(MOST):
        shows = ((near.to(at) @ one_hot) > 0).sum(-1)  # in how many pictures, round each spot
        most, centre = shows.max(1)
        mine = near[rows, centre].to(at)
        middle = (at * mine[..., None]).sum(1) / mine.sum(-1, keepdim=True).clamp(min=1)
        found.append((middle, (most >= OFTEN * pictures).to(at)))
        gone = (at - at[rows, centre][:, None]).norm(dim=-1) < 1.5 * SAME_PX
        near = near & ~gone[:, None] & ~gone[:, :, None]
    middles, often = (torch.stack(part, 1) for part in zip(*found, strict=True))
    return Found(middles, middles, often)


@torch.no_grad()
def find_place(
    found: Found, marks: Tensor, lens: Lens, position: Tensor, attitude: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """The position and attitude that fit the picture best for each of n drones that stand level,
    and whether no other place does. `marks` (n, k, 3) are the things it can see; `position` and
    `attitude` are where it was told that it stands."""
    parts = [
        _find(
            Found(found.spot[some], found.middle[some], found.sure[some]),
            marks[some],
            lens_of(lens, some, len(marks)),
            position[some],
            attitude[some],
        )
        for some in torch.arange(len(marks), device=marks.device).split(AT_ONCE)
    ]
    place, way, clear = (torch.cat(part) for part in zip(*parts, strict=True))
    return place, way, clear


def lens_of(lens: Lens, some: Tensor, n: int) -> Lens:
    """The lens of some of n drones, which have one each or share one."""
    one = all(not isinstance(v, Tensor) or v.numel() == 1 for v in vars(lens).values())
    return lens if one or n == len(some) else lens.pick(some)


def _find(
    found: Found, marks: Tensor, lens: Lens, position: Tensor, attitude: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    n, rows = len(position), torch.arange(len(position), device=position.device)
    lies = marks[..., 2] > position[:, 2:] - LOW_M
    marks = marks.masked_fill(lies[..., None], math.nan)
    places, headings = _likely(found, marks, lens, position)
    fit = _cost(found, marks, lens, places, headings)
    chosen = [(position, _heading(attitude))]
    for _ in range(RIVALS - 1):
        for place, heading in chosen[1:]:
            fit = fit.masked_fill(_same(places, headings, place, heading), math.inf)
        best = fit.argmin(1)
        chosen.append((places[rows, best], headings[rows, best]))

    ends = [_finely(found, marks, lens, *one, by_hand=i == 0) for i, one in enumerate(chosen)]
    spots, ways, costs = (torch.stack(part, 1) for part in zip(*ends, strict=True))
    costs = costs.masked_fill(~costs.isfinite(), math.inf)
    lowest, best = costs.min(1)
    good = costs < lowest[:, None] + CLEAR
    # Near where it was told is where it stands, if that fits about as well as anywhere.
    told = costs[:, 0] < lowest + AS_TOLD
    best = torch.where(told, 0, best)
    spot, way = spots[rows, best], ways[rows, best]
    others = good & ~_same(spots, ways, spot, way)
    seen = (found.sure > SURE).sum(-1)
    fits = torch.where(told, FITS_BY_MARK, FITS)
    clear = (costs[rows, best] < fits * seen) & (told | (~others.any(1) & (seen >= NEEDS)))
    place = torch.where(clear[:, None], spot, position)
    half = way / 2
    zero = torch.zeros_like(half)
    turned = torch.stack((half.cos(), zero, zero, half.sin()), -1)
    return place, torch.where(clear[:, None], turned.view(n, 4), attitude), clear


def _heading(attitude: Tensor) -> Tensor:
    ahead = quat.rotate(attitude, attitude.new_tensor([1.0, 0.0, 0.0]).expand(len(attitude), 3))
    return torch.atan2(ahead[:, 1], ahead[:, 0])


def _same(places: Tensor, headings: Tensor, place: Tensor, heading: Tensor) -> Tensor:
    """Which of the places (n, c, 3) are about the one place (n, 3)."""
    turned = torch.remainder(headings - heading[:, None] + math.pi, 2 * math.pi) - math.pi
    near = (places - place[:, None]).norm(dim=-1) < APART_M
    return near & (turned.abs() < math.radians(APART_DEG))


def _likely(found: Found, marks: Tensor, lens: Lens, position: Tensor) -> tuple[Tensor, Tensor]:
    """Places (n, LIKELY, 3) and headings from which pairs of things could look like that."""
    up = lens.rays(found.spot)  # (n, seen, 3), forward, right and down
    flat = up[..., :2].norm(dim=-1).clamp(min=1e-6)
    slope = up[..., 2] / flat
    # The steeper they are, the better they tell how far away they are.
    use = slope.abs().masked_fill((found.sure <= SURE) | (slope.abs() < RISES), -1.0)
    steep, order = use.topk(min(5, use.shape[1]), dim=1)
    pairs = torch.combinations(torch.arange(order.shape[1], device=marks.device))[:PAIRS]
    first, second = pairs.unbind(-1)
    drop = marks[..., 2] - position[:, 2:]  # (n, k), how far below the camera each thing is

    def away(which: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Where a thing in the picture is from the drone if it is each of the marks (n, p, k, 2),
        and how far away that is: less than nothing if it can't be."""
        at = order[:, which]
        far = drop[:, None] / slope.gather(1, at)[..., None]
        way = (up[..., :2] / flat[..., None]).gather(1, at[..., None].expand(-1, -1, 2))
        return far[..., None] * way[:, :, None], far, steep[:, which] > 0

    (one, far_one, one_used), (two, far_two, two_used) = away(first), away(second)
    seen = two[:, :, None] - one[:, :, :, None]  # (n, p, a, b, 2), from the one to the other
    there = (marks[:, None, :, :2] - marks[:, :, None, :2])[:, None]  # (n, 1, a, b, 2)
    longer, long = seen.norm(dim=-1), there.norm(dim=-1).expand(-1, len(first), -1, -1)
    off = (longer - long).abs() / (0.1 + long)
    wrong = (far_one <= 0)[:, :, :, None] | (far_two <= 0)[:, :, None] | (long < 0.05)
    wrong = wrong | ~(one_used & two_used)[:, :, None, None] | ~off.isfinite()
    off = off.masked_fill(wrong, math.inf)
    turn = torch.atan2(there[..., 1], there[..., 0]) - torch.atan2(seen[..., 1], seen[..., 0])
    c, s = turn.cos(), turn.sin()
    ahead, right = one[:, :, :, None].unbind(-1)
    out = torch.stack((c * ahead - s * right, s * ahead + c * right), -1)
    at = marks[:, None, :, None, :2] - out
    finite = marks[..., :2].nan_to_num(0.0, 0.0, 0.0)
    low, high = finite.amin(1) - OUTSIDE_M, finite.amax(1) + OUTSIDE_M
    away_from_it = (at < low[:, None, None, None]) | (at > high[:, None, None, None])
    off = off.masked_fill(away_from_it.any(-1), math.inf).flatten(1)
    best = off.topk(min(LIKELY, off.shape[1]), dim=1, largest=False)
    spots = at.flatten(1, 3).gather(1, best.indices[..., None].expand(-1, -1, 2))
    height = position[:, None, 2:].expand(-1, spots.shape[1], -1)
    places = torch.cat((spots, height), -1)
    usable = best.values.isfinite()
    places = torch.where(usable[..., None], places, position[:, None])
    return places, turn.flatten(1).gather(1, best.indices).nan_to_num(0.0)


def _cost(found: Found, marks: Tensor, lens: Lens, places: Tensor, headings: Tensor) -> Tensor:
    """How unlikely (n, c) the picture is from each of these places."""
    n, c = places.shape[:2]
    real = (found.sure > SURE).to(places)
    half = headings / 2
    zero = torch.zeros_like(half)
    ways = torch.stack((half.cos(), zero, zero, half.sin()), -1)
    there = marks[:, None] - places[:, :, None]
    body = quat.rotate_inverse(ways[:, :, None].expand(-1, -1, marks.shape[1], -1), there)
    if any(isinstance(v, Tensor) and v.numel() > 1 for v in vars(lens).values()):
        lens = lens.pick(torch.arange(n, device=places.device).repeat_interleave(c))
    spots, inside = lens.pixels(body.flatten(0, 1))
    inside = (inside & spots.isfinite().all(-1)).view(n, c, -1)
    spots = spots.view(n, c, -1, 2).masked_fill(~inside[..., None], 1e4)
    off = (found.spot[:, None, :, None] - spots[:, :, None]).norm(dim=-1)  # (n, c, seen, k)
    strange = (off.amin(-1).square() / (2 * OFF_PX**2)).clamp(max=STRANGE)
    off = off.masked_fill(real[:, None, :, None] == 0, math.inf)
    hidden = (off.amin(2).square() / (2 * OFF_PX**2)).clamp(max=HIDDEN) * inside
    return (strange * real[:, None]).sum(-1) + hidden.sum(-1)


def _finely(
    found: Found, marks: Tensor, lens: Lens, place: Tensor, heading: Tensor, by_hand: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """The place, heading and cost that fit best near this one."""
    tries = torch.linspace(-1, 1, TRIES).to(place)
    grid = torch.cartesian_prod(tries, tries, tries)  # (c, 3)
    began, facing, rows = place, heading, torch.arange(len(place), device=place.device)
    cost = torch.zeros_like(heading)
    for metres, degrees in SEARCHES:
        shift = torch.cat((grid[:, :2] * metres, torch.zeros_like(grid[:, :1])), -1)
        places = place[:, None] + shift
        ways = heading[:, None] + math.radians(degrees) * grid[:, 2]
        costs = _cost(found, marks, lens, places, ways)
        if by_hand:
            off = (places - began[:, None]).norm(dim=-1) / BY_HAND_M
            turned = (ways - facing[:, None]) / math.radians(BY_HAND_DEG)
            costs = costs + (off.square() + turned.square()) / 2
        cost, best = costs.min(1)
        place, heading = places[rows, best], ways[rows, best]
    return place, heading, cost
