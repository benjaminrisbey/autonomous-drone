// The Guide screen: how the learning works, for someone who has not met a neural network. The
// pilot's network with its real sizes, what one update does, what earns points, how a training
// goes from start to end, and the words the other screens use.

import {answer} from "./answer.js";
import {FAINT, esc, count, flag, sized} from "./draw.js";

const HIGH = 330, HEADS = 26;  // of the drawing of the network, and of the words over it

// The network as blocks, `w` wide: what it is told on the left, its layers of sums in the middle,
// the sticks on the right. A block is as tall as it has numbers, within what can still be read.
function drawing(net, w) {
  const told = net.inputs, hidden = net.layers.slice(1, -1), sticks = net.outputs;
  const all = told.reduce((sum, t) => sum + t.count, 0), spare = HIGH - 4 * (told.length - 1) - 38 * told.length;
  const small = w < 480, widest = Math.max(...hidden);
  const wide = {told: small ? 148 : 170, stick: small ? 66 : 90};
  // On a narrow phone the layers give way, so that the sticks stay in sight.
  wide.layer = small ? Math.min(34, (w - wide.told - wide.stick) / hidden.length - 6) : 56;
  const gap = Math.max(4, (w - wide.told - wide.stick - wide.layer * hidden.length) / (hidden.length + 1));
  const block = (look, x, y, across, high, holds) => `<div class="${look}" style="left:${x.toFixed(0)}px;top:${(HEADS + y).toFixed(0)}px;width:${across.toFixed(0)}px;height:${high.toFixed(0)}px">${holds}</div>`;
  let boxes = "", funnels = "", y = 0, x = wide.told, from = [0, HIGH];
  for (const t of told) {
    const h = 38 + spare * t.count / all;
    boxes += block("told n", 0, y, wide.told, h, `<b class="cut">${esc(t.name)}</b>${t.count} numbers`);
    y += h + 4;
  }
  const funnel = (x0, a, x1, b) => `<path d="M${x0.toFixed(1)} ${a[0].toFixed(0)}L${x1.toFixed(1)} ${b[0].toFixed(0)}V${b[1].toFixed(0)}L${x0.toFixed(1)} ${a[1].toFixed(0)}Z" fill="${FAINT}"/>`;
  for (const size of hidden) {
    const h = Math.max(60, 300 * size / widest), to = [(HIGH - h) / 2, (HIGH + h) / 2];
    funnels += funnel(x, from, x + gap, to);
    x += gap;
    boxes += block("sums", x, to[0], wide.layer, h, `<b>${size}</b>sums`);
    x += wide.layer;
    from = to;
  }
  const tall = 44 * sticks.length - 4, top = (HIGH - tall) / 2;
  funnels += funnel(x, from, x + gap, [top, top + tall]);
  boxes += sticks.map((name, i) => block("stick y", x + gap, top + 44 * i, wide.stick, 40, esc(name))).join("");
  const over = (text, left, across) => `<div class="k" style="left:${left.toFixed(0)}px;top:0;width:${across.toFixed(0)}px">${text}</div>`;
  const heads = over(`${all} numbers in`, 0, wide.told) + over(`${hidden.length} layers${w < 340 ? "" : " of sums"}`, wide.told + gap, x - wide.told - gap) + over(`${sticks.length} sticks out`, x + gap - (small ? 12 : 0), wide.stick + (small ? 12 : 0));
  return `<div class="net${small ? " small" : ""}" style="width:${w}px;height:${HIGH + HEADS}px">${heads}<svg width="${w}" height="${HIGH}" viewBox="0 0 ${w} ${HIGH}" style="left:0;top:${HEADS}px">${funnels}</svg>${boxes}</div>`;
}

function network(told, sizes) {
  const net = told.network;
  if (!net) return `<div class="p network"><div class="h">The pilot's network</div><div class="note">${told.name ? `The network of ${esc(told.name)} cannot be drawn. Either it has saved no pilot that races round pipes, or its pilot is told something that this page does not know yet. Choose another run under Watching.` : "No run has saved a pilot yet."}</div></div>`;
  const rows = net.inputs.map(t => `<div class="fact"><b>${esc(t.name)}</b><div>${esc(t.says)}</div></div>`).join("");
  return `<div class="p network"><div class="h">The pilot's network<span>${told.name ? "as " + esc(told.name) + " saved it" : ""}</span></div><div class="fit" data-fit="network">${drawing(net, sized(sizes, "network", 540, HIGH + HEADS).w)}</div>
<div class="say">${esc(net.says)}</div><div class="note">${esc(net.judge.says)} It has ${count(net.judge.numbers)} numbers of its own and is not needed to fly.</div>
<div class="h">What it is told</div><div class="scroll" data-keep="input">${rows}</div></div>`;
}

function update(told) {
  const steps = told.update.map((s, i) => `<div class="step"><i>${i + 1}</i><div><div><b class="nm">${esc(s.name)}</b><b>${esc(s.does)}</b></div><p>${esc(s.says)}</p></div></div>`).join("");
  return `<div class="p update"><div class="h">One update<span>a training does thousands of these</span></div><div class="steps">${steps}</div></div>`;
}

function earns(told) {
  const look = points => points.startsWith("+") ? " good" : /\d/.test(points) ? " bad" : "";
  const rows = told.earns.map(e => `<div class="fact earn"><div class="mid${look(e.points)}">${esc(e.points)}</div><div><b>${esc(e.what)}</b><p>${esc(e.says)}</p></div></div>`).join("");
  return `<div class="p earns"><div class="h">What earns points<span>the reward${told.name ? ", at the prices of " + esc(told.name) : ""}</span></div><div class="scroll" data-keep="prices">${rows}</div></div>`;
}

const stage = s => `<div class="stage">${flag(s.look, s.name)}<p>${esc(s.says)}</p></div>`;

const stages = told => `<div class="p stages"><div class="h">From start to end<span>the word on the banner</span></div><div class="steps">${told.stages.map(stage).join("")}</div></div>`;

const otherwise = told => `<div class="p otherwise"><div class="h">When it does not go to plan</div><div class="scroll" data-keep="otherwise">${told.otherwise.map(stage).join("")}</div></div>`;

function words(told) {
  const rows = told.words.map(w => `<div class="word"><b>${esc(w.word)}</b><p>${esc(w.says)}</p></div>`).join("");
  return `<div class="p words"><div class="h">Words on these screens</div><div class="scroll" data-keep="words">${rows}</div></div>`;
}

export function guide(model) {
  const told = model.guide;
  if (!told) return `<div class="main guide" id="guide"><div class="p"><div class="note">Reading…</div></div></div>`;
  return `<div class="main guide" id="guide">${network(told, model.sizes)}<div class="col">${update(told)}${earns(told)}</div><div class="col">${stages(told)}${otherwise(told)}</div>${words(told)}</div>`;
}

// The same for somebody new: the network, how it learns, and what for, without the small print.
export function few(model) {
  const told = model.guide, line = answer({says: "How a pilot learns to fly"});
  if (!told) return `${line}<div class="easy" id="lesson"><div class="p"><div class="note">Reading…</div></div></div>`;
  const net = told.network, look = points => points.startsWith("+") ? "good" : /\d/.test(points) ? "bad" : "";
  const pilot = net ? `<div class="fit" data-fit="network">${drawing(net, sized(model.sizes, "network", 540, HIGH + HEADS).w)}</div>` : `<div class="note">No pilot to show yet.</div>`;
  const steps = told.update.map((s, i) => `<li><i>${i + 1}</i><b>${esc(s.name)}</b><span>${esc(s.does)}</span></li>`).join("");
  const prices = told.earns.map(e => `<li><b class="${look(e.points)}">${esc(e.points)}</b><span>${esc(e.what)}</span></li>`).join("");
  return `${line}<div class="easy" id="lesson"><div class="p the-pilot"><div class="h">The pilot</div>${pilot}</div><div class="col"><div class="p learns"><div class="h">How it learns<span>thousands of times over</span></div><ol>${steps}</ol></div><div class="p prices"><div class="h">What earns points</div><ul>${prices}</ul></div></div></div>`;
}
