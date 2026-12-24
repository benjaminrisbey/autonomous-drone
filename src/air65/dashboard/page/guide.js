// The Guide screen: how the learning works, for someone who has not met a neural network. The
// pilot's network with its real sizes, what one update does, what earns points, how a training
// goes from start to end, and the words the other screens use.

import {INK, PANEL, GRN_TEXT, RED_TEXT, SOFT, FAINT, esc, count} from "./draw.js";

const HIGH = 330;  // of the drawing of the network

// The network as blocks: what it is told on the left, its layers of sums in the middle, the
// sticks on the right. A block is as tall as it has numbers, within what can still be read.
function drawing(net) {
  const told = net.inputs, hidden = net.layers.slice(1, -1), sticks = net.outputs;
  const all = told.reduce((sum, t) => sum + t.count, 0), spare = HIGH - 4 * (told.length - 1) - 38 * told.length;
  const widest = Math.max(...hidden), wide = {told: 170, layer: 56, stick: 90};
  const gap = (540 - wide.told - wide.stick - wide.layer * hidden.length) / (hidden.length + 1);
  let boxes = "", funnels = "", y = 0, x = wide.told, from = [0, HIGH];
  for (const t of told) {
    const h = 38 + spare * t.count / all;
    boxes += `<div class="n" style="position:absolute;left:0;top:${y.toFixed(0)}px;width:${wide.told}px;height:${h.toFixed(0)}px;padding:0 10px;display:flex;flex-direction:column;justify-content:center;white-space:nowrap;overflow:hidden"><b style="font-weight:800;font-size:14px;line-height:18px">${esc(t.name)}</b><span style="font-size:13px;line-height:16px">${t.count} numbers</span></div>`;
    y += h + 4;
  }
  const funnel = (x0, a, x1, b) => `<path d="M${x0} ${a[0].toFixed(0)}L${x1} ${b[0].toFixed(0)}V${b[1].toFixed(0)}L${x0} ${a[1].toFixed(0)}Z" fill="${FAINT}"/>`;
  for (const size of hidden) {
    const h = Math.max(60, 300 * size / widest), to = [(HIGH - h) / 2, (HIGH + h) / 2];
    funnels += funnel(x, from, x + gap, to);
    x += gap;
    boxes += `<div style="position:absolute;left:${x.toFixed(0)}px;top:${to[0].toFixed(0)}px;width:${wide.layer}px;height:${h.toFixed(0)}px;background:${INK};color:${PANEL};display:flex;flex-direction:column;align-items:center;justify-content:center"><b style="font-weight:900;font-size:18px;line-height:20px">${size}</b><span style="font-size:13px;line-height:16px">sums</span></div>`;
    x += wide.layer;
    from = to;
  }
  const tall = 44 * sticks.length - 4, top = (HIGH - tall) / 2;
  funnels += funnel(x, from, x + gap, [top, top + tall]);
  sticks.forEach((name, i) => {
    boxes += `<div class="y" style="position:absolute;left:${(x + gap).toFixed(0)}px;top:${(top + 44 * i).toFixed(0)}px;width:${wide.stick}px;height:40px;display:flex;align-items:center;justify-content:center;font-weight:800">${esc(name)}</div>`;
  });
  const over = (text, left, width) => `<div class="k" style="position:absolute;left:${left.toFixed(0)}px;top:0;width:${width.toFixed(0)}px;text-align:center;white-space:nowrap">${text}</div>`;
  const heads = over(`${all} numbers in`, 0, wide.told) + over(`${hidden.length} layers of sums`, wide.told + gap, x - wide.told - gap) + over(`${sticks.length} sticks out`, x + gap, wide.stick);
  return `<div style="position:relative;width:540px;height:${HIGH + 26}px;flex-shrink:0">${heads}<div style="position:absolute;left:0;top:26px;width:540px;height:${HIGH}px"><svg width="540" height="${HIGH}" viewBox="0 0 540 ${HIGH}" style="position:absolute;left:0;top:0">${funnels}</svg>${boxes}</div></div>`;
}

function network(told) {
  const net = told.network;
  if (!net) return `<div class="p" style="width:572px"><div class="h">The pilot's network</div><div class="note" style="margin-top:12px">${told.name ? esc(told.name) + " has no saved pilot that races round pipes, so there is no network to draw. Choose another run under Watching." : "No run has saved a pilot yet."}</div></div>`;
  const rows = net.inputs.map(t => `<div class="row" style="gap:12px;padding:8px 0;border-top:1px solid ${FAINT}"><div style="width:170px;flex-shrink:0"><b style="font-weight:700">${esc(t.name)}</b></div><div style="color:${SOFT}">${esc(t.says)}</div></div>`).join("");
  return `<div class="p" style="width:572px"><div class="h" style="margin-bottom:12px">The pilot's network<span>${told.name ? "as " + esc(told.name) + " saved it" : ""}</span></div>${drawing(net)}
<div class="say" style="margin-top:14px">${esc(net.says)}</div><div class="note" style="margin:10px 0 14px">${esc(net.judge.says)} It has ${count(net.judge.numbers)} numbers of its own and is not needed to fly.</div>
<div class="h" style="margin-bottom:8px">What it is told</div><div class="scroll" data-keep="input">${rows}</div></div>`;
}

function update(told) {
  const steps = told.update.map((s, i) => `<div class="row" style="gap:14px;padding:11px 0;border-top:1px solid ${FAINT}"><div style="width:44px;height:44px;background:${INK};color:${PANEL};font-weight:900;font-size:24px;line-height:28px;display:flex;align-items:center;justify-content:center;flex-shrink:0">${i + 1}</div><div class="col grow"><div class="row" style="gap:10px;align-items:baseline;white-space:nowrap"><b style="font-weight:800;font-size:20px;line-height:24px">${esc(s.name)}</b><b style="font-weight:700">${esc(s.does)}</b></div><div style="color:${SOFT};margin-top:2px">${esc(s.says)}</div></div></div>`).join("");
  return `<div class="p"><div class="h" style="margin-bottom:10px">One update<span>a training does thousands of these</span></div>${steps}</div>`;
}

function earns(told) {
  const colour = points => points.startsWith("+") ? GRN_TEXT : /\d/.test(points) ? RED_TEXT : INK;
  const rows = told.earns.map(e => `<div class="row" style="gap:14px;padding:10px 0;border-top:1px solid ${FAINT}"><div class="mid" style="width:84px;flex-shrink:0;color:${colour(e.points)}">${esc(e.points)}</div><div class="col grow"><b style="font-weight:700">${esc(e.what)}</b><div style="color:${SOFT}">${esc(e.says)}</div></div></div>`).join("");
  return `<div class="p grow"><div class="h" style="margin-bottom:10px">What earns points<span>the reward${told.name ? ", at the prices of " + esc(told.name) : ""}</span></div><div class="scroll" data-keep="prices">${rows}</div></div>`;
}

const stage = s => `<div style="padding:10px 0;border-top:1px solid ${FAINT}"><div class="row" style="margin-bottom:6px"><div class="tag s ${s.look}" style="border-width:${s.look === "w" ? 2 : 0}px">${esc(s.name)}</div></div><div style="color:${SOFT}">${esc(s.says)}</div></div>`;

function stages(told) {
  return `<div class="p"><div class="h" style="margin-bottom:10px">From start to end<span>the word on the banner</span></div>${told.stages.map(stage).join("")}</div>
<div class="p grow"><div class="h" style="margin-bottom:10px">When it does not go to plan</div><div class="scroll" data-keep="otherwise">${told.otherwise.map(stage).join("")}</div></div>`;
}

function words(told) {
  const rows = told.words.map(w => `<div style="padding:9px 0;border-top:1px solid ${FAINT}"><b style="font-weight:700">${esc(w.word)}</b><div style="color:${SOFT}">${esc(w.says)}</div></div>`).join("");
  return `<div class="p grow"><div class="h" style="margin-bottom:10px">Words on these screens</div><div class="scroll" data-keep="words">${rows}</div></div>`;
}

export function guide(model) {
  const told = model.guide;
  if (!told) return `<div class="main"><div class="p grow"><div class="note">Reading…</div></div></div>`;
  return `<div class="main">${network(told)}<div class="col" style="width:458px;gap:12px">${update(told)}${earns(told)}</div><div class="col" style="width:452px;gap:12px">${stages(told)}</div><div class="col grow" style="min-width:0">${words(told)}</div></div>`;
}
