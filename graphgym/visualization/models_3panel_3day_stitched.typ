// models_3panel_3day_stitched.typ -- frontend for
// export_3panel_3day_stitched.py's JSON payload. 3 stacked panels, one
// model per panel (CVAE / MLP / KNN by default). Each panel plots a
// stitched 96x3-step profile: 3 back-to-back day-segments, each segment
// from its own (household, date) pair -- NOT one continuous real
// timeline, so the x-axis is a stitched step index (0-287) rather than
// real datetimes. The same 3 segments (same households, same dates) are
// reused identically across all 3 panels -- only the model differs.
//
// Because the x-axis is a stitched index and not a real timeline, each
// segment's own calendar date is printed under its mid-segment tick (and
// the two segment boundaries are drawn as faint dividers), so a reader can
// see at a glance that the three day-segments are three separate dates
// rather than three consecutive days.
//
// All narrative text (config, segment rule, per-segment household/date
// labels, legend) is pruned from the figure itself and lives in the
// LaTeX \caption instead (chapters/results.tex) -- this figure is
// embedded via \includegraphics, sized for a single manuscript column,
// matching rmse_histograms_coldstart.typ's page-width/margin convention.
// Only the per-panel model name is kept (as the y-axis label), since a
// reader can't otherwise tell the three stacked panels apart.
//
// Usage: typst compile --input json=data/models_3panel_3day_stitched.json models_3panel_3day_stitched.typ out.pdf
#import "@preview/lilaq:0.6.0" as lq

#let data = json(sys.inputs.at("json", default: "data/models_3panel_3day_stitched_test.json"))

// width: auto (not a fixed column-matching width like
// rmse_histograms_coldstart.typ's) -- that sibling figure is a side-by-side
// grid, where a fixed canvas gives every column a shared centering
// reference. This figure is a plain vertical stack, so there's no such
// reference to preserve, and a fixed width previously clipped MLP/k-NN's
// panels: their y-axis auto-scales to a wider, decimal-bearing tick-label
// range (e.g. "0.4" at x1e4) than CVAE's single-digit one (x1e3), so their
// tick-label gutter is wider and pushed those panels past a canvas sized
// only for CVAE's narrower case. Auto-sizing to the actual widest panel
// eliminates that overflow by construction.
#set page(width: auto, height: auto, margin: (left: 0.3cm, right: 0.5cm, rest: 0.15cm), fill: white)
#set text(font: "New Computer Modern", size: 8pt)
#set par(leading: 0.5em)

// Fixed real-vs-predicted two-color scheme (not per-model identity) --
// each panel is already labeled by model name on its y-axis, so distinct
// per-model colors aren't needed to tell panels apart. Same palette as
// pairplot.typ / rmse_histograms_coldstart.typ, for a consistent look
// across every figure in the document.
#let TRUE_PV_COLOR = rgb("#2a78d6")
#let PRED_PV_COLOR = rgb("#eb6834")

#let x = range(data.panels.at(0).true_pv.len())

#let seg-len = data.at("steps_per_day", default: 96)
#let n-seg = data.segments.len()

// Hides tick text (keeping tick marks/gridlines) on the shared x-axis for
// every panel but the bottom one -- the segmentation is identical across
// all three, so the date labels only need to be read off the bottom panel.
#let no-tick-labels(ticks, ..args) = ticks.map(t => [])

// Bottom-panel x-ticks: same 24-step (quarter-day) positions as the other
// panels' grid, but only the mid-segment tick of each day-segment carries
// text -- its calendar date, taken straight from data.segments. Giving the
// labels explicitly (as (position, label) pairs) rather than letting the
// tick locator format numbers is what replaces the old bare step index.
#let seg-centre(i) = i * seg-len + calc.div-euclid(seg-len, 2)
#let seg-date = data.segments.enumerate().map(((i, s)) => (str(seg-centre(i)), s.date)).to-dict()
#let x-ticks = range(0, n-seg * seg-len + 1, step: 24).map(
  t => (t, if str(t) in seg-date { [#seg-date.at(str(t))] } else { [] }),
)

// Segment boundaries (96, 192, ... -- not 0 or the right edge, which are
// the axis spines already). Drawn faint so they read as a grouping cue for
// the date labels, not as data.
#let seg-bounds = range(1, n-seg).map(i => i * seg-len)

// Matches the manuscript's $k$-NN styling convention (italic k, hyphen) --
// the raw JSON model name is the plain string "KNN".
#let display-name(model) = if model == "KNN" { [_k_-NN] } else if model == "Sundael" { [SunDael] } else { [#model] }

#let panel(p, show-x: false) = lq.diagram(
  // No xlabel: the dated ticks below already say what the axis is, and the
  // stitching (3 separate household-days, 15-min steps) is spelled out in
  // the LaTeX \caption.
  xlabel: none,
  ylabel: display-name(p.model),
  width: 7.0cm,
  height: 2.5cm,
  legend: none,
  // Fixed, shared across all three panels (rather than each auto-scaling to
  // its own data range) so the panels are directly comparable at a glance,
  // and so tick-label width/format is identical across panels.
  ylim: (-100, 4100),
  // Major grid every 24 steps == quarter day at 15-min cadence (96
  // steps/day / 4); also lands exactly on each 96-step segment boundary.
  // subticks: none suppresses lilaq's default minor ticks between majors.
  xaxis: if show-x { (ticks: x-ticks, subticks: none) } else { (tick-distance: 24, subticks: none, format-ticks: no-tick-labels) },
  // Draw order matters here: uncertainty band on the bottom, then Real,
  // then the predicted median on top -- so the (semi-transparent but
  // still layered) band never sits on top of and visually obscures the
  // true PV line, and the model's own prediction is always the topmost,
  // most legible series.
  lq.vlines(
    ..seg-bounds,
    stroke: (paint: luma(60%), thickness: 0.4pt, dash: "dashed"),
  ),
  lq.fill-between(
    x, p.pv_qlo, y2: p.pv_qhi,
    fill: PRED_PV_COLOR.lighten(60%), stroke: none,
    step: end,
  ),
  lq.plot(
    x, p.true_pv, stroke: (paint: TRUE_PV_COLOR, thickness: 1pt),
    mark: none, step: end,
  ),
  lq.plot(
    x, p.pv_q50, stroke: (paint: PRED_PV_COLOR, thickness: 1pt),
    mark: none, step: end,
  ),
)

#align(center, stack(
  spacing: 0.3em,
  ..data.panels.enumerate().map(((i, p)) => panel(p, show-x: i == data.panels.len() - 1))
))
