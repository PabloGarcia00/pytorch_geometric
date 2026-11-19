// Per-model RMSE across an ordinal "going real-time" axis -- the offline
// 15-min operating point used throughout the rest of the paper, down to
// 1-min streaming with and without continual fine-tuning.
//   0. 15-min  -- offline grid-sweep evaluation, clean operating point
//                 (dual-read, weather off, physics mask/loss off, native
//                 resolution, full span -- same base-mask as pairplot.typ).
//   1. 5-min   -- real-time streaming harness, frozen weights (condition
//                 "control_5min_frozen").
//   2. 1-min   -- same harness at 1-min resolution, frozen weights
//                 ("mixed_1min_frozen").
//   3. 1-min fine-tuned -- same, with continual fine-tuning enabled
//                 ("mixed_1min_finetuned").
// Stats (household-bootstrap median + 95% CI, not mean +/- 1.96*SEM-across-
// seeds) are precomputed by real_time_stats.py into real_time_rmse_stats.csv
// -- lilaq has no RNG, so the bootstrap itself can't run in Typst; this file
// only reads the result. Models are fixed to cvae/knn/lstm (not a "top-3 by
// mean" ranking over all 7): the refreshed per-household real-time sweep
// data only exists for these 3 architectures at all (see
// condition_tests_condensed_export/README.md), so there's no other
// candidate to ratio against. k-NN has no fine-tuning mechanism, so its row
// simply stops before point 3 (same "left blank" convention as
// pairplot.typ's cold-start panel).
#import "@preview/lilaq:0.5.0" as lq

// Single panel now (the compute-cost panel B moved out to a LaTeX table,
// table_compute_time.tex -- see chapters/results.tex).
//
// The page width is *pinned* to 8.4cm (= 238.1pt), not left at `auto`, so the
// exported canvas already measures the IEEEtran column it is included into
// (\columnwidth = 252.0pt, chapters/results.tex) and LaTeX scales it ~1:1
// (1.058x). Do not revert this to `width: auto`: with a 5cm diagram that
// exported a 184.8pt canvas, which \includegraphics[width=\columnwidth] then
// magnified 1.364x -- rendering this figure's 8pt text at ~10.9pt on the page
// while every sibling figure's 8pt text rendered at ~8.5pt. The font size here
// was never the problem; the canvas size was. Same 8.4cm convention as
// sundael_industry_baseline.typ and timeline_coverage.typ (8.05cm in
// rmse_histograms_coldstart.typ).
#set page(width: 8.4cm, height: auto, margin: (left: 0.3cm, right: 0.3cm, rest: 0.15cm), fill: white)
#set text(font: "New Computer Modern", size: 8pt)

#let raw-stats = csv("real_time_rmse_stats.csv", row-type: dictionary)

#let MODELS = (
  ("cvae", "CVAE"),
  ("knn", "k-NN"),
  ("lstm", "BiLSTM"),
)

// One color/marker per model. Order here is positional -- it must track
// MODELS above (cvae, knn, lstm), since series/legend/marker lookups are all
// by that index.
#let COLORS = (
  rgb("#eccd61").darken(10%), // CVAE: yellow (darkened from #e6d80e)
  rgb("#b88fd5").darken(10%), // k-NN: purple
  rgb("#7fa3c2").darken(10%), // BiLSTM: blue
)

// CVAE's yellow is darkened rather than used at full brightness: at
// #e6d80e it contrasts only 1.48:1 against the white plot ground, against
// 3.95:1 for the purple and 5.64:1 for the blue, so it read markedly
// fainter than the two series it is meant to beat. #9c8f09 brings it to
// 3.31:1 -- past the 3:1 WCAG threshold for non-text graphics and roughly
// level with the other two, so no series dominates by weight alone.
//
// All three marks are filled shapes (diamond/square/triangle); a stroked
// "x" put the least ink on the page for the lightest-coloured series.
#let MARKS = ("d", "s", "v")

// idx is each model's slot in MODELS/COLORS/MARKS (fixed, no pruning needed
// -- all 3 rows are kept since real_time_rmse_stats.csv only contains
// these 3 architectures to begin with).
#let top-series = MODELS.enumerate().map(((idx, m)) => {
  let (key, display) = m
  let pts = raw-stats
    .filter(r => r.key == key)
    .sorted(key: r => int(r.point))
  (
    idx: idx,
    key: key,
    display: display,
    x: pts.map(r => int(r.point)),
    y: pts.map(r => float(r.median)),
    err-m: pts.map(r => float(r.median) - float(r.ci_low)),
    err-p: pts.map(r => float(r.ci_high) - float(r.median)),
  )
})

// Hand-built legend instead of lilaq's auto one: the auto legend's swatch
// size and padding scale off the page's 8pt body text, which read oversized
// inside a 6.8cm-wide panel. This one is set in its own smaller text context
// (7pt) so both the swatches and the labels shrink together -- 7pt, not the
// old 6pt, because the figure is no longer magnified 1.364x by LaTeX (see the
// page-width note above): at 1:1 a 6pt legend would render at ~6.3pt instead
// of the ~8.2pt it used to, i.e. the fix would have shrunk it rather than
// leaving it alone. 7pt lands at ~7.4pt, still subordinate to the 8.5pt ticks.
#let legend-small = text(size: 7pt, box(
  stroke: 0.5pt + gray,
  radius: 1.4pt,
  inset: 3pt,
  fill: white.transparentize(20%),
  stack(
    dir: ttb,
    spacing: 3pt,
    ..top-series.map(s => stack(
      dir: ltr,
      spacing: 3pt,
      box(width: 1.5em, height: 0.6em, fill: COLORS.at(s.idx).transparentize(25%), stroke: COLORS.at(s.idx).darken(10%) + 0.4pt),
      [#s.display],
    )),
  ),
))

// Each series is its own object, so with a tied z-index (lilaq's default)
// a later series' line/error bar draws over an earlier series' marker --
// e.g. ST-GNN's bar could cut across an MLR dot beneath it. A second,
// marker-only pass at a higher z-index redraws every marker on top of
// every line/error bar in the diagram, regardless of series order. The
// legend stays correct since it re-renders whichever plot object carries
// `label` (the line+marker one below), not this overlay.
#let plots = top-series.map(s => lq.plot(
  s.x, s.y,
  yerr: (p: s.err-p, m: s.err-m),
  label: [#s.display],
  color: COLORS.at(s.idx),
  mark: MARKS.at(s.idx),
  mark-size: 3.8pt,
  stroke: (paint: black, thickness: 0.9pt, dash: "dotted"),
)) + top-series.map(s => lq.plot(
  s.x, s.y,
  stroke: none,
  color: COLORS.at(s.idx),
  mark: MARKS.at(s.idx),
  mark-size: 3.8pt,
  z-index: 3,
))

// Thinner than the series' own 0.9pt line stroke -- error bars would
// otherwise inherit that thickness (lilaq merges a plot's line stroke into
// its error bars by default), making the brackets look heavier than the
// dotted lines they sit on.
//
// Stroke/mark weights here (0.9pt lines, 3.8pt marks, 0.45pt brackets) are all
// sized up from their pre-8.4cm values (0.7 / 3 / 0.35) to hold the *rendered*
// ink weight constant now that LaTeX no longer magnifies this figure 1.364x.
#show: lq.set-errorbar(stroke: 0.45pt + black)

// Explicit y-domain (8%-padded around the top-3 series' values +/- their
// error bars, so brackets aren't clipped) and step-200 ticks, matching
// generate_ridge.py's ridge panels instead of lilaq's auto tick choice
// (which picks a step from the axis's own range and would drift from the
// ridge figure's step as soon as pruning changes that range).
#let all-y-bounds = top-series.map(s => s.x.enumerate().map(((i, _)) => (
  s.y.at(i) - s.err-m.at(i), s.y.at(i) + s.err-p.at(i),
))).flatten().flatten()
#let y-lo-raw = calc.min(..all-y-bounds)
#let y-hi-raw = calc.max(..all-y-bounds)
#let y-pad = (y-hi-raw - y-lo-raw) * 0.08
#let y-lo = y-lo-raw - y-pad
#let y-hi = y-hi-raw + y-pad

// 50W (not the old 100W/200W): finer gridlines across the bootstrap-median
// series' tighter band.
#let RMSE-GRID-STEP = 50
#let step-ticks(lo, hi, step) = {
  let first = int(calc.ceil(lo / step)) * step
  let last = int(calc.floor(hi / step)) * step
  range(first, last + step, step: step).map(v => (v, str(v)))
}

#let panel-a = lq.diagram(
    width: 6.8cm,
    height: 3.4cm,
    xlabel: [Resolution],
    ylabel: [RMSE (W)],
    xlim: (-0.4, 3.4),
    ylim: (y-lo, y-hi),
    xaxis: (
      ticks: (
        (0, [15-min]),
        (1, [5-min]),
        (2, [1-min]),
        (3, [1-min \ fine-tuned]),
      ),
      subticks: none,
    ),
    yaxis: (ticks: step-ticks(y-lo, y-hi, RMSE-GRID-STEP), subticks: none),
    // Legend lives in this panel's top-left corner -- the one region none
    // of the three series' points or error bars reach (all three stay
    // under the 15-min/5-min error-bar ceiling at this corner's x-range).
    // Placed via lq.place (data-area coordinates) rather than a manually
    // sized box: a box constrained to the diagram's own `width:` clips or
    // overlaps the y-axis label/tick text, which lilaq reserves *outside*
    // that nominal width.
    legend: none,
    ..plots,
    lq.place(2%, 5%, align: left + top, legend-small),
)

// Panel B (full-24h compute cost) moved out to table_compute_time.tex --
// same top-3 models, same time_axis_latency.csv source, generated by
// condition_test_tables.py instead of plotted here. k-NN's timing is
// noisier/less predictable than the other models', since its lookup is a
// cache scan rather than a fixed-cost forward pass -- not something fixable
// on our end, just worth flagging if its number looks disproportionate next
// to the others (see chapters/results.tex, Computational Scalability).

// No outer #figure/caption here: this is embedded via \includegraphics into
// the LaTeX manuscript (chapters/results.tex), which supplies its own
// \caption/\label -- matches pairplot.typ / rmse_histograms_coldstart.typ's
// convention (an outer caption here would duplicate it in the PDF).
#align(center, panel-a)
