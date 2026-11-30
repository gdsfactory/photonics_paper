// Layout of "code | result" figures.
//
// MyST renders every `side-by-side` directive (see util/side_by_side.mjs) as
//
//   subpar.grid(figure(card(<code>)), <label-code>,
//               figure(<output>),     <label-output>, columns: 2, ...)
//
// This module is imported *as* `subpar` after MyST's own imports, so it
// intercepts these calls. A figure consisting of one code panel and one output
// panel is laid out in one of three ways:
//
//   side by side  The code panel takes its natural width (code is never
//                 wrapped), the output panel fills the remaining text width and
//                 both panels have the same height. Images are scaled to the
//                 largest size that fits their panel.
//   beside        If an image is so wide that, next to the code, it would fill
//                 less than `min-fill` of the panel height, the caption is moved
//                 into the output column, below the image, so that the column
//                 is used instead of being left mostly empty.
//   stacked       If the image would then still be tiny (less than `min-beside`
//                 of the code height), code and result are stacked, both spanning
//                 the text width, so that very wide layouts remain legible.
//
// The panels are marked "a" and "b" by small badges in their top-left corners
// (the figure captions refer to them as (a) and (b)). The figure floats to the
// top or bottom of a page. Every other call is forwarded to the real
// `subpar.grid` unchanged.

#import "@preview/subpar:0.2.2" as _subpar

#let code-fill = luma(246)
#let panel-stroke = 0.6pt + luma(215)
#let panel-radius = 3pt
#let panel-inset = 6pt
#let gutter = 8pt
#let max-stretch = 1.2
#let min-height = 4cm  // short code next to a tall image may stretch to this
#let min-fill = 0.65
#let min-beside = 0.25
#let max-stacked-height = 5.5cm

// Code blocks carry their own background (see the show rule in template.typ),
// except when they show the text output of a cell. A little extra space at the
// top keeps the first line clear of the panel badge.
#let _in-output = state("sbs-in-output", false)
#let code-block(it) = context {
  let fill = if _in-output.get() { none } else { code-fill }
  block(fill: fill, radius: panel-radius, inset: (x: panel-inset, top: panel-inset + 3pt, bottom: panel-inset), it)
}
#let _as-output(body) = { _in-output.update(true); body; _in-output.update(false) }

#let _badge(letter) = place(top + left, dx: -3.5pt, dy: -3.5pt, box(
  fill: white, stroke: 0.6pt + luma(150), radius: 2pt, inset: (x: 2.6pt, y: 1.8pt),
  text(size: 7pt, weight: "bold", font: "Noto Sans", fill: luma(60), letter),
))

#let _is-figure(x) = type(x) == content and x.func() == figure
#let _is-image(x) = type(x) == content and x.func() == image

#let _strip(body) = {
  // Unwrap sequences that MyST puts around figure bodies.
  if type(body) != content { return body }
  if body.has("children") {
    let kids = body.children.filter(k => not (k.func() in (parbreak, linebreak) or repr(k.func()) == "space"))
    if kids.len() == 1 { return _strip(kids.first()) }
  }
  body
}

#let _panel(body, width, height, letter: none, ..style) = block(
  width: width, height: height, radius: panel-radius, breakable: false, ..style,
  { body; if letter != none { _badge(letter) } },  // badge last: drawn on top
)

#let _grid(code, out, columns, args) = _subpar.grid(
  figure(code, caption: []), args.labels.at(0),
  figure(out, caption: []), args.labels.at(1),
  columns: columns,
  gutter: gutter,
  align: top,
  show-sub-caption: (num, it) => none,
  ..args.named,
)

// The caption of the figure being typeset, placed by hand (beside mode).
#let _manual-caption(args) = context {
  let n = counter(figure.where(kind: args.named.at("kind", default: image))).get().first()
  set par(justify: false)
  set align(left)
  [#args.named.at("supplement", default: [Figure]) #n: #args.named.at("caption", default: [])]
}

#let _sbs(code, output, args) = layout(size => {
  let total = size.width
  let natural = measure(code)
  let code-w = natural.width
  let code-h = natural.height
  let out-w = total - code-w - gutter
  let inner-w = out-w - 2 * panel-inset

  if _is-image(output) {
    let nat = measure(image(output.source))
    let aspect = nat.width / nat.height
    let img-h = inner-w / aspect + 2 * panel-inset

    if img-h < min-beside * code-h {
      // Stacked: code on top, wide result below, both spanning the text width.
      let h = calc.min((total - 2 * panel-inset) / aspect, max-stacked-height)
      let code-panel = _panel(align(left, code), total, auto, letter: "a", fill: code-fill)
      let out-panel = _panel(image(output.source, height: h), auto, auto, letter: "b",
        stroke: panel-stroke, inset: panel-inset)
      return _grid(code-panel, align(center, out-panel), (total,), args)
    }

    if img-h < min-fill * code-h {
      // Beside: the caption fills the output column below the image.
      let named = args.named
      let _ = named.remove("caption", default: none)
      let out-col = {
        _panel(align(center + horizon, image(output.source, width: inner-w)), out-w, img-h,
          letter: "b", stroke: panel-stroke, inset: panel-inset)
        v(0.8em)
        _manual-caption(args)
      }
      return _grid(_panel(code, code-w, code-h, letter: "a", fill: code-fill), out-col,
        (code-w, out-w), (labels: args.labels, named: (..named, caption: none)))
    }

    let height = calc.max(code-h, calc.min(img-h, calc.max(max-stretch * code-h, min-height)))
    let w = calc.min(inner-w, (height - 2 * panel-inset) * aspect)
    let out-panel = _panel(align(center + horizon, image(output.source, width: w)), out-w, height,
      letter: "b", stroke: panel-stroke, inset: panel-inset)
    return _grid(_panel(code, code-w, height, letter: "a", fill: code-fill), out-panel,
      (code-w, out-w), args)
  }

  // Text output (e.g. a printed table): show it like a terminal next to the
  // code (top-aligned, natural height), or below it if it is too wide.
  let out = _as-output(output)
  if measure(out).width > out-w {
    let code-panel = _panel(align(left, code), total, auto, letter: "a", fill: code-fill)
    let out-panel = _panel(align(left, out), total, auto, letter: "b", stroke: panel-stroke)
    return _grid(code-panel, out-panel, (total,), args)
  }
  let out-panel = _panel(align(left + top, out), out-w, auto, letter: "b", stroke: panel-stroke)
  _grid(_panel(code, code-w, code-h, letter: "a", fill: code-fill), out-panel, (code-w, out-w), args)
})

#let grid(..args) = {
  let pos = args.pos()
  let figs = pos.filter(_is-figure)
  let labels = pos.filter(x => type(x) == label)
  if figs.len() == 2 and labels.len() == 2 {
    let code = _strip(figs.at(0).body)
    if type(code) == content and code.func() == block { code = _strip(code.body) }
    let output = _strip(figs.at(1).body)
    if not _is-image(code) {
      let named = args.named()
      let _ = named.remove("columns", default: none)
      // Float the figure (to the top or bottom of a page) so that text can
      // flow around it instead of leaving half-empty pages.
      return place(auto, float: true, clearance: 1.5em,
        _sbs(code, output, (labels: labels, named: named)))
    }
  }
  _subpar.grid(..args)
}
