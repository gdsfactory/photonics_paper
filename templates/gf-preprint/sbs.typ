// Layout of "code | result" figures and code listings.
//
// MyST renders every `side-by-side` directive (see util/side_by_side.mjs) as
//
//   subpar.grid(figure(card(<code>)), <label-code>,
//               figure(<output>),     <label-output>, columns: 2, ...)
//
// This module is imported *as* `subpar` after MyST's own imports, so it
// intercepts these calls. A figure with one code panel (a) and one output
// panel (b) is laid out as follows:
//
//   caption in    Code on the left at its natural width (never wrapped), the
//   the column    output fills the remaining width. If the caption fits below
//                 the shorter column without extending beyond the taller one,
//                 the caption is placed there (an image may shrink a little).
//                 Portrait images are at most as tall as the code.
//   equal         Otherwise both columns get the same height and the caption
//                 spans the full width below the figure.
//   stacked       Images marked "wide" (and, as a safety net, extremely flat
//                 layouts) are placed below the code, both spanning the text
//                 width.
//
// A cell with several image outputs stacks them in the output column as
// panels b, c, ...
//
// Images carry metadata written by gf_photonics_paper (a PNG text chunk
// "gfmeta"): the kind of image ("layout" panels get a frame, "plot" panels do
// not) and the positions of ports and scale bar, which are typeset here at a
// fixed size so that annotations read the same in every figure.
//
// The panels are marked "a", "b", ... by badges centred on their top-left
// corner. Figures float to the top or bottom of a page, unless `no-float()`
// was called (e.g. in an appendix). All other subpar.grid calls are forwarded
// unchanged.

#import "@preview/subpar:0.2.2" as _subpar

#let code-fill = luma(246)
#let panel-stroke = 0.6pt + luma(215)
#let panel-radius = 3pt
#let panel-inset = 6pt
#let gutter = 8pt
#let caption-gap = 4.5pt
#let equal-tolerance = 0.15  // heights within 15 % count as equal
#let min-beside = 0.15       // below this image/code height ratio: stack
#let max-shrink = 0.75       // images may shrink to 75 % to fit the caption
#let max-tall = 1.0           // portrait images: at most this times the code height
#let max-stacked-height = 6.5cm
#let label-size = 7pt
#let caption-slack = 0.05    // a caption may extend 5 % beyond the other column
#let caption-size = 9pt      // captions are set slightly smaller than the body

#let _float = state("sbs-float", true)
/// Typeset all following code|result figures in place instead of floating.
#let no-float() = _float.update(false)

// Code blocks carry their own background (see the show rule in template.typ),
// except when they show the text output of a cell.
#let _in-output = state("sbs-in-output", false)
#let code-block(it) = context {
  let fill = if _in-output.get() { none } else { code-fill }
  block(fill: fill, radius: panel-radius, inset: (x: panel-inset, top: panel-inset + 2pt, bottom: panel-inset), it)
}
#let _as-output(body) = { _in-output.update(true); body; _in-output.update(false) }

// ---------------------------------------------------------------- metadata

#let _u32(b) = { let a = array(b); a.at(0) * 16777216 + a.at(1) * 65536 + a.at(2) * 256 + a.at(3) }

/// The "gfmeta" text chunk of a PNG file as a dictionary (or an empty one).
#let png-meta(path) = {
  let b = read(path, encoding: none)
  let pos = 8
  while pos + 8 <= b.len() {
    let n = _u32(b.slice(pos, pos + 4))
    let kind = str(b.slice(pos + 4, pos + 8))
    if kind in ("IDAT", "IEND") { break }
    if kind == "tEXt" {
      let data = b.slice(pos + 8, pos + 8 + n)
      let z = array(data).position(x => x == 0)
      if z != none and str(data.slice(0, z)) == "gfmeta" { return json(data.slice(z + 1)) }
    }
    pos += 12 + n
  }
  (:)
}

// ------------------------------------------------------------------ panels

#let _badge-box(letter) = box(
  fill: white, stroke: 0.6pt + luma(150), radius: 2pt, inset: (x: 2.6pt, y: 1.8pt),
  text(size: 7pt, weight: "bold", font: "Noto Sans", fill: luma(60), letter),
)

/// Badge centred on the top-left corner of a panel with the given inset.
#let _badge(letter, inset) = context {
  let b = _badge-box(letter)
  let m = measure(b)
  place(top + left, dx: -inset - m.width / 2, dy: -inset - m.height / 2, b)
}

#let _panel(body, width, height, letter: none, ..style) = {
  let inset = style.named().at("inset", default: 0pt)
  block(width: width, height: height, radius: panel-radius, breakable: false, ..style,
    { body; if letter != none { _badge(letter, inset) } })  // badge last: on top
}

// A column of a panel and the caption below it, with a small fixed gap.
#let _with-caption(panel, cap) = stack(dir: ttb, spacing: caption-gap, panel, cap)

// Annotations of layouts, typeset at a fixed size in every figure.
#let port-length = 9pt      // length of a port arrow
#let scalebar-stroke = 1.2pt
#let scalebar-gap = 2.4pt   // between the scale bar and the baseline of its label

#let scalebar-top = 1.5pt   // between the image and the scale-bar label

// The functions below measure text and must be called in a context.

/// Outline of a port arrow of the given direction (image coordinates, y down).
#let _arrow-pts(dx, dy) = {
  let pts = ((0, -0.09), (0.6, -0.09), (0.6, -0.25), (1, 0), (0.6, 0.25), (0.6, 0.09), (0, 0.09))
  pts.map(((u, v)) => (port-length * (u * dx - v * dy), port-length * (u * dy + v * dx)))
}

#let _port-box(p) = box(fill: white.transparentize(25%), radius: 1pt, inset: (x: 0.8pt, y: 0.6pt),
  text(size: label-size, font: "Noto Sans", weight: "bold", fill: rgb(p.color),
    top-edge: "cap-height", bottom-edge: "baseline", p.name))

/// Top-left corner of the name of a port at (x, y): beyond the arrow tip,
/// aligned like a matplotlib text with ha/va chosen by the port direction.
#let _port-label-pos(p, x, y, m) = {
  let dx = p.dx
  let dy = -p.dy
  let fx = if dx > 1e-6 { 0 } else if dx < -1e-6 { 1 } else { 0.5 }
  let fy = if dy > 1e-6 { 0 } else if dy < -1e-6 { 1 } else { 0.5 }
  (x + 1.2 * port-length * dx - fx * m.width, y + 1.2 * port-length * dy - fy * m.height)
}

#let _scalebar-label(sb) = text(size: label-size, font: "Noto Sans",
  top-edge: "cap-height", bottom-edge: "baseline", sb.label)

/// Height of the strip below a layout that holds the scale bar.
#let _strip-h(sb) = scalebar-top + measure(_scalebar-label(sb)).height + scalebar-gap + scalebar-stroke

/// Room (l, r, t, b) that the annotations need around an image of size w x h.
#let _pads(meta, w, h) = {
  let xs = (0pt, w)
  let ys = (0pt, h)
  for p in meta.at("ports", default: ()) {
    let x = p.x * w
    let y = p.y * h
    for (ax, ay) in _arrow-pts(p.dx, -p.dy) { xs.push(x + ax); ys.push(y + ay) }
    let m = measure(_port-box(p))
    let (lx, ly) = _port-label-pos(p, x, y, m)
    xs += (lx, lx + m.width)
    ys += (ly, ly + m.height)
  }
  let b = calc.max(..ys) - h
  let sb = meta.at("scalebar", default: none)
  if sb != none { b += _strip-h(sb) }
  (l: -calc.min(..xs), r: calc.max(..xs) - w, t: -calc.min(..ys), b: b)
}

/// Width of an image (part p, see _sbs) such that the image and its
/// annotations fit into aw x ah (ah may be none).
#let _fit(p, aw, ah) = {
  let w = calc.min(aw, p.max-w)
  for _ in range(3) {
    let q = _pads(p.meta, w, w / p.aspect)
    w = calc.min(aw - q.l - q.r, p.max-w)
    if ah != none { w = calc.min(w, (ah - q.t - q.b) * p.aspect) }
  }
  w
}

/// Height of an image of width w including its annotations.
#let _box-h(p, w) = {
  let q = _pads(p.meta, w, w / p.aspect)
  w / p.aspect + q.t + q.b
}

/// An image of the given width with ports and scale bar typeset around it.
#let _image(source, width, meta) = {
  let nat = measure(image(source))
  let height = width * (nat.height / nat.width)
  let q = _pads(meta, width, height)
  box(width: width + q.l + q.r, height: height + q.t + q.b, {
    place(top + left, dx: q.l, dy: q.t, image(source, width: width))
    for p in meta.at("ports", default: ()) {
      let x = q.l + p.x * width
      let y = q.t + p.y * height
      place(top + left, dx: x, dy: y, polygon(fill: rgb(p.color), stroke: none,
        .._arrow-pts(p.dx, -p.dy)))
      let b = _port-box(p)
      let (lx, ly) = _port-label-pos(p, x, y, measure(b))
      place(top + left, dx: lx, dy: ly, b)
    }
    let sb = meta.at("scalebar", default: none)
    if sb != none {
      // bar at the bottom of the strip below the image, label above the bar
      let y = q.t + height + q.b - scalebar-stroke
      let x0 = q.l + sb.x0 * width
      let bw = (sb.x1 - sb.x0) * width
      place(top + left, dx: x0, dy: y,
        rect(width: bw, height: scalebar-stroke, fill: black, stroke: none))
      let label = _scalebar-label(sb)
      let m = measure(label)
      place(top + left, dx: x0 + (bw - m.width) / 2, dy: y - scalebar-gap - m.height, label)
    }
  })
}

#let _is-figure(x) = type(x) == content and x.func() == figure
#let _is-image(x) = type(x) == content and x.func() == image
#let _letters = ("b", "c", "d", "e")

// The images of a cell output: a list of one or more images, or none.
#let _images(x) = {
  if _is-image(x) { return (x,) }
  if type(x) == content and x.has("children") {
    let kids = x.children.filter(k => not (k.func() in (parbreak, linebreak) or repr(k.func()) == "space"))
    if kids.len() > 1 and kids.all(_is-image) { return kids }
  }
  none
}

#let _strip(body) = {
  // Unwrap sequences that MyST puts around figure bodies.
  if type(body) != content { return body }
  if body.has("children") {
    let kids = body.children.filter(k => not (k.func() in (parbreak, linebreak) or repr(k.func()) == "space"))
    if kids.len() == 1 { return _strip(kids.first()) }
  }
  body
}

#let _grid(code, out, columns, args, caption: auto) = {
  let named = args.named
  if caption != auto { named.insert("caption", caption) }
  _subpar.grid(
    figure(code, caption: []), args.labels.at(0),
    figure(out, caption: []), args.labels.at(1),
    columns: columns, gutter: gutter, align: top,
    show-sub-caption: (num, it) => none,
    ..named,
  )
}

// The caption of the figure being typeset, set by hand (caption in a column).
#let _manual-caption(args) = context {
  let n = counter(figure.where(kind: args.named.at("kind", default: image))).get().first()
  set par(justify: false)
  set text(size: caption-size)
  set align(left)
  [#args.named.at("supplement", default: [Figure]) #n: #args.named.at("caption", default: [])]
}

// ------------------------------------------------------------------ layout

#let _sbs(code, output, args) = layout(size => {
  let total = size.width
  let natural = measure(code)
  let code-w = natural.width
  let code-h = natural.height
  let out-w = total - code-w - gutter
  let cap = _manual-caption(args)
  let cap-h(w) = measure(block(width: w, cap)).height
  let code-panel(h) = _panel(code, code-w, h, letter: "a", fill: code-fill)

  // output column factory: (height of the column) -> content, and its natural height
  let out-panel = none
  let out-h = 0pt
  let shrink = max-shrink  // images may shrink, text output may not
  let stack-panel = none
  let images = _images(output)
  if images != none {
    let parts = images.map(img => {
      let meta = png-meta(img.source)
      let framed = meta.at("kind", default: "layout") != "plot"
      let inset = if framed { panel-inset } else { 0pt }
      let nat = measure(image(img.source))
      // plots are never enlarged, so that their text keeps its size
      (source: img.source, meta: meta, framed: framed, inset: inset,
       aspect: nat.width / nat.height, max-w: if framed { 100cm } else { nat.width },
       style: if framed { (stroke: panel-stroke, inset: inset) } else { (inset: 0pt) })
    })
    let nat-h(p) = _box-h(p, _fit(p, out-w - 2 * p.inset, max-tall * code-h - 2 * p.inset)) + 2 * p.inset
    let gaps = gutter * (parts.len() - 1)
    out-h = parts.map(nat-h).sum() + gaps
    out-panel = (h) => {
      let f = (h - gaps) / (out-h - gaps)  // share the height in proportion
      stack(dir: ttb, spacing: gutter, ..parts.enumerate().map(((i, p)) => {
        let ph = nat-h(p) * f
        let w = _fit(p, out-w - 2 * p.inset, ph - 2 * p.inset)
        _panel(align(center + horizon, _image(p.source, w, p.meta)), out-w, ph,
          letter: _letters.at(i), ..p.style)
      }))
    }
    let p = parts.first()
    // very wide layouts, and images marked "wide", go below the code
    let wide = p.meta.at("wide", default: false)
    if parts.len() == 1 and (wide or p.framed and out-h < min-beside * code-h) {
      let w = _fit(p, total - 2 * p.inset, max-stacked-height)
      stack-panel = _panel(align(center, _image(p.source, w, p.meta)), total, auto, letter: "b", ..p.style)
    }
  } else {
    shrink = 1
    let out = _as-output(output)
    if measure(out).width > out-w {
      stack-panel = _panel(align(left, out), total, auto, letter: "b", stroke: panel-stroke)
    } else {
      out-h = measure(block(width: out-w, out)).height
      out-panel = (h) => _panel(align(left + top, out), out-w, h, letter: "b", stroke: panel-stroke)
    }
  }

  if stack-panel != none {
    // stacked: code on top, wide result below
    return _grid(_panel(align(left, code), total, auto, letter: "a", fill: code-fill),
      align(center, stack-panel), (total,), args)
  }

  let equal(h) = _grid(code-panel(h), out-panel(h), (code-w, out-w), args)
  // tall images: shrink them a little rather than set the caption below
  // the code, if the caption then fits below the image (saves height)
  if shrink < 1 and out-h >= code-h {
    let room = code-h * (1 + caption-slack) - caption-gap - cap-h(out-w)
    if room >= shrink * out-h {
      return _grid(code-panel(code-h), _with-caption(out-panel(calc.min(out-h, room)), cap),
        (code-w, out-w), args, caption: none)
    }
  }
  if calc.abs(out-h - code-h) <= equal-tolerance * code-h {
    return equal(calc.max(out-h, code-h))
  }

  if out-h < code-h {
    // caption below the (shorter) output column, if it fits next to the code
    let room = code-h * (1 + caption-slack) - caption-gap - cap-h(out-w)
    if room >= shrink * out-h {
      let h = calc.min(out-h, room)
      return _grid(code-panel(code-h), _with-caption(out-panel(h), cap),
        (code-w, out-w), args, caption: none)
    }
    return equal(code-h)
  }

  // caption below the (shorter) code column, if it fits next to the output;
  // the output may shrink to match
  let target = code-h + caption-gap + cap-h(code-w)
  if target <= out-h * (1 + caption-slack) {
    let h = calc.max(calc.min(target, out-h), shrink * out-h)
    return _grid(_with-caption(code-panel(code-h), cap), out-panel(h), (code-w, out-w), args,
      caption: none)
  }
  equal(calc.max(code-h, shrink * out-h))
})

// The first line of a printed table (e.g. a pandas data frame) is its heading.
#let _table-text(body) = {
  show raw.line: it => if it.number == 1 { text(weight: "bold", it) } else { it }
  body
}

// A single output panel (code hidden) at its natural width, the caption beside it.
#let _beside(output, args) = layout(size => {
  let output = _table-text(output)
  let w = measure(output).width + 2 * panel-inset
  let named = args.named
  named.insert("caption", none)
  let body = grid(columns: (w, size.width - w - gutter), column-gutter: gutter,
    _panel(align(left + top, output), w, auto, inset: panel-inset, stroke: panel-stroke),
    _manual-caption(args))
  _subpar.grid(figure(body, caption: []), args.labels.at(0), columns: (size.width,),
    show-sub-caption: (num, it) => none, ..named)
})

// An empty code panel (option hide-code of the side-by-side directive).
#let _is-empty(body) = {
  if type(body) != content { return false }
  if body == [] or repr(body.func()) == "space" { return true }
  if body.func() == raw { return body.text.trim() == "" }
  body.has("children") and body.children.all(k => k.func() in (parbreak, linebreak) or repr(k.func()) == "space")
}

#let grid(..args) = {
  let pos = args.pos()
  let figs = pos.filter(_is-figure)
  let labels = pos.filter(x => type(x) == label)
  if figs.len() == 2 and labels.len() == 2 and _is-empty(_strip(figs.at(0).body)) {
    figs = figs.slice(1)
    labels = labels.slice(1)
  }
  if figs.len() == 1 and labels.len() == 1 and not _is-image(_strip(figs.at(0).body)) {
    let named = args.named()
    let _ = named.remove("columns", default: none)
    let body = _beside(_strip(figs.at(0).body), (labels: labels, named: named))
    return context if _float.get() {
      place(auto, float: true, clearance: 1.5em, body)
    } else {
      block(above: 1.5em, below: 1.5em, body)
    }
  }
  if figs.len() in (2, 3) and labels.len() == figs.len() {
    let code = _strip(figs.at(0).body)
    if type(code) == content and code.func() == block { code = _strip(code.body) }
    let output = _strip(figs.at(1).body)
    if figs.len() == 3 { output = [#output #_strip(figs.at(2).body)] }
    if not _is-image(code) {
      let named = args.named()
      let _ = named.remove("columns", default: none)
      // Float the figure (to the top or bottom of a page) so that text can
      // flow around it instead of leaving half-empty pages.
      let body = _sbs(code, output, (labels: labels, named: named))
      return context if _float.get() {
        place(auto, float: true, clearance: 1.5em, body)
      } else {
        block(above: 1.5em, below: 1.5em, body)
      }
    }
  }
  _subpar.grid(..args)
}

// ---------------------------------------------------------- code listings

/// Show rule for figures that contain only a code block: the code on the left
/// (with badge-free panel), the caption beside it.
#let listing(it) = {
  let body = _strip(it.body)
  if type(body) == content and body.func() == block { body = _strip(body.body) }
  if not (type(body) == content and body.func() == raw) or it.caption == none { return it }
  layout(size => {
    let w = measure(body).width
    if w > 0.72 * size.width { return it }
    block(breakable: false, std.grid(columns: (w, 1fr), column-gutter: 1.2em, align: (top, top),
      body,
      context {
        set par(justify: false)
        set text(size: caption-size)
        set align(left)
        [Listing #it.counter.display(it.numbering): #it.caption.body]
      },
    ))
  })
}
