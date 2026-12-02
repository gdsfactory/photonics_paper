#import "lapreprint.typ": *
#show: template.with(
  title: "[-doc.title-]",
[# if parts.abstract or parts.summary #]
  abstract: (
[# if parts.abstract #]
    (
      title: "Abstract",
      content: [
[-parts.abstract-]
      ]
    ),
[# endif #]
[# if parts.summary #]
    (
      title: "Plain Language Summary",
      content: [
[-parts.summary-]
      ]
    ),
[# endif #]
  ),
[# endif #]
[# if doc.subtitle #]
  subtitle: "[-doc.subtitle-]",
[# endif #]
[# if doc.short_title #]
  short-title: "[-doc.short_title-]",
[# endif #]
[# if options.short_citation #]
  short-citation: "[-options.short_citation-]",
[# endif #]
[# if options.heading_numbering #]
  heading-numbering: "[-options.heading_numbering-]",
[# endif #]
[# if options.theme #]
  theme: [-options.theme-],
[# endif #]
[# if doc.open_access !== undefined #]
  open-access: [-doc.open_access-],
[# endif #]
[# if doc.doi #]
  doi: "[-doc.doi-]",
[# endif #]
[# if doc.date #]
  date: datetime(
    year: [-doc.date.year-],
    month: [-doc.date.month-],
    day: [-doc.date.day-],
  ),
[# endif #]
[# if doc.keywords #]
  keywords: (
    [#- for keyword in doc.keywords -#]"[-keyword-]",[#- endfor -#]
  ),
[# endif #]
  authors: (
[# for author in doc.authors #]
    (
      name: "[-author.name-]",
[# if author.orcid #]
      orcid: "[-author.orcid-]",
[# endif #]
[# if author.affiliations #]
      affiliations: "[#- for aff in author.affiliations -#][-aff.index-][#- if not loop.last -#],[#- endif -#][#- endfor -#]",
[# endif #]
    ),
[# endfor #]
  ),
  affiliations: (
[# for aff in doc.affiliations #]
    (
      id: "[-aff.index-]",
      name: "[-aff.name-]",
    ),
[# endfor #]
  ),
[# if doc.venue.title #]
  venue: "[-doc.venue.title-]",
[# endif #]
[# if options.logo #]
  logo: "[-options.logo-]",
[# endif #]
[# if options.kind #]
  kind: "[-options.kind-]",
[# endif #]
  margin: (
[# if parts.acknowledgements #]
    (
      title: "Acknowledgements",
      content: [
[-parts.acknowledgements-]
      ],
    ),
[# endif #]
[# if parts.availability #]
    (
      title: "Data Availability",
      content: [
[-parts.availability-]
      ],
    ),
[# endif #]
  ),
)

[-IMPORTS-]

// Code/result figures: see sbs.typ. Importing it as `subpar` overrides the
// `subpar.grid` calls emitted by MyST for side-by-side figures.
#import "sbs.typ" as subpar
#let card(content) = content
#show raw.where(block: true): set text(size: 7.5pt)
#show raw.where(block: true): set par(leading: 0.48em)
#show raw.where(block: true): subpar.code-block
#show raw.where(block: false): set text(size: 0.92em)
#show figure.where(kind: table): set figure.caption(position: top)
// Table headings: bold on a light grey band, with a rule below.
#let tableStyle = (
  stroke: 0.5pt + luma(120),
  fill: (col, row) => if row == 0 { luma(232) },
  map-cells: cell => {
    if cell.y == 0 { cell.content = text(weight: "bold", cell.content) }
    cell
  },
  map-hlines: h => {
    if h.y == 1 { h.stroke = 0.9pt + black }
    h
  },
)
#show figure: subpar.listing  // code-only figures: caption beside the code
#show figure.caption: set align(left)
#show figure.caption: set par(justify: false)
#show figure.caption: set text(size: subpar.caption-size)
// MyST marks figures as breakable; keep figures (incl. code listings) in one piece.
#let breakableDefault = false

[-CONTENT-]

[# if doc.bibtex #]
// The bibliography is set here rather than by lapreprint.typ, so that it keeps
// the page margins set in the paper and need not start a new page.
#{
  show bibliography: set text(8pt)
  bibliography("[-doc.bibtex-]", title: text(10pt, "References"), style: "ieee")
}
[# endif #]
