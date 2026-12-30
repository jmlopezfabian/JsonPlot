# Changelog

All notable changes to `jsonplot` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-30

### Added

- `agent.preview(spec, df)`: the chart as a size-limited PNG, with
  `.to_anthropic()` and `.to_openai()` to put it in a message to a model. It
  writes no file and needs neither SDK.
- `agent.repair(..., review=..., max_reviews=1)`: an optional visual review once
  the contract validates. `RepairResult.reviews` says what each round did.
  Without `review` nothing changes.
- `jsonplot mcp` starts the MCP server, like `jsonplot-mcp`. Clients of the MCP
  registry can only run the command named after the package.

### Changed

- `savefig` on a figure from `jp.plot` fits the image to what was drawn, as the
  other outputs already did, so its size in pixels is no longer exactly `figsize`
  times `dpi`. `bbox_inches=None` gives the exact canvas; pass it when you
  save the frames of a video yourself or in a movie writer of your own.
  Matplotlib's animations, `PdfPages` and raw pixels are not affected.
- The figure is a `Figure` subclass, so opening one that was pickled needs
  `jsonplot` installed.

### Fixed

- `jp.plot(spec, df).savefig("chart.png")` shaved the top of the title and cut
  off a legend placed at the right.

## [0.2.0] - 2026-12-26

### Added

- `heatmap` chart type (matplotlib and seaborn); `mark: "rect"` translates to it.
- `domain: [min, max]` on `x` and `y`, also from Vega-Lite's `scale.domain`.
- `style.reference_lines`.
- `layers`: up to three more measures over a bar, line or area chart, with an
  optional right-hand axis (matplotlib).
- `jp.register(..., capability=Capability(...))` and `jp.unregister`: chart types
  from outside the package.
- `jp.to_vega_lite`, `st_plot(interactive=True)` and `jsonplot vega-lite`:
  interactive output, computed by the same pipeline as the image.
- `jsonplot.dashboard`: a JSON contract for a whole page (controls, KPIs, charts,
  tables, text), its validation and briefing, and `jps.st_dashboard` to draw it.
- `jsonplot-mcp`: an MCP server over stdio (`jsonplot[mcp]`).
- `color.scheme`, `bin.step`, colour on matplotlib box plots, and `annotate` on
  lines and areas now do what they say.
- `py.typed`: type checkers now read the annotations of the installed package.
- PyPI metadata: keywords, classifiers and project links.
- Publishing to PyPI from a GitHub release, with Trusted Publishing.
- CI on pull requests: the core test suite on Python 3.11 to 3.14, a check that
  the core works without the optional extras, the contract snapshot check and
  `ruff`.

### Changed

- **Contracts that used to be drawn wrong are now rejected.** Unknown `sort`,
  `theme`, `palette` or `scheme`; a log scale over values that are not positive;
  stacked means; `stacked` on seaborn; an aggregate on a scatter; and any other
  option the chosen chart cannot honour. A contract that validated on 0.1 may
  not on 0.2.
- `validate` keeps checking a contract after refusing part of it, so a bad `agg`
  no longer hides a misspelled column. An error that may only follow from a
  refused part is left out. Without a DataFrame it now reports missing and
  unsupported channels too.
- `spec.models.VizType` is gone: chart types are checked against the registry.
- The oldest versions supported are pandas 2.2.2, matplotlib 3.9 and, for the
  extra, Streamlit 1.40. The ones before were allowed but did not work.
- The version is read from `jsonplot.__version__`.
- The source distribution holds only the library, the README, the changelog and
  the licence.

### Fixed

- The worked example in the briefing described a chart its contract did not draw.
- Figures are closed after exporting to PNG, SVG or base64.
- Lines over a sorted categorical axis no longer double back on themselves.
- A `$` in a title or label is a dollar sign, not the start of a formula.
- The CLI no longer blanks non-date values in a column that starts with dates.

## [0.1.0]

First tagged release: a JSON contract and a `DataFrame` go in, a matplotlib or
seaborn figure comes out.

[0.3.0]: https://github.com/jmlopezfabian/JsonPlot/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jmlopezfabian/JsonPlot/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jmlopezfabian/JsonPlot/releases/tag/v0.1.0
