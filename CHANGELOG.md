# Changelog

All notable changes to `jsonplot` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [0.2.0] - unreleased

### Added

- `py.typed`: type checkers now read the annotations of the installed package.
- PyPI metadata: keywords, classifiers and project links.
- Publishing to PyPI from a GitHub release, with Trusted Publishing.
- CI on pull requests: the core test suite on Python 3.11 to 3.14, a check that
  the core works without the optional extras, the contract snapshot check and
  `ruff`.

### Changed

- The oldest versions supported are pandas 2.2.2, matplotlib 3.9 and, for the
  extra, Streamlit 1.40. The ones before were allowed but did not work.
- The version is read from `jsonplot.__version__`.
- The source distribution holds only the library, the README, the changelog and
  the licence.

## [0.1.0]

First tagged release: a JSON contract and a `DataFrame` go in, a matplotlib or
seaborn figure comes out.

[0.2.0]: https://github.com/jmlopezfabian/JsonPlot/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jmlopezfabian/JsonPlot/releases/tag/v0.1.0
