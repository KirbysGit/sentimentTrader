"""Importing this package registers every source. Add new source modules here.
Order matters only where a source reuses another's output: price first (beta, vol), news before reaction; graph last (uses
reddit / news attention from ctx.extras)."""
from . import price, reddit, macro, earnings, options, news, nlp, crowd, reaction, wiki, shorts, insider, congress, graph, domain  # noqa: F401
