"""Stock relationship graph (stage m): which stocks are linked, and how.

Nodes are stocks ("T:NVDA") and the things that link them: industries ("IND:Semiconductors"), sectors
("SEC:Information Technology") and people ("P:<SEC owner CIK>", directors and officers from SEC Forms 3/4/5).
Edges carry a layer, a relation, a weight and the dates they were knowable (point in time). See store.py
for the schema, src/i_pipeline/sources/graph.py for the inputs built from it, and docs/ARCHITECTURE.md.
"""
