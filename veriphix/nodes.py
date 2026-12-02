"""Type aliases for the nodes of a pattern."""

type Node = int
type InputNode = int
type MeasuredNode = int
type OutputNode = int
type Domain = frozenset[MeasuredNode]
"""Set of measured nodes whose outcomes determine a correction."""
