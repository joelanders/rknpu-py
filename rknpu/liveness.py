# SPDX-License-Identifier: GPL-3.0-or-later
"""Liveness analysis for NPU buffer management.

Computes tensor lifetime information to enable precise buffer reuse:
- When each tensor is first produced
- When each tensor is last consumed
- Which buffers can be freed after each operation

This is hardware-agnostic pure graph analysis.
"""
from collections import defaultdict
from typing import Any

# Try to import ONNX, but make the module workable for testing without it
try:
    from onnx import NodeProto
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    # Dummy type for type hints when ONNX is not available
    NodeProto = Any


class LivenessAnalysis:
    """Computes liveness information for an ONNX graph.

    The analysis tracks:
    - Producer count: how many times each tensor is produced
    - Consumer count: how many times each tensor is consumed
    - Liveness ranges: first/last appearance in topological order

    Example:
        >>> nodes = list(graph.node)
        >>> init_names = set(init.name for init in graph.initializer)
        >>> la = LivenessAnalysis(nodes, init_names)
        >>> consumers = la.consumer_count()  # {'tensor1': 3, 'tensor2': 1, ...}
        >>>
        >>> # During execution:
        >>> for node in nodes:
        ...     # Execute node...
        ...
        ...     # Free inputs whose last consumer was this node
        ...     for inp in node.input:
        ...         if la.is_last_consumer(node, inp):
        ...             free_buffer(inp)
    """

    def __init__(self, nodes: list[NodeProto], init_names: set[str]):
        """Compute liveness information for the given graph.

        Parameters
        ----------
        nodes : list[NodeProto]
            Topologically sorted ONNX nodes.
        init_names : set[str]
            Names of initializer tensors (weights, biases).
        """
        self.nodes = nodes
        self.init_names = init_names

        # Producer information
        self._producer: dict[str, NodeProto] = {}

        # Consumer count per tensor
        self._consumer_count: dict[str, int] = defaultdict(int)

        # First/last appearance in topological order (for debugging)
        self._first_appearance: dict[str, int] = {}
        self._last_appearance: dict[str, int] = {}

        # Last index where each tensor is consumed (as input)
        self._last_consumed: dict[str, int] = {}

        self._analyze()

    def _analyze(self):
        """Build liveness maps by traversing the graph."""
        for idx, node in enumerate(self.nodes):
            # Track outputs as being produced
            for output in node.output:
                if output not in self._producer:
                    self._producer[output] = node
                    self._first_appearance[output] = idx
                self._last_appearance[output] = idx

            # Track inputs as being consumed (skip initializers)
            for inp in node.input:
                if inp and inp not in self.init_names:
                    self._consumer_count[inp] += 1
                    if inp not in self._first_appearance:
                        self._first_appearance[inp] = idx
                    self._last_appearance[inp] = idx
                    # Track last consumption separately
                    self._last_consumed[inp] = idx

    def consumer_count(self) -> dict[str, int]:
        """Get the number of consumers for each tensor.

        Returns
        -------
        dict[str, int]
            Map from tensor name to consumer count.
        """
        return dict(self._consumer_count)

    def producer(self, tensor_name: str) -> NodeProto | None:
        """Get the node that produces this tensor.

        Parameters
        ----------
        tensor_name : str
            Name of the tensor.

        Returns
        -------
        NodeProto or None
            The node that produces this tensor, or None if not found.
        """
        return self._producer.get(tensor_name)

    def is_last_consumer(self, node: NodeProto, tensor_name: str) -> bool:
        """Check if this node is the last consumer of the given tensor.

        This is useful for determining when to free buffers: after executing
        a node, you can free all inputs for which this node is the last consumer.

        Parameters
        ----------
        node : NodeProto
            The node to check.
        tensor_name : str
            The tensor name to check.

        Returns
        -------
        bool
            True if this node is the last consumer of the tensor.
        """
        # Initializers are never freed
        if tensor_name in self.init_names:
            return False

        # Find the position of this node
        node_idx = self.nodes.index(node)

        # Check if this is the last consumption (not just last appearance)
        return self._last_consumed.get(tensor_name, -1) == node_idx

    def get_last_consumer_nodes(self, tensor_name: str) -> list[NodeProto]:
        """Get all nodes that consume this tensor (for debugging).

        Parameters
        ----------
        tensor_name : str

        Returns
        -------
        list[NodeProto]
            List of nodes that consume this tensor.
        """
        consumers = []
        for node in self.nodes:
            if tensor_name in node.input:
                consumers.append(node)
        return consumers

    def buffers_to_free_after(self, node: NodeProto) -> list[str]:
        """Get list of tensor buffers that can be freed after executing this node.

        Parameters
        ----------
        node : NodeProto

        Returns
        -------
        list[str]
            Names of tensors that have no more consumers after this node.
            Deduplicated (tensors used multiple times in one node appear once).
        """
        free_set = set()
        for inp in node.input:
            if inp and self.is_last_consumer(node, inp):
                free_set.add(inp)
        return sorted(free_set)  # Sort for deterministic order

    def get_liveness_ranges(self) -> dict[str, tuple[int, int]]:
        """Get the first and last position of each tensor in the execution order.

        Useful for visualization and debugging.

        Returns
        -------
        dict[str, tuple[int, int]]
            Map from tensor name to (first_idx, last_idx).
        """
        ranges = {}
        for name, first in self._first_appearance.items():
            last = self._last_appearance.get(name, first)
            ranges[name] = (first, last)
        return ranges

    def peek_count(self, tensor_name: str) -> int:
        """Get the number of consumers remaining for a tensor.

        Useful for decrementing during execution.

        Parameters
        ----------
        tensor_name : str

        Returns
        -------
        int
            Number of consumers remaining.
        """
        return self._consumer_count.get(tensor_name, 0)

    def decrement_consumer(self, tensor_name: str) -> int:
        """Decrement the consumer count for a tensor (mutable state).

        Call this after executing each consumer of a tensor.

        Parameters
        ----------
        tensor_name : str

        Returns
        -------
        int
            The new consumer count (0 means buffer can be freed).
        """
        if tensor_name in self._consumer_count:
            self._consumer_count[tensor_name] -= 1
            return self._consumer_count[tensor_name]
        return 0


# ---------------------------------------------------------------------------
# Helper for integration with existing code
# ---------------------------------------------------------------------------

def compute_liveness(nodes: list[NodeProto], init_names: set[str]) -> LivenessAnalysis:
    """Convenience function to compute liveness analysis.

    Parameters
    ----------
    nodes : list[NodeProto]
        Topologically sorted ONNX nodes.
    init_names : set[str]
        Names of initializer tensors.

    Returns
    -------
    LivenessAnalysis
        Liveness information for the graph.
    """
    return LivenessAnalysis(nodes, init_names)
