# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for liveness analysis.

These tests are hardware-agnostic and don't require ONNX or NPU hardware.
They use simple mock objects that implement the NodeProto interface.
"""
from dataclasses import dataclass
import pytest

from rknpu.liveness import LivenessAnalysis, compute_liveness


@dataclass
class MockNode:
    """Mock ONNX node for testing."""
    op_type: str
    inputs: list[str]
    outputs: list[str]

    @property
    def input(self):
        return self.inputs

    @property
    def output(self):
        return self.outputs


def test_simple_chain():
    """Test simple linear chain: A -> B -> C."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", ["A"], ["B"]),
        MockNode("Op3", ["B"], ["C"]),
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    # A is consumed once by Op2
    assert la.is_last_consumer(nodes[1], "A")
    # B is consumed once by Op3
    assert la.is_last_consumer(nodes[2], "B")

    # After Op2 executes, A should be freed
    assert la.buffers_to_free_after(nodes[1]) == ["A"]
    assert la.buffers_to_free_after(nodes[2]) == ["B"]


def test_fork_join():
    """Test fork-join pattern: A -> B, A -> C, B+C -> D."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", ["A"], ["B"]),
        MockNode("Op3", ["A"], ["C"]),
        MockNode("Op4", ["B", "C"], ["D"]),
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    # A has 2 consumers: Op2 and Op3
    assert la.consumer_count()["A"] == 2

    # Op2 is not the last consumer of A (Op3 also uses it)
    assert not la.is_last_consumer(nodes[1], "A")
    # Op3 IS the last consumer of A (it's the last in execution order)
    assert la.is_last_consumer(nodes[2], "A")

    # Op4 is the last consumer of both B and C
    assert la.is_last_consumer(nodes[3], "B")
    assert la.is_last_consumer(nodes[3], "C")

    # After Op2: nothing freed (A still used by Op3)
    assert la.buffers_to_free_after(nodes[1]) == []
    # After Op3: A is freed (last consumer)
    assert la.buffers_to_free_after(nodes[2]) == ["A"]
    # After Op4: B and C are freed
    assert set(la.buffers_to_free_after(nodes[3])) == {"B", "C"}


def test_multiple_uses_same_node():
    """Test tensor used multiple times in same node."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", ["A"], ["B", "C"]),
        MockNode("Op3", ["B", "B", "C"], ["D"]),  # B used twice
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    # A is consumed once (even though it produces 2 outputs)
    assert la.consumer_count()["A"] == 1

    # B is consumed twice by Op3 (appears twice in input list)
    assert la.consumer_count()["B"] == 2

    # C is consumed once by Op3
    assert la.consumer_count()["C"] == 1

    # Op2 is the last consumer of A
    assert la.is_last_consumer(nodes[1], "A")

    # Op3 is the last consumer of both B and C (deduplicated in free list)
    frees = la.buffers_to_free_after(nodes[2])
    assert set(frees) == {"B", "C"}  # Both B and C freed


def test_initializer_never_freed():
    """Test that initializer tensors are never freed."""
    nodes = [
        MockNode("Op1", ["W", "X"], ["A"]),
        MockNode("Op2", ["W", "A"], ["B"]),
    ]
    init_names = {"W", "X"}  # W and X are weights

    la = LivenessAnalysis(nodes, init_names)

    # Initializers are never in consumer count
    assert "W" not in la.consumer_count()
    assert "X" not in la.consumer_count()
    assert la.consumer_count()["A"] == 1

    # is_last_consumer returns False for initializers
    assert not la.is_last_consumer(nodes[0], "W")
    assert not la.is_last_consumer(nodes[0], "X")
    assert not la.is_last_consumer(nodes[1], "W")

    # buffers_to_free_after never includes initializers
    assert la.buffers_to_free_after(nodes[0]) == []
    assert la.buffers_to_free_after(nodes[1]) == ["A"]


def test_liveness_ranges():
    """Test liveness range computation."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", ["A"], ["B"]),
        MockNode("Op3", ["B"], ["C"]),
        MockNode("Op4", ["A"], ["D"]),  # Re-uses A
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)
    ranges = la.get_liveness_ranges()

    # A: produced at 0, last consumed at 3
    assert ranges["A"] == (0, 3)
    # B: produced at 1, consumed at 2
    assert ranges["B"] == (1, 2)
    # C: produced at 2, never consumed
    assert ranges["C"] == (2, 2)
    # D: produced at 3, never consumed
    assert ranges["D"] == (3, 3)


def test_producer_tracking():
    """Test producer node tracking."""
    nodes = [
        MockNode("Op1", [], ["A", "B"]),  # Produces 2 outputs
        MockNode("Op2", ["A"], ["C"]),
        MockNode("Op3", ["C"], ["A"]),  # Re-defines A
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    # First producer of A is Op1
    assert la.producer("A") == nodes[0]
    assert la.producer("B") == nodes[0]
    assert la.producer("C") == nodes[1]


def test_decrement_consumer():
    """Test mutable consumer count decrement."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", ["A"], ["B"]),
        MockNode("Op3", ["A"], ["C"]),
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    # Initial count
    assert la.peek_count("A") == 2

    # Decrement after first consumer
    count = la.decrement_consumer("A")
    assert count == 1
    assert la.peek_count("A") == 1

    # Decrement after second consumer
    count = la.decrement_consumer("A")
    assert count == 0
    assert la.peek_count("A") == 0


def test_complex_residual_graph():
    """Test complex graph with residual connections."""
    # Simulates: x -> [layer] -> h1
    #             x -> [layer] -> h2
    #             h1, h2, x -> [add] -> out
    nodes = [
        MockNode("Layer1", ["x"], ["h1"]),
        MockNode("Layer2", ["x"], ["h2"]),
        MockNode("Add", ["h1", "h2", "x"], ["out"]),
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    # x has 3 consumers
    assert la.consumer_count()["x"] == 3

    # After Layer1: nothing freed (x still used)
    assert la.buffers_to_free_after(nodes[0]) == []

    # After Layer2: nothing freed (x still used by Add)
    assert la.buffers_to_free_after(nodes[1]) == []

    # After Add: x, h1, h2 all freed
    assert set(la.buffers_to_free_after(nodes[2])) == {"x", "h1", "h2"}


def test_compute_liveness_convenience():
    """Test the convenience function."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", ["A"], ["B"]),
    ]
    init_names = set()

    la = compute_liveness(nodes, init_names)

    assert isinstance(la, LivenessAnalysis)
    assert la.consumer_count()["A"] == 1


def test_empty_input_handling():
    """Test nodes with empty input/output lists."""
    nodes = [
        MockNode("Op1", [], ["A"]),
        MockNode("Op2", [], ["B"]),  # No inputs
        MockNode("Op3", ["A", "B"], []),  # No outputs
    ]
    init_names = set()

    la = LivenessAnalysis(nodes, init_names)

    assert la.consumer_count()["A"] == 1
    assert la.consumer_count()["B"] == 1
    assert la.buffers_to_free_after(nodes[2]) == ["A", "B"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
