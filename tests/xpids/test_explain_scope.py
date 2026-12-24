"""Tests for the event scope of a target node."""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")

from tests.xpids.explain_fixtures import fork_chain  # noqa: E402
from xpids.explain.scope import EventScope  # noqa: E402


def test_directed_scope_follows_forks_upwards():
    scope = EventScope.of(fork_chain(), "c")
    assert scope.nodes == ("c", "b", "a") and scope.receivers == 2
    assert scope.events == (0, 1, 2, 3, 4, 5)
    assert scope.message_events == {0, 2}


def test_directed_root_process_receives_no_message():
    scope = EventScope.of(fork_chain(), "a")
    assert scope.nodes == ("a",) and scope.receivers == 1
    assert scope.events == (0, 1)
    assert scope.message_events == frozenset()


def test_directed_file_receives_from_its_actors_and_their_parents():
    scope = EventScope.of(fork_chain(), "f")
    assert scope.nodes[0] == "f" and set(scope.nodes[1 : scope.receivers]) == {"a", "c", "d"}
    assert set(scope.nodes) == {"f", "a", "c", "d", "b"}
    assert scope.message_events == {1, 2, 5, 6}


def test_symmetric_scope_adds_object_to_actor_messages():
    scope = EventScope.of(fork_chain(), "a", symmetric=True)
    assert set(scope.nodes[: scope.receivers]) == {"a", "b", "f"}
    assert set(scope.nodes) == {"a", "b", "f", "c", "g", "d"}
    assert scope.message_events == {0, 1, 2, 3, 5, 6}
    assert scope.events == (0, 1, 2, 3, 4, 5, 6)


def test_own_events_have_the_target_as_endpoint():
    graph = fork_chain()
    assert EventScope.of(graph, "c").own_events(graph) == (2, 4, 5)


def test_target_without_events_is_rejected():
    with pytest.raises(KeyError):
        EventScope.of(fork_chain(), "nobody")
