"""Tests for the camouflaged benchmark variants."""

from __future__ import annotations

import pytest

from xpids.graph import EventType
from xpids.stats import difficulty_stats
from xpids.synth import ATTACK_TEMPLATES, BenchmarkConfig, generate_benchmark
from xpids.synth.catalog import (
    BENIGN_PEERS,
    PROGRAMS_BY_EXEC,
    AttackStep,
    AttackTemplate,
    Camouflage,
    Peer,
    TargetKind,
)
from xpids.truth import Split

BASE = BenchmarkConfig(seed=5, train_sessions=40, test_sessions=20, test_attacks=4)


@pytest.fixture(scope="module")
def plain():
    return generate_benchmark(BASE)


@pytest.fixture(scope="module")
def names():
    return generate_benchmark(BASE.with_overrides(camouflage=Camouflage.NAMES))


@pytest.fixture(scope="module")
def full():
    return generate_benchmark(BASE.with_overrides(camouflage="full", contamination_rate=0.1, poison_rate=0.05))


def chain_of(bench, template):
    return next(c for c in bench.truth.chains_in(Split.TEST) if c.template == template)


def names_of(bench, uuids):
    return sorted(bench.test.nodes[u].name for u in uuids)


def test_config_accepts_strings_and_rejects_unknown_levels():
    assert BenchmarkConfig(camouflage="names").camouflage is Camouflage.NAMES
    with pytest.raises(ValueError):
        BenchmarkConfig(camouflage="invisible")


def test_camouflage_predicates():
    assert [c.disguises_names() for c in Camouflage] == [False, True, True]
    assert [c.disguises_flows() for c in Camouflage] == [False, False, True]


def test_no_camouflage_keeps_the_m1_benchmark_bit_for_bit(plain):
    explicit = generate_benchmark(BASE.with_overrides(camouflage=Camouflage.NONE))
    assert explicit.fingerprint() == plain.fingerprint()


def test_names_camouflage_disguises_webshell_exactly(names):
    chain = chain_of(names, "webshell_exfil")
    disguised = names_of(names, chain.nodes)
    downloads = [n for n in disguised if n.startswith("/tmp/download-")]
    assert len(downloads) == 1
    assert sorted(set(disguised) - set(downloads)) == ["203.0.113.66:4444", "curl", "nginx", "sh"]


def test_disguised_artefact_keeps_one_name_across_the_chain(names):
    chain = chain_of(names, "webshell_exfil")
    steps = [names.test.events[i] for i in chain.step_events]
    written = next(e for e in steps if e.action is EventType.WRITE).properties.path
    modified = next(e for e in steps if e.action is EventType.MODIFY_FILE_ATTRIBUTES).properties.path
    executed = [e.properties.path for e in steps if e.action is EventType.EXECUTE and e.exec_name == "curl"]
    assert written == modified == executed[0]


def test_names_camouflage_leaves_attack_structure_and_labels_unchanged(plain, names):
    for a, b in zip(plain.truth.chains_in(Split.TEST), names.truth.chains_in(Split.TEST)):
        assert a.template == b.template
        assert len(a.step_events) == len(b.step_events)
        assert len(a.nodes) == len(b.nodes) and len(a.processes) == len(b.processes)
        actions_a = [plain.test.events[i].action for i in a.step_events]
        actions_b = [names.test.events[i].action for i in b.step_events]
        assert actions_a == actions_b


def test_no_tag_or_attack_only_executable_survives_name_camouflage(names):
    attack_execs = {"kworkerd", "updater"}
    for graph in (names.train, names.test):
        for node in graph.nodes.values():
            assert node.name not in attack_execs and "pwnkit" not in node.name
            assert "/.cache-" not in node.name and "/.x-" not in node.name


def test_full_camouflage_routes_every_attack_flow_to_a_benign_peer(full):
    benign = {(p.address, p.port) for p in BENIGN_PEERS}
    for split, graph in ((Split.TRAIN, full.train), (Split.TEST, full.test)):
        for index in full.truth.attack_step_edges(split):
            props = graph.events[index].properties
            if props.remote_address:
                assert (props.remote_address, props.remote_port) in benign


def test_full_camouflage_applies_to_contamination_and_poison(full):
    assert full.truth.chains_in(Split.TRAIN) and full.truth.poisoned
    for sample in full.truth.poisoned:
        assert full.train.nodes[sample.process].name in PROGRAMS_BY_EXEC


def test_every_catalog_template_has_a_complete_disguise():
    for template in ATTACK_TEMPLATES:
        assert template.has_disguise()
        assert set(template.disguisable_names()) == set(template.disguises)


def test_disguisable_names_of_privesc_by_hand():
    template = next(t for t in ATTACK_TEMPLATES if t.name == "privesc_tamper")
    assert template.disguisable_names() == ("pwnkit-{tag}", "/tmp/.x-{tag}/pwnkit-{tag}")


def _template(**changes):
    spec = dict(name="t", entry="entry", roles={"entry": "bash", "tool": "evil"},
                flows={"c2": Peer("203.0.113.1", "1")},
                steps=(AttackStep("entry", EventType.FORK, TargetKind.PROCESS, "tool"),
                       AttackStep("tool", EventType.WRITE, TargetKind.FILE, "/tmp/{tag}")),
                poison_role="tool",
                disguises={"evil": "ls", "/tmp/{tag}": "/tmp/download-{n}"},
                disguised_flows={"c2": Peer("198.51.100.10", "443")})
    spec.update(changes)
    return AttackTemplate(**spec)


def test_template_disguise_validation():
    assert _template().has_disguise()
    with pytest.raises(ValueError, match="incomplete"):
        _template(disguises={"evil": "ls"})
    with pytest.raises(ValueError, match="incomplete"):
        _template(disguised_flows={})
    with pytest.raises(ValueError, match="benign program"):
        _template(disguises={"evil": "evil2", "/tmp/{tag}": "/tmp/x"})
    with pytest.raises(ValueError, match="tag"):
        _template(disguises={"evil": "ls", "/tmp/{tag}": "/tmp/{tag}"})
    with pytest.raises(ValueError, match="benign peers"):
        _template(disguised_flows={"c2": Peer("203.0.113.2", "1")})
    assert not _template(disguises={}, disguised_flows={}).has_disguise()


def test_camouflage_leaves_only_standard_tools_as_unseen_attack_executables():
    config = BASE.with_overrides(test_attacks=8)
    tagged = generate_benchmark(config)
    disguised = generate_benchmark(config.with_overrides(camouflage=Camouflage.NAMES))

    def unseen_attack_execs(bench):
        seen = set(bench.train.processes_by_exec())
        names = {bench.test.nodes[u].name for u in bench.truth.malicious_processes(Split.TEST)}
        return {name for name in names if name not in seen}

    assert {"kworkerd", "updater", "sh"} <= unseen_attack_execs(tagged)
    assert unseen_attack_execs(disguised) == {"sh"}
    assert difficulty_stats(disguised).malicious_unseen_exec_fraction < difficulty_stats(tagged).malicious_unseen_exec_fraction
