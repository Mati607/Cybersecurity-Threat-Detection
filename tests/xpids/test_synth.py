"""Tests for the synthetic benchmark generator."""

from __future__ import annotations

import ipaddress

import pytest

from xpids.graph import EventType, NodeType
from xpids.synth import ATTACK_TEMPLATES, BENIGN_PROGRAMS, BenchmarkConfig, generate_benchmark
from xpids.synth.catalog import PROGRAMS_BY_EXEC, TEMPLATES_BY_NAME, AttackStep, AttackTemplate, TargetKind
from xpids.synth.generator import EPOCH_NS, SECOND_NS
from xpids.truth import Split

SMALL = BenchmarkConfig(seed=3, train_sessions=40, test_sessions=20, test_attacks=4)
CORRUPT = SMALL.with_overrides(contamination_rate=0.1, poison_rate=0.05, label_noise_rate=0.05,
                               benign_noise_rate=0.3)


@pytest.fixture(scope="module")
def clean():
    return generate_benchmark(SMALL)


@pytest.fixture(scope="module")
def corrupt():
    return generate_benchmark(CORRUPT)


def test_same_seed_gives_identical_benchmark(clean):
    again = generate_benchmark(SMALL)
    assert again.fingerprint() == clean.fingerprint()
    assert again.train.events == clean.train.events


def test_different_seed_gives_different_benchmark(clean):
    assert generate_benchmark(SMALL.with_overrides(seed=4)).fingerprint() != clean.fingerprint()


@pytest.mark.parametrize("field,value", [
    ("contamination_rate", 0.5), ("poison_rate", -0.1), ("label_noise_rate", 0.7),
    ("benign_noise_rate", 1.0), ("train_sessions", 0), ("test_attacks", -1), ("templates", ("nope",)),
    ("templates", ()),
])
def test_config_rejects_invalid_values(field, value):
    with pytest.raises(ValueError):
        BenchmarkConfig(**{field: value})


def test_events_are_time_sorted_inside_their_windows(clean):
    window = SMALL.window_seconds * SECOND_NS
    for graph, start in ((clean.train, EPOCH_NS), (clean.test, EPOCH_NS + 2 * window)):
        stamps = [e.timestamp_ns for e in graph.events]
        assert stamps == sorted(stamps)
        assert start <= stamps[0] and stamps[-1] < start + window


def test_every_actor_is_a_process_and_every_process_executes_once(clean):
    for graph in (clean.train, clean.test):
        executes = {}
        for event in graph.events:
            assert graph.nodes[event.actor_id].node_type is NodeType.PROCESS
            if event.action is EventType.EXECUTE:
                executes[event.actor_id] = executes.get(event.actor_id, 0) + 1
        processes = [u for u in graph.node_order() if graph.nodes[u].is_process()]
        assert sorted(executes) == sorted(processes)
        assert set(executes.values()) == {1}


def test_clean_benchmark_plants_attacks_only_in_test(clean):
    assert clean.truth.chains_in(Split.TRAIN) == []
    assert [c.template for c in clean.truth.chains_in(Split.TEST)] == [t.name for t in ATTACK_TEMPLATES]
    assert clean.truth.poisoned == [] and clean.truth.flipped_train_labels == {}


def test_attack_step_counts_match_templates(clean):
    for chain in clean.truth.chains_in(Split.TEST):
        template = TEMPLATES_BY_NAME[chain.template]
        # every step is one event, plus one execute event per spawned role
        assert len(chain.step_events) == len(template.steps) + len(template.roles)
        assert len(chain.processes) == len(template.roles)


def test_attack_steps_are_performed_by_chain_processes_in_order(clean):
    for chain in clean.truth.chains_in(Split.TEST):
        assert list(chain.step_events) == sorted(chain.step_events)
        for index in chain.step_events:
            assert clean.test.events[index].actor_id in chain.processes
        first = clean.test.events[chain.step_events[0]]
        assert first.actor_id == chain.entry_process and first.action is EventType.EXECUTE


def test_entry_process_runs_benign_program_and_blends_in(clean):
    for chain in clean.truth.chains_in(Split.TEST):
        entry = clean.test.nodes[chain.entry_process]
        assert entry.name == TEMPLATES_BY_NAME[chain.template].roles["entry"]
        assert entry.name in PROGRAMS_BY_EXEC


def test_malicious_nodes_exist_and_exclude_shared_system_files(clean):
    shadow = [u for u, n in clean.test.nodes.items() if n.name == "/etc/shadow"]
    malicious = clean.truth.malicious_nodes(Split.TEST)
    assert malicious <= set(clean.test.node_order())
    assert shadow and not set(shadow) & malicious


def test_webshell_chain_nodes_are_exactly_its_creations(clean):
    chain = next(c for c in clean.truth.chains if c.template == "webshell_exfil")
    names = sorted(clean.test.nodes[u].name for u in chain.nodes)
    tagged = [n for n in names if n.startswith("/tmp/.cache-")]
    assert len(tagged) == 1 and tagged[0].endswith("/kworkerd")
    assert sorted(n for n in names if not n.startswith("/tmp/")) == ["203.0.113.66:4444", "kworkerd", "nginx", "sh"]


def test_external_addresses_are_documentation_or_private_ranges(clean):
    documentation = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24")]
    for graph in (clean.train, clean.test):
        for event in graph.events:
            if event.properties.remote_address:
                address = ipaddress.ip_address(event.properties.remote_address)
                assert address.is_private or any(address in net for net in documentation)


def test_contamination_reaches_target_fraction(corrupt):
    processes = corrupt.train.count_by_type()[NodeType.PROCESS]
    contaminated = corrupt.truth.contaminated_train_processes()
    assert len(contaminated) / processes >= 0.1 * 0.9
    assert all(c.split is Split.TRAIN for c in corrupt.truth.chains_in(Split.TRAIN))
    assert contaminated <= set(corrupt.train.node_order())


def test_poisoned_samples_imitate_their_template_and_are_not_chain_steps(corrupt):
    assert corrupt.truth.poisoned
    steps = corrupt.truth.attack_step_edges(Split.TRAIN)
    for sample in corrupt.truth.poisoned:
        template = TEMPLATES_BY_NAME[sample.target_template]
        expected_exec = template.roles[template.poison_role]
        node = corrupt.train.nodes[sample.process]
        assert node.name.split("-")[0] == expected_exec.split("-")[0]
        own = [i for i, e in enumerate(corrupt.train.events) if e.actor_id == sample.process]
        assert own and not set(own) & steps
        assert sample.process not in corrupt.truth.contaminated_train_processes()


def test_label_noise_flips_the_requested_number_of_labels(corrupt):
    order = corrupt.train.node_order()
    flips = corrupt.truth.flipped_train_labels
    assert len(flips) == round(0.05 * len(order))
    observed = corrupt.observed_train_labels()
    true = corrupt.train.class_labels()
    changed = [order[i] for i in range(len(order)) if observed[i] != true[i]]
    assert sorted(changed) == sorted(flips)


def test_noise_events_are_recorded_and_not_attack_steps(corrupt):
    for split, graph in ((Split.TRAIN, corrupt.train), (Split.TEST, corrupt.test)):
        noise = corrupt.truth.noise_events[split]
        assert noise and not noise & corrupt.truth.attack_step_edges(split)
        assert max(noise) < len(graph)


def test_zero_test_attacks_gives_no_malicious_nodes():
    bench = generate_benchmark(SMALL.with_overrides(test_attacks=0))
    assert bench.truth.malicious_nodes(Split.TEST) == set()


def test_template_validation_rejects_bad_roles():
    with pytest.raises(ValueError):
        AttackTemplate("bad", "entry", {"entry": "not-a-program"}, {}, (), "entry")
    with pytest.raises(ValueError):
        AttackTemplate("bad", "entry", {"entry": "bash"}, {},
                       (AttackStep("ghost", EventType.READ, TargetKind.FILE, "/x"),), "entry")


def test_catalog_programs_have_activities():
    assert all(p.activity_kinds() for p in BENIGN_PROGRAMS)
