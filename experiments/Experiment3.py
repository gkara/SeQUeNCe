"""Measure end-to-end Bell-pair fidelity after entanglement swapping.

The network has two 20 km meet-in-the-middle links, so Alice and Bob are
40 km apart and the repeater is centered between them. The repeater swaps the
two elementary Bell pairs and the experiment records the delivered fidelity.

Run from the repository root with ``python -m experiments.Experiment3``.
At each prompt, press Enter to use the displayed default.
"""

import csv
import math
from pathlib import Path

from experiments.Experiment1 import (
    ATTENUATION_DB_PER_M,
    FIBER_SPEED_M_PER_PS,
    START_TIME,
    prompt_number,
)
from sequence.app.request_app import RequestApp
from sequence.constants import (
    BELL_DIAGONAL_STATE_FORMALISM,
    MILLISECOND,
    SECOND,
    SINGLE_HERALDED,
)
from sequence.entanglement_management.generation import (
    EntanglementGenerationA,
    EntanglementGenerationB,
)
from sequence.entanglement_management.swapping import (
    EntanglementSwappingA,
    EntanglementSwappingB,
)
from sequence.kernel.quantum_manager import QuantumManager
from sequence.resource_management.memory_manager import MemoryInfo
from sequence.topology.router_net_topo import RouterNetTopo

ELEMENTARY_LINK_LENGTH_M = 20_000
END_TO_END_LENGTH_M = 2 * ELEMENTARY_LINK_LENGTH_M
REPETITION_RATE_HZ = 1e9
DEFAULT_GATE_ERROR_PROBABILITY = 0.01
DEFAULT_MEASUREMENT_ERROR_PROBABILITY = 0.01
DEFAULT_MEMORY_COHERENCE_TIME_S = 0.1
MIN_REQUEST_FIDELITY = 0.1


class FidelityRequestApp(RequestApp):
    """Request and record the fidelity of each pair delivered to Alice."""

    def __init__(self, node, target_pairs):
        super().__init__(node)
        self.target_pairs = target_pairs
        self.fidelities = []
        self.completion_time = None

    def get_memory(self, info: MemoryInfo) -> None:
        # Record Alice's end-to-end memory before RequestApp consumes it.
        # Her memory is entangled with Bob only after the repeater swaps the
        # two elementary links.
        if info.state == MemoryInfo.ENTANGLED and info.remote_node == self.responder:
            self.fidelities.append(float(info.fidelity))

        previous_count = self.memory_counter
        super().get_memory(info)
        if self.memory_counter > previous_count and self.memory_counter == self.target_pairs:
            # Stop exactly when the last requested pair is delivered.
            self.completion_time = self.node.timeline.now()
            self.node.timeline.stop()


def run_experiment(target_pairs: int = 100, max_seconds: float = 100,
                   gate_error_probability: float = DEFAULT_GATE_ERROR_PROBABILITY,
                   measurement_error_probability: float = DEFAULT_MEASUREMENT_ERROR_PROBABILITY,
                   memory_coherence_time_s: float = DEFAULT_MEMORY_COHERENCE_TIME_S,
                   seed: int = 0) -> list[float]:
    """Run one repeater simulation using gate and measurement error probabilities."""
    if target_pairs < 1:
        raise ValueError("target_pairs must be a positive integer")
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be a positive finite number")
    if (
        not math.isfinite(gate_error_probability)
        or not 0 <= gate_error_probability <= 1
        or not math.isfinite(measurement_error_probability)
        or not 0 <= measurement_error_probability <= 1
    ):
        raise ValueError("Gate and measurement error probabilities must be between 0 and 1")
    if not math.isfinite(memory_coherence_time_s) or memory_coherence_time_s <= 0:
        raise ValueError("memory_coherence_time_s must be a positive finite number")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    gate_fidelity = 1 - gate_error_probability
    measurement_fidelity = 1 - measurement_error_probability

    # These selections are class-wide in SeQUeNCe. Use the BDS implementations
    # for all three protocol stages, then restore the caller's settings.
    previous_formalism = QuantumManager.get_active_formalism()
    previous_generation_a = EntanglementGenerationA.get_global_type()
    previous_generation_b = EntanglementGenerationB.get_global_type()
    previous_swapping_a = EntanglementSwappingA.get_formalism()
    previous_swapping_b = EntanglementSwappingB.get_formalism()
    try:
        QuantumManager.set_global_manager_formalism(BELL_DIAGONAL_STATE_FORMALISM)
        EntanglementGenerationA.set_global_type(SINGLE_HERALDED)
        EntanglementGenerationB.set_global_type(SINGLE_HERALDED)
        EntanglementSwappingA.set_formalism(BELL_DIAGONAL_STATE_FORMALISM)
        EntanglementSwappingB.set_formalism(BELL_DIAGONAL_STATE_FORMALISM)
        return _run_experiment(
            target_pairs,
            max_seconds,
            gate_fidelity,
            measurement_fidelity,
            memory_coherence_time_s,
            seed,
        )
    finally:
        EntanglementGenerationA.set_global_type(previous_generation_a)
        EntanglementGenerationB.set_global_type(previous_generation_b)
        EntanglementSwappingA.set_formalism(previous_swapping_a)
        EntanglementSwappingB.set_formalism(previous_swapping_b)
        QuantumManager.set_global_manager_formalism(previous_formalism)


def _run_experiment(target_pairs: int, max_seconds: float, gate_fidelity: float,
                    measurement_fidelity: float, memory_coherence_time_s: float,
                    seed: int) -> list[float]:
    # SeQUeNCe represents simulation times in picoseconds.
    end_time = START_TIME + int(max_seconds * SECOND)
    router_delay = round(ELEMENTARY_LINK_LENGTH_M / FIBER_SPEED_M_PER_PS)

    # The repeater needs one memory for each elementary pair so it can swap
    # them. Alice and Bob each need one memory to hold the final pair.
    # Bell-diagonal memories use the configured coherence time and default
    # Pauli decoherence rates to model memory noise.
    config = {
        "stop_time": end_time,
        "formalism": BELL_DIAGONAL_STATE_FORMALISM,
        "templates": {
            "router": {
                "MemoryArray": {
                    "frequency": REPETITION_RATE_HZ,
                    "coherence_time": memory_coherence_time_s,
                }
            },
            "single_heralded_bsm": {"encoding_type": "single_heralded"},
        },
        "nodes": [
            {"name": "alice", "type": "QuantumRouter", "memo_size": 1,
             "seed": seed, "template": "router"},
            {"name": "repeater", "type": "QuantumRouter", "memo_size": 2,
             "seed": seed + 1, "template": "router"},
            {"name": "bob", "type": "QuantumRouter", "memo_size": 1,
             "seed": seed + 2, "template": "router"},
        ],
        # Two 20 km links put the repeater 20 km from both end nodes.
        "qconnections": [
            {
                "node1": "alice", "node2": "repeater",
                "type": "meet_in_the_middle",
                "distance": ELEMENTARY_LINK_LENGTH_M,
                "attenuation": ATTENUATION_DB_PER_M,
                "seed": seed + 3,
                "template": "single_heralded_bsm",
            },
            {
                "node1": "repeater", "node2": "bob",
                "type": "meet_in_the_middle",
                "distance": ELEMENTARY_LINK_LENGTH_M,
                "attenuation": ATTENUATION_DB_PER_M,
                "seed": seed + 4,
                "template": "single_heralded_bsm",
            },
        ],
        # Classical router links are also needed for reservations and
        # end-to-end swap-result coordination.
        "cconnections": [
            {"node1": "alice", "node2": "repeater",
             "distance": ELEMENTARY_LINK_LENGTH_M, "delay": router_delay},
            {"node1": "repeater", "node2": "bob",
             "distance": ELEMENTARY_LINK_LENGTH_M, "delay": router_delay},
        ],
    }

    topology = RouterNetTopo(config)
    # The router topology currently constructs routers with ideal gate and
    # measurement defaults; set the requested swapping-node noise explicitly.
    timeline = topology.get_timeline()
    routers = {
        node.name: node
        for node in topology.get_nodes_by_type(RouterNetTopo.QUANTUM_ROUTER)
    }
    repeater = routers["repeater"]
    repeater.gate_fid = gate_fidelity
    repeater.meas_fid = measurement_fidelity

    # Set the transmission rate and fiber speed before init calculates
    # propagation delays for every quantum channel.
    for channel in topology.get_qchannels():
        channel.frequency = REPETITION_RATE_HZ
        channel.light_speed = FIBER_SPEED_M_PER_PS

    alice = FidelityRequestApp(routers["alice"], target_pairs)
    # Bob must also consume each delivered memory so the network can reuse it.
    RequestApp(routers["bob"])

    timeline.init()
    alice.start("bob", START_TIME, end_time, 1, MIN_REQUEST_FIDELITY)
    timeline.run()

    if not alice.reservation_result:
        raise RuntimeError("The end-to-end reservation from Alice to Bob was not approved")
    if alice.completion_time is None:
        raise RuntimeError(
            f"Only {alice.memory_counter}/{target_pairs} pairs were delivered "
            f"within {max_seconds} simulated seconds"
        )
    if len(alice.fidelities) != target_pairs:
        raise RuntimeError(
            f"Recorded {len(alice.fidelities)} fidelities for "
            f"{alice.memory_counter} delivered pairs"
        )
    return alice.fidelities


def main() -> None:
    # Prompt for experiment settings; pressing Enter accepts each default.
    pairs = prompt_number(
        "End-to-end Bell pairs to record", 100, int,
        lambda value: value > 0, "Enter a positive integer.",
    )
    max_seconds = prompt_number(
        "Maximum simulated time (seconds)", 100.0, float,
        lambda value: math.isfinite(value) and value > 0,
        "Enter a positive finite number.",
    )
    gate_error_probability = prompt_number(
        "Repeater CNOT gate error probability p_g", DEFAULT_GATE_ERROR_PROBABILITY, float,
        lambda value: math.isfinite(value) and 0 <= value <= 1,
        "Enter a finite number from 0 to 1.",
    )
    measurement_error_probability = prompt_number(
        "Repeater measurement error probability p_m", DEFAULT_MEASUREMENT_ERROR_PROBABILITY, float,
        lambda value: math.isfinite(value) and 0 <= value <= 1,
        "Enter a finite number from 0 to 1.",
    )
    coherence_time = prompt_number(
        "Quantum memory coherence time (seconds)",
        DEFAULT_MEMORY_COHERENCE_TIME_S, float,
        lambda value: math.isfinite(value) and value > 0,
        "Enter a positive finite number.",
    )
    seed = prompt_number(
        "Base random seed", 0, int, lambda value: value >= 0,
        "Enter a non-negative integer.",
    )
    output_name = input("Output CSV path [experiment3_results.csv]: ").strip()
    output_path = Path(output_name or "experiment3_results.csv")

    # Start with a short setup period, excluded from the fidelity measurements.
    fidelities = run_experiment(
        target_pairs=pairs,
        max_seconds=max_seconds,
        gate_error_probability=gate_error_probability,
        measurement_error_probability=measurement_error_probability,
        memory_coherence_time_s=coherence_time,
        seed=seed,
    )
    mean_fidelity = sum(fidelities) / len(fidelities)
    print(
        f"Delivered {len(fidelities)} pairs; "
        f"mean fidelity={mean_fidelity:.6f}, "
        f"minimum={min(fidelities):.6f}, maximum={max(fidelities):.6f}"
    )

    # Write one row per successfully swapped end-to-end pair.
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow((
            "pair_index",
            "fidelity",
            "gate_error_probability_pg",
            "measurement_error_probability_pm",
            "memory_coherence_time_seconds",
        ))
        for pair_index, fidelity in enumerate(fidelities, start=1):
            writer.writerow((
                pair_index,
                fidelity,
                gate_error_probability,
                measurement_error_probability,
                coherence_time,
            ))
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
