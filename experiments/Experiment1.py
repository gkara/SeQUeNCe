# Symmetric 20 km meet-in-the-middle entanglement-generation experiment.

# Run from the repository root with ``python -m experiments.Experiment1``.
# At each prompt, press Enter to use the displayed default.
# The output CSV records simulated seconds from the start of the reservation
# until the requested pair is delivered at the initiating node. Pairs are consumed
# immediately, freeing their memories for the next attempt.

# The experiment description does not specify hardware parameters. This model
# uses Barrett-Kok generation, 0.2 dB/km fiber attenuation, and SeQUeNCe's
# default memory and detector parameters: memory fidelity 0.85, efficiency 1,
# frequency 80 MHz, infinite coherence time; detector efficiency 0.9, no dark
# counts, count rate 25 MHz, and 150 ps resolution. Classical and quantum
# signals travel at the SeQUeNCe default speed of 2e8 m/s. A 1 ms setup period
# before the reservation is excluded from the recorded generation time.


import csv
import math
from pathlib import Path

from sequence.app.request_app import RequestApp
from sequence.constants import (
    BARRET_KOK,
    KET_VECTOR_FORMALISM,
    MILLISECOND,
    SECOND,
    SPEED_OF_LIGHT,
)
from sequence.entanglement_management.generation import (
    EntanglementGenerationA,
    EntanglementGenerationB,
)
from sequence.kernel.quantum_manager import QuantumManager
from sequence.resource_management.memory_manager import MemoryInfo
from sequence.topology.router_net_topo import RouterNetTopo

MEMORY_COUNTS = (1, 2, 4, 8, 16)
LINK_LENGTH_M = 20_000
ATTENUATION_DB_PER_M = 0.0002
START_TIME = MILLISECOND
TARGET_FIDELITY = 0.8


class CountingRequestApp(RequestApp):
    # Consume delivered pairs and stop when the initiator reaches its target.

    def __init__(self, node, target_pairs):
        super().__init__(node)
        self.target_pairs = target_pairs
        self.completion_time = None

    def get_memory(self, info: MemoryInfo) -> None:
        # RequestApp counts and consumes qualifying pairs at the initiator.
        # It also frees the responder's memory without counting the pair twice.
        previous_count = self.memory_counter
        super().get_memory(info)
        if self.memory_counter > previous_count and self.memory_counter == self.target_pairs:
            # Stop at the delivery event, not at the reservation's time limit.
            self.completion_time = self.node.timeline.now()
            self.node.timeline.stop()


def run_experiment(memory_count: int, target_pairs: int = 1000,
                   max_seconds: float = 100, seed: int = 0) -> float:
    # Return generation time in seconds, or raise if the target is not met.
    if memory_count < 1 or target_pairs < 1 or max_seconds <= 0:
        raise ValueError("memory_count, target_pairs, and max_seconds must be positive")

    # These settings are global in SeQUeNCe; restore them after the run.
    previous_formalism = QuantumManager.get_active_formalism()
    previous_a = EntanglementGenerationA.get_global_type()
    previous_b = EntanglementGenerationB.get_global_type()
    try:
        EntanglementGenerationA.set_global_type(BARRET_KOK)
        EntanglementGenerationB.set_global_type(BARRET_KOK)
        return _run_experiment(memory_count, target_pairs, max_seconds, seed)
    finally:
        EntanglementGenerationA.set_global_type(previous_a)
        EntanglementGenerationB.set_global_type(previous_b)
        QuantumManager.set_global_manager_formalism(previous_formalism)


def _run_experiment(memory_count: int, target_pairs: int, max_seconds: float, seed: int) -> float:
    # SeQUeNCe uses picoseconds for simulation time and meters for distance.
    end_time = START_TIME + int(max_seconds * SECOND)
    router_delay = round(LINK_LENGTH_M / SPEED_OF_LIGHT)
    # The meet-in-the-middle connection creates the BSM node halfway between
    # Alice and Bob, with a 10 km quantum channel to each node.
    config = {
        "stop_time": end_time,
        "formalism": KET_VECTOR_FORMALISM,
        "nodes": [
            {"name": "alice", "type": "QuantumRouter", "memo_size": memory_count, "seed": seed},
            {"name": "bob", "type": "QuantumRouter", "memo_size": memory_count, "seed": seed + 1},
        ],
        "qconnections": [{
            "node1": "alice", "node2": "bob", "type": "meet_in_the_middle",
            "distance": LINK_LENGTH_M, "attenuation": ATTENUATION_DB_PER_M, "seed": seed + 2,
        }],
        "cconnections": [{
            "node1": "alice", "node2": "bob", "distance": LINK_LENGTH_M,
            "delay": router_delay,
        }],
    }
    topology = RouterNetTopo(config)
    timeline = topology.get_timeline()
    routers = {node.name: node for node in topology.get_nodes_by_type(RouterNetTopo.QUANTUM_ROUTER)}
    alice = CountingRequestApp(routers["alice"], target_pairs)
    # Bob must also consume delivered pairs so both memories can be reused.
    RequestApp(routers["bob"])

    # The reservation starts after setup, then generates pairs until stopped.
    timeline.init()
    alice.start("bob", START_TIME, end_time, memory_count, TARGET_FIDELITY)
    timeline.run()

    if not alice.reservation_result:
        raise RuntimeError(f"Reservation was not approved for {memory_count} memories")
    if alice.completion_time is None:
        raise RuntimeError(
            f"Only {alice.memory_counter}/{target_pairs} pairs delivered with "
            f"{memory_count} memories within {max_seconds} simulated seconds"
        )
    # Exclude setup time and convert picoseconds to seconds.
    return (alice.completion_time - START_TIME) / SECOND


def prompt_number(label, default, number_type, is_valid, requirement):
    # Read a number, retrying invalid input and accepting Enter for the default.
    while True:
        text = input(f"{label} [{default}]: ").strip()
        if not text:
            return default
        try:
            value = number_type(text)
        except ValueError:
            print(f"Invalid value. {requirement}")
            continue
        if is_valid(value):
            return value
        print(f"Invalid value. {requirement}")


def main() -> None:
    # Collect the adjustable settings once, before running the five cases.
    pairs = prompt_number("Bell pairs per run", 1000, int, lambda n: n > 0, "Enter a positive integer.")
    max_seconds = prompt_number(
        "Maximum simulated generation time (seconds)", 100.0, float,
        lambda n: math.isfinite(n) and n > 0, "Enter a positive finite number.",
    )
    seed = prompt_number("Base random seed", 0, int, lambda n: n >= 0, "Enter a non-negative integer.")
    output_name = input("Output CSV path [experiment1_results.csv]: ").strip()
    output_path = Path(output_name or "experiment1_results.csv")

    # Each memory count gets a fresh topology and an independent simulation.
    results = []
    for memory_count in MEMORY_COUNTS:
        seconds = run_experiment(memory_count, pairs, max_seconds, seed)
        results.append((memory_count, pairs, seconds))
        print(f"Nmem={memory_count:2d}  pairs={pairs}  simulated time={seconds:.9f} s", flush=True)

    # Save the measured times only after every case completes successfully.
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("memory_count_per_node", "bell_pairs", "generation_time_seconds"))
        writer.writerows(results)
    print(f"Results written to {output_path}")


if __name__ == "__main__":
    main()


