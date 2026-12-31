# Symmetric 20 km meet-in-the-middle entanglement-generation experiment.

# Run from the repository root with ``python -m experiments.Experiment1``.
# At each prompt, press Enter to use the displayed default.
# The output CSV records simulated seconds from the start of the reservation
# until the requested pair is delivered at the initiating node. Pairs are consumed
# immediately, freeing their memories for the next attempt.

# This model uses Barrett-Kok generation, 0.2 dB/km fiber attenuation, a
# 1 GHz repetition rate, and a fiber speed of 2e5 km/s. Other hardware uses
# SeQUeNCe defaults: memory fidelity 0.85, efficiency 1, infinite coherence
# time; detector efficiency 0.9, no dark counts, count rate 25 MHz, and
# 150 ps resolution. Detector dead time and protocol delays can limit the
# actual attempt rate. A 1 ms setup period is excluded from the recorded time.


import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

from sequence.app.request_app import RequestApp
from sequence.constants import (
    BARRET_KOK,
    KET_VECTOR_FORMALISM,
    MILLISECOND,
    SECOND,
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
REPETITION_RATE_HZ = 1e9
FIBER_SPEED_M_PER_PS = 2e8 / SECOND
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
    # EntanglementGenerationA runs at each end node, Alice and Bob. It manages a local memory, 
    # coordinates photon emission with the other node, and processes measurement results.
    # EntanglementGenerationB runs at the midpoint BSM node. It receives detection results 
    # from the Bell-state measurement hardware and sends them to both endpoints.
    # QuantumManager.get_active_formalism() returns the name of the currently selected quantum-state representation, such as "ket_vector".
    # We set BARRET_KOK for both A and B so the endpoints and midpoint use matching Barrett–Kok implementations.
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
    router_delay = round(LINK_LENGTH_M / FIBER_SPEED_M_PER_PS)
    # The meet-in-the-middle connection creates the BSM node halfway between
    # Alice and Bob, with a 10 km quantum channel to each node.
    config = {
        "stop_time": end_time,
        "formalism": KET_VECTOR_FORMALISM,
        # Memory frequency limits the excitation rate of each memory.
        "templates": {"router": {"MemoryArray": {"frequency": REPETITION_RATE_HZ}}},
        "nodes": [
            {"name": "alice", "type": "QuantumRouter", "memo_size": memory_count, "seed": seed, "template": "router"},
            {"name": "bob", "type": "QuantumRouter", "memo_size": memory_count, "seed": seed + 1, "template": "router"},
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
    # The channel has its own transmission-rate limit, separate from memory.
    # Configure it before timeline.init() computes propagation delays.
    for channel in topology.get_qchannels():
        channel.frequency = REPETITION_RATE_HZ
        channel.light_speed = FIBER_SPEED_M_PER_PS
    timeline = topology.get_timeline()
    routers = {node.name: node for node in topology.get_nodes_by_type(RouterNetTopo.QUANTUM_ROUTER)}
    # This builds a dictionary like: {
    # "alice": <Alice's QuantumRouter>,
    # "bob": <Bob's QuantumRouter>,
    # }

    # This creates a CountingRequestApp on Alice’s router. Alice initiates the request and counts qualifying delivered pairs.
    alice = CountingRequestApp(routers["alice"], target_pairs)
    # Bob must also consume delivered pairs so both memories can be reused.
    # Bob’s RequestApp handles his side of the reservation and releases his memory after a qualifying pair is delivered.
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


def save_results_plot(results: list[tuple[int, int, float]], target_pairs: int,
                      output_path: Path) -> Path:
    memory_counts = [memory_count for memory_count, _, _ in results]
    generation_times = [seconds for _, _, seconds in results]
    plot_path = output_path.with_suffix(".png")

    figure, axis = plt.subplots()
    axis.plot(memory_counts, generation_times, marker="o")
    axis.set_xticks(memory_counts)
    axis.set_xlabel("Number of memories per node")
    axis.set_ylabel(f"Time to {target_pairs} Bell pairs [seconds]")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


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
    plot_path = save_results_plot(results, pairs, output_path)
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()


# In quantum networking, a Symmetric MIM (Memory-Interference-Memory) Link is a link-level entanglement generation architecture where two
# quantum nodes containing quantum memories are connected via a Bell-state analyzer (BSA) placed equidistantly (in the exact middle) between them.
# It is a standard benchmark topology used in quantum network research and open-source simulators like QuISP and SeQUeNCe 
# to evaluate entanglement generation rates, classical signaling overhead, and hardware error models. How it works:

# 1. Photon Emission. Both end nodes contain emissive quantum memories. Each node generates local memory-photon entanglement 
# and emits a single photon into an optical fiber directed toward the center of the link.
# 2. Midpoint Interference. Because the link is symmetric (e.g., a 20 km total link with the BSA placed 10 km from 
# each node), photons emitted simultaneously arrive at the central BSA at the exact same time.
# 3. Bell-State Measurement (BSM). The BSA performs an optical Bell-state measurement on the incoming photons to swap 
# entanglement, projecting the two distant quantum memories into a shared Bell pair.
# 4. Classical Heralding. While the photons are in flight, the corresponding quantum memories at both nodes remain locked. 
# The BSA sends a classical message back to both nodes announcing whether the measurement succeeded or failed.
# 	• On success. The nodes apply local Pauli corrections to finalize the entangled state.
# 	• On failure. The nodes reset their memories and attempt the process again.