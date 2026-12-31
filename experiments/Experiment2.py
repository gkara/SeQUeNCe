"""Move a BSA from the midpoint of a 20 km link to Alice in 1 km steps.

The sweep coordinate d is the Bob-to-BSA distance, from 10 km to 20 km.
At d=20 km, the Alice-to-BSA arm is zero and the same timed MIM model is used.

Run from the repository root with ``python -m experiments.Experiment2``.
Press Enter at a prompt to use its default value. The CSV records simulated
seconds from reservation start to delivery of the requested number of pairs.
Pairs are consumed immediately, allowing the two memories to be reused.

The endpoint is modeled as a BSA colocated with Alice, using the same
Barrett-Kok protocol with a zero-length local channel. It is not a separate
direct-transmission memory-to-memory protocol. Hardware parameters, including
the default 25 MHz detector count rate, are the same as in Experiment 1.
"""

import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt

# Reuse Experiment 1's hardware parameters, pair counter, and input helper
# so the two experiments use the same physical assumptions.
from experiments.Experiment1 import (
    ATTENUATION_DB_PER_M,
    FIBER_SPEED_M_PER_PS,
    LINK_LENGTH_M,
    REPETITION_RATE_HZ,
    START_TIME,
    TARGET_FIDELITY,
    CountingRequestApp,
    prompt_number,
)
from sequence.app.request_app import RequestApp
from sequence.constants import BARRET_KOK, KET_VECTOR_FORMALISM, SECOND
from sequence.entanglement_management.generation import (
    EntanglementGenerationA,
    EntanglementGenerationB,
)
from sequence.kernel.quantum_manager import QuantumManager
from sequence.topology.router_net_topo import RouterNetTopo


def run_experiment(alice_distance_m: int, target_pairs: int = 1000,
                   max_seconds: float = 100, seed: int = 0) -> float:
    """Return the simulated seconds needed to deliver the requested pairs."""
    # The BSA must lie between Alice and Bob; each run also needs a positive
    # pair target and a finite time limit.
    if not 0 <= alice_distance_m <= LINK_LENGTH_M:
        raise ValueError("Alice-to-BSA distance must be within the link")
    if target_pairs < 1 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("target_pairs and finite max_seconds must be positive")

    # SeQUeNCe stores these selections globally. Save them before choosing
    # matching Barrett-Kok protocols for both the routers (A) and the BSA (B).
    previous_formalism = QuantumManager.get_active_formalism()
    previous_a = EntanglementGenerationA.get_global_type()
    previous_b = EntanglementGenerationB.get_global_type()
    try:
        EntanglementGenerationA.set_global_type(BARRET_KOK)
        EntanglementGenerationB.set_global_type(BARRET_KOK)
        return _run_experiment(alice_distance_m, target_pairs, max_seconds, seed)
    finally:
        # Restore the caller's settings even if the simulation raises an error.
        EntanglementGenerationA.set_global_type(previous_a)
        EntanglementGenerationB.set_global_type(previous_b)
        QuantumManager.set_global_manager_formalism(previous_formalism)


def _run_experiment(alice_distance_m: int, target_pairs: int,
                    max_seconds: float, seed: int) -> float:
    # Moving the BSA changes the two arm lengths, but not their 20 km sum.
    bob_distance_m = LINK_LENGTH_M - alice_distance_m
    # SeQUeNCe measures time in picoseconds. The reservation starts after
    # the setup period and can run for at most max_seconds simulated seconds.
    end_time = START_TIME + int(max_seconds * SECOND)
    bsa_name = "BSM.alice.bob"

    # Explicit channels are needed because the topology's MIM connection
    # helper always places the BSA at the midpoint.
    config = {
        "stop_time": end_time,
        # Represent the quantum states as ket vectors, as in Experiment 1.
        "formalism": KET_VECTOR_FORMALISM,
        # Limit the excitation frequency of each memory to 1 GHz.
        "templates": {"router": {"MemoryArray": {"frequency": REPETITION_RATE_HZ}}},
        # Each router has one memory; the BSM node hosts the BSA. Separate
        # seeds make their random behavior reproducible for a given base seed.
        "nodes": [
            {"name": "alice", "type": "QuantumRouter", "memo_size": 1, "seed": seed, "template": "router"},
            {"name": "bob", "type": "QuantumRouter", "memo_size": 1, "seed": seed + 1, "template": "router"},
            {"name": bsa_name, "type": "BSMNode", "seed": seed + 2},
        ],
        # Photons travel from both memories to the BSA, with fiber loss
        # calculated separately for the length of each arm.
        "qchannels": [
            {"source": "alice", "destination": bsa_name, "distance": alice_distance_m,
             "attenuation": ATTENUATION_DB_PER_M},
            {"source": "bob", "destination": bsa_name, "distance": bob_distance_m,
             "attenuation": ATTENUATION_DB_PER_M},
        ],
        "cchannels": [],
        # The routers also exchange classical control messages directly
        # over the full 20 km link, regardless of the BSA's position.
        "cconnections": [{
            "node1": "alice", "node2": "bob", "distance": LINK_LENGTH_M,
            "delay": round(LINK_LENGTH_M / FIBER_SPEED_M_PER_PS),
        }],
    }

    # Add classical channels in both directions between each router and
    # the BSA. Their propagation delays depend on the corresponding arm.
    # At Alice's endpoint the local channel has zero distance and delay.
    for router, distance in (("alice", alice_distance_m), ("bob", bob_distance_m)):
        for source, destination in ((router, bsa_name), (bsa_name, router)):
            config["cchannels"].append({
                "source": source, "destination": destination, "distance": distance,
                "delay": round(distance / FIBER_SPEED_M_PER_PS),
            })

    # Construct the network, then set the quantum-channel transmission rate
    # and fiber speed before timeline.init() calculates propagation delays.
    topology = RouterNetTopo(config)
    for channel in topology.get_qchannels():
        channel.frequency = REPETITION_RATE_HZ
        channel.light_speed = FIBER_SPEED_M_PER_PS

    # Look up the two routers by name. Alice's application requests and counts
    # pairs; Bob's application consumes his half and releases his memory.
    timeline = topology.get_timeline()
    routers = {node.name: node for node in topology.get_nodes_by_type(RouterNetTopo.QUANTUM_ROUTER)}
    alice = CountingRequestApp(routers["alice"], target_pairs)
    RequestApp(routers["bob"])

    # Initialize the hardware and schedule a reservation for one memory.
    # CountingRequestApp stops the timeline when Alice receives the target.
    timeline.init()
    alice.start("bob", START_TIME, end_time, 1, TARGET_FIDELITY)
    timeline.run()

    # Do not report a completion time when the request was rejected or the
    # target was not reached before the reservation ended.
    if not alice.reservation_result:
        raise RuntimeError(f"Reservation was not approved at distance {alice_distance_m} m")
    if alice.completion_time is None:
        raise RuntimeError(
            f"Only {alice.memory_counter}/{target_pairs} pairs delivered at distance "
            f"{alice_distance_m} m within {max_seconds} simulated seconds"
        )
    # Exclude setup time and convert the elapsed picoseconds to seconds.
    return (alice.completion_time - START_TIME) / SECOND


def save_results_plot(results: list[tuple[int, int, int, float]], target_pairs: int,
                      output_path: Path) -> Path:
    bob_distances_km = [bob_km for _, bob_km, _, _ in results]
    generation_times = [seconds for _, _, _, seconds in results]
    plot_path = output_path.with_suffix(".png")

    figure, axis = plt.subplots()
    axis.plot(bob_distances_km, generation_times, marker="o")
    axis.set_xticks(bob_distances_km)
    axis.set_xlabel("Distance from node B [km]")
    axis.set_ylabel(f"Time to {target_pairs} Bell pairs [seconds]")
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


def main() -> None:
    # Ask once for settings shared by all BSA positions; Enter uses defaults.
    pairs = prompt_number("Bell pairs per run", 1000, int, lambda n: n > 0, "Enter a positive integer.")
    max_seconds = prompt_number(
        "Maximum simulated generation time (seconds)", 100.0, float,
        lambda n: math.isfinite(n) and n > 0, "Enter a positive finite number.",
    )
    seed = prompt_number("Base random seed", 0, int, lambda n: n >= 0, "Enter a non-negative integer.")
    output_name = input("Output CSV path [experiment2_results.csv]: ").strip()
    output_path = Path(output_name or "experiment2_results.csv")

    # Sweep d (Bob-to-BSA distance) from L/2 to L in 1 km steps. The
    # Alice-to-BSA distance is L-d, reaching zero at the Alice endpoint.
    # This endpoint still uses the timed, lossy MIM simulation above.
    results = []
    for bob_distance_m in range(LINK_LENGTH_M // 2, LINK_LENGTH_M + 1, 1000):
        alice_distance_m = LINK_LENGTH_M - bob_distance_m
        alice_km = alice_distance_m // 1000
        bob_km = bob_distance_m // 1000
        seconds = run_experiment(alice_distance_m, pairs, max_seconds, seed)
        results.append((alice_km, bob_km, pairs, seconds))
        print(
            f"Alice-BSA={alice_km:2d} km  Bob-BSA={bob_km:2d} km  "
            f"pairs={pairs}  simulated time={seconds:.9f} s",
            flush=True,
        )

    # Write one CSV row per position only after all simulations succeed.
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("alice_bsa_km", "bob_bsa_km", "bell_pairs", "generation_time_seconds"))
        writer.writerows(results)
    print(f"Results written to {output_path}")
    plot_path = save_results_plot(results, pairs, output_path)
    print(f"Plot written to {plot_path}")


if __name__ == "__main__":
    main()
