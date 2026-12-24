from hashlib import sha256
from enum import Enum

from sequence.components.circuit import Circuit
from sequence.components.optical_channel import ClassicalChannel, QuantumChannel
from sequence.components.photon import Photon
from sequence.constants import KET0   # Computational basis state |0>
from sequence.constants import KET1   # Computational basis state |1>
from sequence.kernel.event import Event
from sequence.kernel.process import Process
from sequence.kernel.quantum_utils import pretty_ket
from sequence.kernel.timeline import Timeline
from sequence.message import Message
from sequence.topology.node import Node


def pretty_ket_binary(vector):
    """Format a qubit state with binary basis labels."""
    size = len(vector)
    if size < 2 or size & (size - 1):
        raise ValueError("A qubit state vector must have a power-of-two length of at least 2")

    num_qubits = size.bit_length() - 1
    text = pretty_ket(vector)
    for index in range(size):
        text = text.replace(f"|{index}\u27e9", f"|{index:0{num_qubits}b}>")
    return text


def toeplitz_hash(bits: list[int], seed: list[int], output_length: int) -> list[int]:
    """Compress bits with a Toeplitz matrix over binary arithmetic."""
    if not bits or not 1 <= output_length <= len(bits):
        raise ValueError("Output length must be between 1 and the input bit length")
    if any(bit not in (0, 1) for bit in bits + seed):
        raise ValueError("Toeplitz hashing requires binary input and seed values")
    if len(seed) != len(bits) + output_length - 1:
        raise ValueError("Toeplitz seed length must be input length + output length - 1")

    output = []
    for row in range(output_length):
        parity = 0
        for column, bit in enumerate(bits):
            parity ^= bit & seed[row - column + len(bits) - 1]
        output.append(parity)
    return output


def key_confirmation_tag(key: list[int], tag_length: int = 8) -> str:
    """Create a short teaching tag; this is not an authenticated MAC."""
    if not key or not 1 <= tag_length <= 256:
        raise ValueError("A non-empty key and tag length from 1 to 256 are required")
    key_text = "".join(str(bit) for bit in key)
    digest_bits = "".join(f"{byte:08b}" for byte in sha256(key_text.encode("ascii")).digest())
    return digest_bits[:tag_length]


class MessageType(Enum):
    ACK = "ack"
    BASIS_ANNOUNCEMENT = "basis_announcement"
    MATCHING_ROUNDS = "matching_rounds"
    TEST_BIT_ANNOUNCEMENT = "test_bit_announcement"
    TEST_BIT_RESPONSE = "test_bit_response"
    PARITY_ANNOUNCEMENT = "parity_announcement"
    MISMATCHED_BLOCKS = "mismatched_blocks"
    PARITY_QUERY = "parity_query"
    PARITY_QUERY_RESPONSE = "parity_query_response"
    CORRECT_BIT = "correct_bit"
    TOEPLITZ_SEED = "toeplitz_seed"
    KEY_CONFIRMATION_TAG = "key_confirmation_tag"

class AckMessage(Message):
    def __init__(self, photon_name: str, measurement_result: int):
        super().__init__(MessageType.ACK, "A")
        self.payload = photon_name
        self.measurement_result = measurement_result

class BasisAnnouncement(Message):
    def __init__(self, bases: list[int]):
        super().__init__(MessageType.BASIS_ANNOUNCEMENT, "B")
        self.payload = bases

class MatchingRoundsMessage(Message):
    def __init__(self, matching_indices: list[int]):
        super().__init__(MessageType.MATCHING_ROUNDS, "A")
        self.payload = matching_indices

class TestBitAnnouncement(Message):
    def __init__(self, round_index: int, bit: int):
        super().__init__(MessageType.TEST_BIT_ANNOUNCEMENT, "B")
        self.round_index = round_index
        self.bit = bit

class TestBitResponse(Message):
    def __init__(self, round_index: int, bit: int):
        super().__init__(MessageType.TEST_BIT_RESPONSE, "A")
        self.round_index = round_index
        self.bit = bit

class ParityAnnouncement(Message):
    def __init__(self, round_indices: list[int], block_size: int, parities: list[int]):
        super().__init__(MessageType.PARITY_ANNOUNCEMENT, "B")
        self.round_indices = round_indices
        self.block_size = block_size
        self.parities = parities

class MismatchedBlocksMessage(Message):
    def __init__(self, block_indices: list[int]):
        super().__init__(MessageType.MISMATCHED_BLOCKS, "A")
        self.payload = block_indices

class ParityQuery(Message):
    def __init__(self, query_id: int, round_indices: list[int]):
        super().__init__(MessageType.PARITY_QUERY, "B")
        self.query_id = query_id
        self.round_indices = round_indices

class ParityQueryResponse(Message):
    def __init__(self, query_id: int, parity: int):
        super().__init__(MessageType.PARITY_QUERY_RESPONSE, "A")
        self.query_id = query_id
        self.parity = parity

class CorrectBitMessage(Message):
    def __init__(self, round_index: int):
        super().__init__(MessageType.CORRECT_BIT, "B")
        self.round_index = round_index

class ToeplitzSeedMessage(Message):
    def __init__(self, round_indices: list[int], output_length: int, seed: list[int]):
        super().__init__(MessageType.TOEPLITZ_SEED, "B")
        self.round_indices = round_indices
        self.output_length = output_length
        self.seed = seed

class KeyConfirmationTag(Message):
    def __init__(self, tag: str):
        super().__init__(MessageType.KEY_CONFIRMATION_TAG, "A")
        self.tag = tag


class SenderNode(Node):
    def __init__(self, name: str, timeline: Timeline) -> None:
        super().__init__(name, timeline)
        self.acknowledgments = []
        self.acknowledged_results = {}
        self.sifted_round_indices = []
        self.test_bits_a = {}
        self.test_bit_errors = {}
        self.mismatched_blocks = None
        self.parity_query_responses = {}
        self.privacy_amplified_key = None
        self.key_confirmed = None

    def receive_message(self, src: str, msg: Message) -> None:
        if isinstance(msg, AckMessage) and msg.msg_type == MessageType.ACK:
            if not self.acknowledgments:
                print(f"{self.name} received an acknowledgment from {src} for {msg.payload}")
            self.acknowledgments.append(msg.payload)
            self.acknowledged_results[msg.payload] = msg.measurement_result
        elif isinstance(msg, MatchingRoundsMessage) and msg.msg_type == MessageType.MATCHING_ROUNDS:
            self.sifted_round_indices = msg.payload
            print(f"A received the kept round numbers from {src}: {self.sifted_round_indices}")
        elif isinstance(msg, TestBitResponse) and msg.msg_type == MessageType.TEST_BIT_RESPONSE:
            if msg.round_index not in self.test_bits_a:
                raise ValueError("Test-bit response refers to an unexpected round")
            self.test_bit_errors[msg.round_index] = self.test_bits_a[msg.round_index] != msg.bit
            print(f"A received B's publicly revealed test bit for round {msg.round_index}: {msg.bit}")
            print(f"Test-bit comparison: {'error' if self.test_bit_errors[msg.round_index] else 'match'}")
        elif isinstance(msg, MismatchedBlocksMessage) and msg.msg_type == MessageType.MISMATCHED_BLOCKS:
            self.mismatched_blocks = msg.payload
            print(f"A received mismatched block indices from {src}: {self.mismatched_blocks}")
        elif isinstance(msg, ParityQueryResponse) and msg.msg_type == MessageType.PARITY_QUERY_RESPONSE:
            if msg.query_id in self.parity_query_responses:
                raise ValueError("Duplicate parity-query response")
            self.parity_query_responses[msg.query_id] = msg.parity
        elif isinstance(msg, KeyConfirmationTag) and msg.msg_type == MessageType.KEY_CONFIRMATION_TAG:
            if self.privacy_amplified_key is None:
                raise RuntimeError("Alice has no compressed key to confirm")
            self.key_confirmed = msg.tag == key_confirmation_tag(self.privacy_amplified_key)
            print(f"A compared B's confirmation tag: {'match' if self.key_confirmed else 'mismatch'}")
        else:
            raise ValueError(f"Unexpected message type: {msg.msg_type}")


class ReceiverNode(Node):
    def __init__(self, name: str, timeline: Timeline) -> None:
        super().__init__(name, timeline)
        self.measurement_results = []
        self.send_times = {}
        self.transit_delays = []
        self.sifting_bases = []
        self.sifting_results = []
        self.matching_basis_indices = []
        self.candidate_round_indices = []
        self.corrected_round_indices = []
        self.privacy_amplified_key = None
        self.key_confirmed = None

    def receive_message(self, src: str, msg: Message) -> None:
        if isinstance(msg, BasisAnnouncement) and msg.msg_type == MessageType.BASIS_ANNOUNCEMENT:
            if len(msg.payload) != len(self.sifting_bases):
                raise ValueError("Basis announcement length does not match B's measurement rounds")

            self.matching_basis_indices = [
                index for index, a_basis in enumerate(msg.payload)
                if a_basis == self.sifting_bases[index]
            ]
            print(f"B received A's basis announcement; matching rounds: {self.matching_basis_indices}")
            self.send_message(src, MatchingRoundsMessage(self.matching_basis_indices))
        elif isinstance(msg, TestBitAnnouncement) and msg.msg_type == MessageType.TEST_BIT_ANNOUNCEMENT:
            if msg.round_index not in self.matching_basis_indices:
                raise ValueError("Test bit must come from a round kept during basis sifting")
            print(f"B received A's publicly revealed test bit for round {msg.round_index}: {msg.bit}")
            self.send_message(src, TestBitResponse(msg.round_index, self.sifting_results[msg.round_index]))
        elif isinstance(msg, ParityAnnouncement) and msg.msg_type == MessageType.PARITY_ANNOUNCEMENT:
            if msg.block_size < 1:
                raise ValueError("Parity block size must be positive")
            if any(index not in self.matching_basis_indices for index in msg.round_indices):
                raise ValueError("Parity announcement includes a round not kept during basis sifting")
            self.candidate_round_indices = msg.round_indices

            b_parities = []
            for start in range(0, len(msg.round_indices), msg.block_size):
                parity = 0
                for index in msg.round_indices[start:start + msg.block_size]:
                    parity ^= self.sifting_results[index]
                b_parities.append(parity)
            if len(b_parities) != len(msg.parities):
                raise ValueError("Parity announcement does not match the candidate block count")

            mismatched_blocks = [
                block_index for block_index, (a_parity, b_parity) in enumerate(zip(msg.parities, b_parities))
                if a_parity != b_parity
            ]
            print(f"B compared Alice's block parities; mismatched blocks: {mismatched_blocks}")
            self.send_message(src, MismatchedBlocksMessage(mismatched_blocks))
        elif isinstance(msg, ParityQuery) and msg.msg_type == MessageType.PARITY_QUERY:
            if not msg.round_indices or any(index not in self.candidate_round_indices for index in msg.round_indices):
                raise ValueError("Parity query includes rounds outside the candidate key")
            parity = 0
            for index in msg.round_indices:
                parity ^= self.sifting_results[index]
            self.send_message(src, ParityQueryResponse(msg.query_id, parity))
        elif isinstance(msg, CorrectBitMessage) and msg.msg_type == MessageType.CORRECT_BIT:
            if msg.round_index not in self.candidate_round_indices:
                raise ValueError("Cannot correct a bit outside the candidate key")
            self.sifting_results[msg.round_index] ^= 1
            self.corrected_round_indices.append(msg.round_index)
            print(f"B corrected its candidate bit at round {msg.round_index}")
        elif isinstance(msg, ToeplitzSeedMessage) and msg.msg_type == MessageType.TOEPLITZ_SEED:
            if set(msg.round_indices) != set(self.candidate_round_indices):
                raise ValueError("Hash seed announcement does not match B's candidate rounds")
            candidate_bits = [self.sifting_results[index] for index in msg.round_indices]
            self.privacy_amplified_key = toeplitz_hash(
                candidate_bits, msg.seed, msg.output_length
            )
            print(f"B independently compressed its candidate bits to {len(self.privacy_amplified_key)} bits")
        elif isinstance(msg, KeyConfirmationTag) and msg.msg_type == MessageType.KEY_CONFIRMATION_TAG:
            if self.privacy_amplified_key is None:
                raise RuntimeError("Bob has no compressed key to confirm")
            self.key_confirmed = msg.tag == key_confirmation_tag(self.privacy_amplified_key)
            print(f"B compared A's confirmation tag: {'match' if self.key_confirmed else 'mismatch'}")
            self.send_message(src, KeyConfirmationTag(key_confirmation_tag(self.privacy_amplified_key)))
        else:
            raise ValueError(f"Unexpected message type: {msg.msg_type}")

    def receive_qubit(self, src: str, qubit: Photon) -> None:
        self.transit_delays.append(self.timeline.now() - self.send_times[qubit.name])
        first_photon = not self.measurement_results # This is true only for the first photon received.
        if first_photon:
            state = pretty_ket_binary(qubit.quantum_state.state)
            print(f"1st photon, {qubit.name} before measurement: {state}")
        #print(f"{self.name} received a qubit from {src}: {qubit.quantum_state.state}")
        result = Photon.measure((KET0, KET1), qubit, self.get_generator())  # Measure the qubit in the computational basis
        if first_photon:
            print(f"1st photon, measurement result: {result}")
            state = pretty_ket_binary(qubit.quantum_state.state)
            print(f"1st photon, {qubit.name} after measurement: {state}")
            second_result = Photon.measure((KET0, KET1), qubit, self.get_generator())
            print(f"1st photon, second measurement in the same basis: {second_result}")
            amplitude = 2**-0.5
            x_basis = ((amplitude, amplitude), (amplitude, -amplitude))
            x_result = Photon.measure(x_basis, qubit, self.get_generator())
            print(f"1st photon, X-basis measurement: {x_result}")
            state = pretty_ket_binary(qubit.quantum_state.state)
            print(f"1st photon, state after X-basis measurement: {state}")
            final_result = Photon.measure((KET0, KET1), qubit, self.get_generator())
            print(f"1st photon, Z-basis measurement after X: {final_result} \n")
        #print(f"{self.name} measured the qubit in the computational basis: {result}")
        self.measurement_results.append(result)
        self.send_message(src, AckMessage(qubit.name, result))


timeline = Timeline()
node_a = SenderNode("A", timeline)
node_a.set_seed(2)  # Makes the channel-loss outcomes repeatable. Non-repeatable = datetime.now().microsecond
node_b = ReceiverNode("B", timeline)
node_b.set_seed(1)  # Makes the measurement sequence repeatable.

# 0.2 dB/km = 0.0002 dB/m; over 10 km, the per-photon arrival probability is 63.1%.
channel = QuantumChannel("A_to_B", timeline, attenuation=0.0002, distance=10_000)
channel.set_ends(node_a, node_b.name)

classical_channel = ClassicalChannel("B_to_A", timeline, distance=10_000)
classical_channel.set_ends(node_b, node_a.name)
classical_channel_a_to_b = ClassicalChannel("A_to_B_classical", timeline, distance=10_000)
classical_channel_a_to_b.set_ends(node_a, node_b.name)

timeline.init()

num_trials = 1000  # More trials give a more stable estimate of the arrival probability.

for trial in range(num_trials):
    # Each photon is a fresh |+> state, measured independently at B.
    qubit = Photon(f"qubit_{trial}", timeline, quantum_state=(2**-0.5, 2**-0.5))  # Τhe tuple contains the amplitudes for (|0>) and (|1>) states.
    send_process = Process(node_a, "send_qubit", [node_b.name, qubit])  # SeQUeNCe represents actions as processes that
    send_time = node_a.schedule_qubit(node_b.name, timeline.now())
    node_b.send_times[qubit.name] = send_time
    timeline.schedule(Event(send_time, send_process))  # Schedule at the channel's next available time slot. Channel’s default frequency is 80 MHz.

timeline.run()

# Print the measurement results and transmission statistics for the quantum channel.
print(f"Acknowledgments received by A: {len(node_a.acknowledgments)} \n")
print(f"Measured 0: {node_b.measurement_results.count(0)} times")
print(f"Measured 1: {node_b.measurement_results.count(1)} times")
received = len(node_b.measurement_results)
print(f"Sent: {num_trials}; received: {received}; lost: {num_trials - received}")
print(f"Channel loss: {channel.loss:.1%}")
expected_transmission_rate = 1 - channel.loss # channel.loss is the probability that a photon is lost
observed_transmission_rate = received / num_trials
print(f"Expected transmission rate: {expected_transmission_rate:.1%}")
print(f"Observed transmission rate: {observed_transmission_rate:.1%}")
observed_delay = node_b.transit_delays[0]     # The (arriving) photons all have the same 50 μs transit delay (distance / propagation speed)
print(f"Observed one-way delay: {observed_delay / 1e12:.6f} seconds")
print(f"Configured one-way delay: {channel.delay / 1e12:.6f} seconds \n")


# Create two local photons whose states are tracked by the quantum manager (use_qm=True).
bell_a = Photon("bell_a", timeline, use_qm=True)
bell_b = Photon("bell_b", timeline, use_qm=True)
bell_circuit = Circuit(2)
bell_circuit.h(0)         # Hadamard gate on qubit 0
bell_circuit.cx(0, 1)     # CNOT gate with qubit 0 as control and qubit 1 as target
timeline.quantum_manager.run_circuit(bell_circuit, [bell_a.quantum_state, bell_b.quantum_state])
bell_state = timeline.quantum_manager.get(bell_a.quantum_state).state
print(f"Bell pair joint state: {pretty_ket_binary(bell_state)}")


# Schedule one half of the Bell pair for transmission to B.
send_time = node_a.schedule_qubit(node_b.name, timeline.now())
node_b.send_times[bell_b.name] = send_time
timeline.schedule(Event(send_time, Process(node_a, "send_qubit", [node_b.name, bell_b])))
timeline.run()  # Rerun the timeline to process the new scheduled events (since the first run already finished)

if bell_b.name in node_a.acknowledgments:
    print(f"{bell_b.name} arrived at B and was measured.")
    b_result = node_a.acknowledged_results[bell_b.name] # Read the message data instead of accessing B’s list directly.
    a_state = timeline.quantum_manager.get(bell_a.quantum_state).state  # Read A's simulated quantum state after B's measurement (simulated inspection, a real node cannot access this directly due to actual collapse)
    print(f"A's simulated state after B's measurement: {pretty_ket_binary(a_state)}")
    a_result = Photon.measure((KET0, KET1), bell_a, node_a.get_generator())
    print(f"Bell-pair Z measurements: A = {a_result}, B = {b_result}\n")
else:
    print(f"{bell_b.name} was lost in the channel.\n")


# Prepare independent pairs for future transmission trials.
bell_pairs = []
for index in range(10):
    photon_a = Photon(f"pair_{index}_a", timeline, location=node_a, use_qm=True)
    photon_b = Photon(f"pair_{index}_b", timeline, location=node_a, use_qm=True)
    timeline.quantum_manager.run_circuit(bell_circuit, [photon_a.quantum_state, photon_b.quantum_state])
    bell_pairs.append((photon_a, photon_b))

print(f"Prepared {len(bell_pairs)} Bell pairs at A.")

# Schedule each pair's B photon; A retains the other photon.
for photon_a, photon_b in bell_pairs:
    send_time = node_a.schedule_qubit(node_b.name, timeline.now())
    node_b.send_times[photon_b.name] = send_time
    timeline.schedule(Event(send_time, Process(node_a, "send_qubit", [node_b.name, photon_b]))) # Send B photon to node B

timeline.run()
arrived = sum(photon_b.name in node_a.acknowledgments for photon_a, photon_b in bell_pairs)
print(f"Bell photons received by B: {arrived} out of {len(bell_pairs)}") # We have channel loss, because one photon of the pair was sent through the quantum channel.

# Compare A's measurement with the result B sent in its acknowledgment.
matches = 0
for photon_a, photon_b in bell_pairs:
    if photon_b.name in node_a.acknowledged_results:
        b_result = node_a.acknowledged_results[photon_b.name]
        a_result = Photon.measure((KET0, KET1), photon_a, node_a.get_generator()) # Measure A's photon in the Z basis.
        print(f"{photon_b.name}: A = {a_result}, B = {b_result}")
        if a_result == b_result:
            matches += 1

print(f"Matching measurements: {matches} out of {arrived}\n")


# For a quantum-manager photon, apply H before measuring in Z to measure in X.
x_measurement = Circuit(1)
x_measurement.h(0)  # Applying H before Z is equivalent to an X-basis measurement.
measurement_bit_flip = Circuit(1)
measurement_bit_flip.x(0)
bit_flip_probability = 0.05  # Set to 0 for an ideal run; increase to introduce more measurement errors.
max_sample_error_rate = 0.20  # Illustrative threshold for this toy simulation, not a security guarantee.

# Compare different measurement bases: A measures in Z, while B measures in X.
# Fresh pairs are used because each measurement changes the quantum state.
mixed_basis_matches = 0
for index in range(10):
    mixed_photon_a = Photon(f"mixed_pair_{index}_a", timeline, use_qm=True)
    mixed_photon_b = Photon(f"mixed_pair_{index}_b", timeline, use_qm=True)
    timeline.quantum_manager.run_circuit(bell_circuit, [mixed_photon_a.quantum_state, mixed_photon_b.quantum_state])
    timeline.quantum_manager.run_circuit(x_measurement, [mixed_photon_b.quantum_state])
    a_result = Photon.measure((KET0, KET1), mixed_photon_a, node_a.get_generator())  # Z-basis result: 0 or 1.
    b_result = Photon.measure((KET0, KET1), mixed_photon_b, node_b.get_generator())  # X-basis result: 0 means |+>, 1 means |->.
    print(f"Mixed-basis pair {index}: A (Z) = {a_result}, B (X) = {b_result}")
    if a_result == b_result:
        mixed_basis_matches += 1

print(f"Matching mixed-basis results: {mixed_basis_matches} out of 10\n")


# Each side randomly chooses Z or X for every pair; record the choices locally.
a_basis_choices = []
a_sifting_results = []
bit_flip_applied = []
node_b.sifting_bases.clear()
node_b.sifting_results.clear()
num_sifting_pairs = 100
for index in range(num_sifting_pairs):
    pair_a = Photon(f"sift_pair_{index}_a", timeline, use_qm=True)
    pair_b = Photon(f"sift_pair_{index}_b", timeline, use_qm=True)
    timeline.quantum_manager.run_circuit(bell_circuit, [pair_a.quantum_state, pair_b.quantum_state])

    a_basis = node_a.get_generator().integers(2)  # 0 selects Z; 1 selects X.
    b_basis = node_b.get_generator().integers(2)
    a_basis_choices.append(a_basis)
    node_b.sifting_bases.append(b_basis)
    if a_basis == 1:
        timeline.quantum_manager.run_circuit(x_measurement, [pair_a.quantum_state])
    if b_basis == 1:
        timeline.quantum_manager.run_circuit(x_measurement, [pair_b.quantum_state])

    # Apply X after basis selection so it flips B's measured 0/1 result in either basis.
    flipped = node_b.get_generator().random() < bit_flip_probability
    if flipped:
        timeline.quantum_manager.run_circuit(measurement_bit_flip, [pair_b.quantum_state])
    bit_flip_applied.append(flipped)

    a_result = Photon.measure((KET0, KET1), pair_a, node_a.get_generator())
    b_result = Photon.measure((KET0, KET1), pair_b, node_b.get_generator())
    a_sifting_results.append(a_result)
    node_b.sifting_results.append(b_result)

# A publicly announces only her basis choices; the actual measurement outcomes stay private.
node_a.send_message(node_b.name, BasisAnnouncement(a_basis_choices))
timeline.run()

print(f"A and B keep {len(node_a.sifted_round_indices)} out of {num_sifting_pairs} rounds after sifting.")
injected_sifted_errors = sum(bit_flip_applied[index] for index in node_a.sifted_round_indices)
print(f"Simulation ground truth: {injected_sifted_errors} bit flips occurred in kept rounds.")

# Reveal a random sample of kept bits to estimate errors; remove those bits from the candidate key.
if node_a.sifted_round_indices:
    sample_size = max(1, len(node_a.sifted_round_indices) // 5)
    test_rounds = [
        int(index) for index in node_a.get_generator().choice(
            node_a.sifted_round_indices, size=sample_size, replace=False
        )
    ]
    node_a.test_bits_a = {index: a_sifting_results[index] for index in test_rounds}
    for round_index, bit in node_a.test_bits_a.items():
        node_a.send_message(node_b.name, TestBitAnnouncement(round_index, bit))
    timeline.run()
    if len(node_a.test_bit_errors) != sample_size:
        raise RuntimeError("Not all test-bit responses were received")

    candidate_rounds = [
        round_index for round_index in node_a.sifted_round_indices
        if round_index not in node_a.test_bits_a
    ]
    candidate_a_bits = [a_sifting_results[index] for index in candidate_rounds]
    candidate_b_bits = [node_b.sifting_results[index] for index in candidate_rounds]
    error_rate = sum(node_a.test_bit_errors.values()) / sample_size
    print(f"Tested {sample_size} bits; estimated error rate: {error_rate:.1%}")
    if error_rate > max_sample_error_rate:
        print(f"Estimate exceeds the {max_sample_error_rate:.0%} threshold; abort and do not use the candidate bits.\n")
    else:
        print("Estimate is below the threshold; compare public block parities as a first reconciliation check.")
        print(f"A's remaining candidate bits: {candidate_a_bits}")
        print(f"B's remaining candidate bits: {candidate_b_bits}\n")

        # Alice announces each block's parity, not its individual bits.
        parity_block_size = 4
        a_bits_by_round = dict(zip(candidate_rounds, candidate_a_bits))
        query_counter = [0]
        node_b.corrected_round_indices.clear()

        def reconcile_parity_pass(round_order: list[int], pass_number: int) -> list[int]:
            a_block_parities = []
            for start in range(0, len(round_order), parity_block_size):
                parity = 0
                for round_index in round_order[start:start + parity_block_size]:
                    parity ^= a_bits_by_round[round_index]
                a_block_parities.append(parity)

            node_a.mismatched_blocks = None
            node_a.send_message(
                node_b.name,
                ParityAnnouncement(round_order, parity_block_size, a_block_parities),
            )
            timeline.run()
            if node_a.mismatched_blocks is None:
                raise RuntimeError(f"Parity response for pass {pass_number} was not received")
            mismatched_blocks = node_a.mismatched_blocks
            print(f"Pass {pass_number}: parity check flagged blocks {mismatched_blocks}")

            # Compare left-half parities until each flagged block's differing bit is located.
            for block_index in mismatched_blocks:
                start = block_index * parity_block_size
                active_rounds = round_order[start:start + parity_block_size]
                while len(active_rounds) > 1:
                    midpoint = len(active_rounds) // 2
                    left_half = active_rounds[:midpoint]
                    a_left_parity = 0
                    for round_index in left_half:
                        a_left_parity ^= a_bits_by_round[round_index]

                    query_counter[0] += 1
                    query_id = query_counter[0]
                    node_a.send_message(node_b.name, ParityQuery(query_id, left_half))
                    timeline.run()
                    if query_id not in node_a.parity_query_responses:
                        raise RuntimeError(f"Parity response {query_id} was not received")
                    b_left_parity = node_a.parity_query_responses.pop(query_id)
                    active_rounds = left_half if a_left_parity != b_left_parity else active_rounds[midpoint:]

                if not active_rounds:
                    raise RuntimeError(f"Could not locate an error in block {block_index}")
                error_round = active_rounds[0]
                print(f"A located a differing bit at round {error_round} in block {block_index}.")
                node_a.send_message(node_b.name, CorrectBitMessage(error_round))
                timeline.run()

            # Recheck the same boundaries after correcting the located bits.
            node_a.mismatched_blocks = None
            node_a.send_message(
                node_b.name,
                ParityAnnouncement(round_order, parity_block_size, a_block_parities),
            )
            timeline.run()
            if node_a.mismatched_blocks is None:
                raise RuntimeError(f"Post-correction parity response for pass {pass_number} was not received")
            return node_a.mismatched_blocks

        first_pass_mismatches = reconcile_parity_pass(candidate_rounds, 1)
        # A fresh permutation changes block boundaries and can expose some even-error blocks.
        shuffled_rounds = [
            int(index) for index in node_a.get_generator().permutation(candidate_rounds)
        ]
        second_pass_mismatches = reconcile_parity_pass(shuffled_rounds, 2)
        print(f"Corrected rounds: {node_b.corrected_round_indices}")
        print(f"Blocks still flagged: pass 1={first_pass_mismatches}, pass 2={second_pass_mismatches}\n")

        if second_pass_mismatches:
            print("Parity mismatches remain; skip privacy amplification until reconciliation continues.\n")
        elif len(candidate_a_bits) < 2:
            print("Too few candidate bits remain for this compression demonstration.\n")
        else:
            # Use a public random Toeplitz seed to compress both corrected candidate strings.
            privacy_key_length = len(candidate_a_bits) // 2
            toeplitz_seed = [
                int(bit) for bit in node_a.get_generator().integers(
                    0, 2, size=len(candidate_a_bits) + privacy_key_length - 1
                )
            ]
            node_a.privacy_amplified_key = toeplitz_hash(
                candidate_a_bits, toeplitz_seed, privacy_key_length
            )
            node_a.send_message(
                node_b.name,
                ToeplitzSeedMessage(candidate_rounds, privacy_key_length, toeplitz_seed),
            )
            timeline.run()
            if node_b.privacy_amplified_key is None:
                raise RuntimeError("Bob did not compute the compressed key")
            print(
                f"Toeplitz compression reduced {len(candidate_a_bits)} candidate bits "
                f"to {len(node_a.privacy_amplified_key)} bits for each side.\n"
            )

            # Exchange only short tags derived from the compressed keys, never the keys themselves.
            tag_length = 8
            node_a.send_message(
                node_b.name,
                KeyConfirmationTag(key_confirmation_tag(node_a.privacy_amplified_key, tag_length)),
            )
            timeline.run()
            if node_a.key_confirmed is None or node_b.key_confirmed is None:
                raise RuntimeError("Key-confirmation exchange did not complete")
            print(f"Final key confirmation: {'both tags match' if node_a.key_confirmed and node_b.key_confirmed else 'keys differ'}")
            print(f"An {tag_length}-bit tag can falsely match with probability 1 in {2**tag_length} for unrelated keys.\n")
else:
    print("No sifted rounds are available for an error-rate sample.\n")
