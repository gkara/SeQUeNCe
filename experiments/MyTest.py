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


class MessageType(Enum):
    ACK = "ack"

class AckMessage(Message):
    def __init__(self, photon_name: str, measurement_result: int):
        super().__init__(MessageType.ACK, "A")
        self.payload = photon_name
        self.measurement_result = measurement_result


class SenderNode(Node):
    def __init__(self, name: str, timeline: Timeline) -> None:
        super().__init__(name, timeline)
        self.acknowledgments = []
        self.acknowledged_results = {}

    def receive_message(self, src: str, msg: Message) -> None:
        if not isinstance(msg, AckMessage) or msg.msg_type != MessageType.ACK:
            raise ValueError(f"Unexpected message type: {msg.msg_type}")
        if not self.acknowledgments:
            print(f"{self.name} received an acknowledgment from {src} for {msg.payload}")
        self.acknowledgments.append(msg.payload)
        self.acknowledged_results[msg.payload] = msg.measurement_result


class ReceiverNode(Node):
    def __init__(self, name: str, timeline: Timeline) -> None:
        super().__init__(name, timeline)
        self.measurement_results = []
        self.send_times = {}
        self.transit_delays = []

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
    a_result = Photon.measure((KET0, KET1), bell_a, node_a.get_generator())
    print(f"Bell-pair Z measurements: A = {a_result}, B = {b_result}")
else:
    print(f"{bell_b.name} was lost in the channel.")












# class ReceiverNode(Node):
#     def receive_qubit(self, src: str, qubit: Photon) -> None:
#         print(f"{self.name} received a qubit from {src}: {qubit.quantum_state.state}")
#         result = Photon.measure((KET0, KET1), qubit, self.get_generator())  # Measure the qubit in the computational basis
#         print(f"{self.name} measured the qubit in the computational basis: {result}")


# timeline = Timeline()
# node_a = Node("A", timeline)
# node_b = ReceiverNode("B", timeline)

# channel = QuantumChannel("A_to_B", timeline, attenuation=0, distance=1000)
# channel.set_ends(node_a, node_b.name)
# timeline.init()

# qubit = Photon("qubit_0", timeline, quantum_state=(2**-0.5, 2**-0.5))  # Τhe tuple contains the amplitudes for (|0>) and (|1>) states.
# send_process = Process(node_a, "send_qubit", [node_b.name, qubit])  # SeQUeNCe represents actions as processes that 
# timeline.schedule(Event(0, send_process))                           # can be scheduled in simulated time
# timeline.run()