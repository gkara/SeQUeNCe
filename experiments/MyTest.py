from enum import Enum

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


class MessageType(Enum):
    ACK = "ack"

class AckMessage(Message):
    def __init__(self, photon_name: str):
        super().__init__(MessageType.ACK, "A")
        self.payload = photon_name


class SenderNode(Node):
    def __init__(self, name: str, timeline: Timeline) -> None:
        super().__init__(name, timeline)
        self.acknowledgments = []

    def receive_message(self, src: str, msg: Message) -> None:
        if msg.msg_type != MessageType.ACK:
            raise ValueError(f"Unexpected message type: {msg.msg_type}")
        if not self.acknowledgments:
            print(f"{self.name} received an acknowledgment from {src} for {msg.payload}")
        self.acknowledgments.append(msg.payload)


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
            state = pretty_ket(qubit.quantum_state.state).replace("\u27e9", ">")  # replace ⟩ with >
            print(f"1st photon, {qubit.name} before measurement: {state}")
        #print(f"{self.name} received a qubit from {src}: {qubit.quantum_state.state}")
        result = Photon.measure((KET0, KET1), qubit, self.get_generator())  # Measure the qubit in the computational basis
        if first_photon:
            print(f"1st photon, measurement result: {result}")
            state = pretty_ket(qubit.quantum_state.state).replace("\u27e9", ">")
            print(f"1st photon, {qubit.name} after measurement: {state}")
            second_result = Photon.measure((KET0, KET1), qubit, self.get_generator())
            print(f"1st photon, second measurement in the same basis: {second_result}")
            amplitude = 2**-0.5
            x_basis = ((amplitude, amplitude), (amplitude, -amplitude))
            x_result = Photon.measure(x_basis, qubit, self.get_generator())
            print(f"1st photon, X-basis measurement: {x_result}")
            state = pretty_ket(qubit.quantum_state.state).replace("\u27e9", ">")
            print(f"1st photon, state after X-basis measurement: {state}")
            final_result = Photon.measure((KET0, KET1), qubit, self.get_generator())
            print(f"1st photon, Z-basis measurement after X: {final_result}")
        #print(f"{self.name} measured the qubit in the computational basis: {result}")
        self.measurement_results.append(result)
        self.send_message(src, AckMessage(qubit.name))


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

print(f"Measured 0: {node_b.measurement_results.count(0)} times")
print(f"Measured 1: {node_b.measurement_results.count(1)} times")
received = len(node_b.measurement_results)
print(f"Sent: {num_trials}; received: {received}; lost: {num_trials - received}")
print(f"Acknowledgments received by A: {len(node_a.acknowledgments)}")
print(f"Channel loss: {channel.loss:.1%}")
expected_transmission_rate = 1 - channel.loss # channel.loss is the probability that a photon is lost
observed_transmission_rate = received / num_trials
print(f"Expected transmission rate: {expected_transmission_rate:.1%}")
print(f"Observed transmission rate: {observed_transmission_rate:.1%}")
observed_delay = node_b.transit_delays[0]     # The (arriving) photons all have the same 50 μs transit delay (distance / propagation speed)
print(f"Observed one-way delay: {observed_delay / 1e12:.6f} seconds")
print(f"Configured one-way delay: {channel.delay / 1e12:.6f} seconds")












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