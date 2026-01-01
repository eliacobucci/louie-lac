#!/usr/bin/env python3
"""
Louie IAC: Interactive Activation & Competition Language System
==============================================================

Upgraded Louie with explicit IAC dynamics from Huey's cascade system:
- Signed states activation (tanh) for true neural inhibition
- Leak/mixing dynamics for gradual signal integration
- Natural decay for realistic neural behavior
- Competition between concepts through lateral inhibition
- Fire-once neurons with delayed propagation
- Hebbian learning that builds inertial mass

This is a Hebbian learner that accumulates cross-situational experience.
"""

import streamlit as st
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import time
import sys
import os

# Import Huey's core IAC system
try:
    from huey_time import HueyTime, HueyTimeConfig, build_vocab
    from huey_activation_cascade import HueyActivationCascade, create_cascade_interface
except ImportError:
    st.error("❌ Cannot import Huey components. Ensure huey_time.py and huey_activation_cascade.py are available.")
    st.stop()


class LouieIAC:
    """
    Louie with explicit Interactive Activation & Competition dynamics.

    IAC Features:
    - Signed states: Symmetric activation (tanh) enabling true inhibition
    - Leak/mixing: Gradual integration of new signals with existing state
    - Natural decay: Realistic neural signal fading
    - Competition: Lateral inhibition between concepts
    - Fire-once: Neurons fire once when crossing threshold
    - Delays: Connection strength determines signal propagation delay
    """

    def __init__(self):
        self.network = None
        self.cascade_system = None
        self.conversation_history = []

        # IAC parameters (exposed for user control)
        self.natural_decay_rate = 0.8      # Neurons retain 80% activation per step
        self.leak_lambda = 0.2              # Leak/mixing rate (20% new, 80% old)
        self.signal_scale = 0.1             # Signal strength scaling
        self.delay_constant = 2.0           # For delay = k / connection_strength
        self.dead_zone_theta = 1e-6         # Hard cutoff for tiny activations
        self.activation_threshold = 0.01    # Minimum to consider "active"
        self.max_cascade_steps = 50         # Maximum propagation steps

        print(f"🧬 Louie IAC initialized")
        print(f"   Natural decay: {self.natural_decay_rate}")
        print(f"   Leak/mixing λ: {self.leak_lambda}")
        print(f"   Signal scale: {self.signal_scale}")
        print(f"   Activation threshold: {self.activation_threshold}")

    def initialize_network(self, text_data: str) -> Tuple[bool, str]:
        """Initialize Hebbian network from text data."""
        try:
            # Process text through Huey's Hebbian system
            words = text_data.lower().split()
            vocab = build_vocab(words)

            if len(vocab) < 3:
                return False, "Need at least 3 unique words for network initialization"

            # Create Huey instance with Hebbian learning
            config = HueyTimeConfig(vocab)
            self.network = HueyTime(config)
            self.network.update_doc(words)  # Hebbian learning from initial data

            # Add mappings for cascade system
            self.network.neuron_to_word = {idx: word for word, idx in vocab.items()}
            self.network.word_to_neuron = vocab

            # Build connection data from Hebbian weights
            W = self.network.export_W(copy=True)
            if W is not None:
                self.network.inertial_mass = {}
                # Convert weight matrix to connection dictionary
                for i in range(W.shape[0]):
                    for j in range(W.shape[1]):
                        if abs(W[i, j]) > 1e-6:  # Only store non-zero connections
                            self.network.inertial_mass[(i, j)] = abs(W[i, j])
            else:
                return False, "Could not generate connection matrix"

            # Initialize IAC cascade system with explicit parameters
            self.cascade_system = HueyActivationCascade(
                network=self.network,
                activation_threshold=self.activation_threshold,
                max_cascade_steps=self.max_cascade_steps
            )

            # Override cascade system parameters with Louie's IAC settings
            self.cascade_system.natural_decay_rate = self.natural_decay_rate
            self.cascade_system.signal_scale = self.signal_scale
            self.cascade_system.delay_constant = self.delay_constant
            self.cascade_system.dead_zone_theta = self.dead_zone_theta

            return True, f"Network initialized with {len(vocab)} concepts (Hebbian IAC)"

        except Exception as e:
            return False, f"Initialization error: {str(e)}"

    def text_to_concepts(self, text: str) -> List[str]:
        """Convert input text to network concepts."""
        if not self.network:
            return []

        # Clean text: remove punctuation and split
        import re
        clean_text = re.sub(r'[^\w\s]', ' ', text.lower())
        words = clean_text.split()
        concepts = []

        for word in words:
            if word in self.network.word_to_neuron:
                concepts.append(word)

        return concepts

    def run_iac_cascade(self,
                       input_concepts: List[str],
                       target_concept: str = None,
                       input_strength: float = 0.8) -> List:
        """
        Run IAC cascade with explicit dynamics.

        Returns cascade steps showing:
        - Signed states (positive and negative activations)
        - Temporal progression
        - Competition dynamics
        - Leak/mixing effects
        """
        if not self.cascade_system or not input_concepts:
            return []

        # Default target to first concept
        if not target_concept:
            target_concept = input_concepts[0]

        # Ensure target is valid
        if target_concept not in self.network.word_to_neuron:
            target_concept = input_concepts[0]

        print(f"\n🧠 IAC CASCADE: {input_concepts} → {target_concept}")
        print(f"   Decay: {self.natural_decay_rate}, Leak: {self.leak_lambda}")
        print(f"   Threshold: {self.activation_threshold}, Max steps: {self.max_cascade_steps}")

        # Run cascade with IAC dynamics
        cascade_steps = self.cascade_system.run_cascade(
            input_concepts=input_concepts,
            target_concept=target_concept,
            input_strength=input_strength
        )

        # Analyze signed states in results
        if cascade_steps:
            final_step = cascade_steps[-1]
            positive_count = sum(1 for a in final_step.activations.values() if a > 0)
            negative_count = sum(1 for a in final_step.activations.values() if a < 0)
            zero_count = sum(1 for a in final_step.activations.values() if a == 0)

            print(f"🔬 SIGNED STATES RESULT:")
            print(f"   Positive: {positive_count}, Negative: {negative_count}, Zero: {zero_count}")

        return cascade_steps

    def cascade_to_text(self,
                       input_concepts: List[str],
                       target_concept: str = None,
                       max_concepts: int = 6,
                       threshold: float = None) -> Tuple[str, str]:
        """
        Run IAC cascade and convert temporal activation to text.

        Returns:
            (response_text, debug_info)
        """
        if threshold is None:
            threshold = self.activation_threshold

        debug_info = []
        debug_info.append(f"🧠 IAC Cascade: {input_concepts} → {target_concept}")

        # Run IAC cascade
        cascade_steps = self.run_iac_cascade(input_concepts, target_concept)

        if not cascade_steps:
            return "IAC cascade failed to produce results.", "\n".join(debug_info)

        debug_info.append(f"✅ Cascade completed: {len(cascade_steps)} steps")

        # Extract temporal sequence (concepts in order of first activation)
        temporal_sequence = []
        seen_concepts = set()

        # Track when each concept first crosses threshold
        for step in cascade_steps:
            for concept, activation in step.activations.items():
                if concept not in seen_concepts and abs(activation) > threshold:
                    temporal_sequence.append((concept, activation, step.step_number))
                    seen_concepts.add(concept)

        debug_info.append(f"⏰ Temporal sequence: {len(temporal_sequence)} concepts activated")

        # Generate response from temporal sequence
        if temporal_sequence:
            # Take up to max_concepts in temporal order
            selected = temporal_sequence[:max_concepts]
            response_words = [concept for concept, _, _ in selected]
            response_text = " ".join(response_words)

            debug_info.append(f"💬 Response ({len(response_words)} concepts): {response_text}")

            # Show activation details
            debug_info.append("\n📊 Activation details:")
            for concept, activation, step_num in selected:
                debug_info.append(f"   {concept}: {activation:+.4f} (step {step_num})")
        else:
            # Fallback: echo input
            response_text = " ".join(input_concepts)
            debug_info.append(f"🔄 No activations, echo input: {response_text}")

        # Show signed states statistics
        final_step = cascade_steps[-1]
        all_activations = list(final_step.activations.values())
        if all_activations:
            pos_acts = [a for a in all_activations if a > threshold]
            neg_acts = [a for a in all_activations if a < -threshold]

            debug_info.append(f"\n🔬 Signed States Analysis:")
            debug_info.append(f"   Positive activations: {len(pos_acts)}")
            debug_info.append(f"   Negative activations: {len(neg_acts)}")
            if pos_acts:
                debug_info.append(f"   Max positive: {max(pos_acts):.4f}")
            if neg_acts:
                debug_info.append(f"   Min negative: {min(neg_acts):.4f}")

        return response_text, "\n".join(debug_info)

    def chat(self, user_input: str, max_concepts: int = 6, threshold: float = None) -> str:
        """
        Main chat interface with Hebbian learning.

        This is where cross-situational learning happens:
        - Each conversation updates connection weights
        - Network builds inertial mass over time
        - Concept associations strengthen through co-occurrence
        """
        if not self.network:
            return "Network not initialized. Please load training data first."

        if threshold is None:
            threshold = self.activation_threshold

        # Clean and process input
        import re
        clean_text = re.sub(r'[^\w\s]', ' ', user_input.lower())
        words = clean_text.split()

        # HEBBIAN LEARNING: Update network with new input
        # This is cross-situational learning - accumulating experience
        try:
            print(f"\n🧠 HEBBIAN LEARNING from: {user_input}")

            # Learn from this conversation turn
            self.network.update_doc(words)

            # Rebuild connection matrices with updated weights
            W = self.network.export_W(copy=True)
            if W is not None:
                # Update connection data
                self.network.inertial_mass = {}
                for i in range(W.shape[0]):
                    for j in range(W.shape[1]):
                        if abs(W[i, j]) > 1e-6:
                            self.network.inertial_mass[(i, j)] = abs(W[i, j])

                # Reinitialize cascade system with updated network
                self.cascade_system = HueyActivationCascade(
                    network=self.network,
                    activation_threshold=threshold,
                    max_cascade_steps=self.max_cascade_steps
                )

                # Restore IAC parameters
                self.cascade_system.natural_decay_rate = self.natural_decay_rate
                self.cascade_system.signal_scale = self.signal_scale
                self.cascade_system.delay_constant = self.delay_constant
                self.cascade_system.dead_zone_theta = self.dead_zone_theta

                print(f"✅ Network updated: {len(self.network.inertial_mass)} connections")
        except Exception as e:
            print(f"⚠️ Learning error: {e}")

        # Convert input to concepts
        input_concepts = self.text_to_concepts(user_input)

        if not input_concepts:
            return "I'm learning new words but don't recognize those yet."

        # Run IAC cascade and get response
        response, debug_info = self.cascade_to_text(
            input_concepts,
            max_concepts=max_concepts,
            threshold=threshold
        )

        # Store conversation with learning flag
        self.conversation_history.append({
            'user': user_input,
            'concepts': input_concepts,
            'louie': response,
            'debug_info': debug_info,
            'learning': True,
            'network_size': len(self.network.word_to_neuron),
            'connections': len(self.network.inertial_mass)
        })

        return response


def main():
    st.title("🧠 Louie IAC: Interactive Activation & Competition")
    st.markdown("*Hebbian language system with signed states, leak/mixing, and natural decay*")

    # Initialize Louie IAC
    if 'louie' not in st.session_state:
        st.session_state.louie = LouieIAC()

    # Sidebar: IAC Parameters
    with st.sidebar:
        st.header("⚙️ IAC Parameters")

        st.markdown("**Neural Dynamics**")
        natural_decay = st.slider(
            "Natural Decay Rate",
            min_value=0.5,
            max_value=0.95,
            value=0.8,
            step=0.05,
            help="Neurons retain this fraction of activation per step"
        )

        leak_lambda = st.slider(
            "Leak/Mixing Rate (λ)",
            min_value=0.05,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Fraction of new signal mixed with old state"
        )

        st.markdown("**Activation**")
        activation_threshold = st.slider(
            "Activation Threshold",
            min_value=0.001,
            max_value=0.05,
            value=0.01,
            step=0.001,
            format="%.3f",
            help="Minimum activation to consider 'active'"
        )

        signal_scale = st.slider(
            "Signal Scale",
            min_value=0.01,
            max_value=0.5,
            value=0.1,
            step=0.01,
            help="Strength of signals between neurons"
        )

        st.markdown("**Response Generation**")
        max_concepts = st.slider(
            "Max Concepts in Response",
            min_value=1,
            max_value=10,
            value=6,
            help="Maximum words in Louie's response"
        )

        # Apply parameter changes
        if st.session_state.louie.network:
            st.session_state.louie.natural_decay_rate = natural_decay
            st.session_state.louie.leak_lambda = leak_lambda
            st.session_state.louie.activation_threshold = activation_threshold
            st.session_state.louie.signal_scale = signal_scale

            # Update cascade system if it exists
            if st.session_state.louie.cascade_system:
                st.session_state.louie.cascade_system.natural_decay_rate = natural_decay
                st.session_state.louie.cascade_system.activation_threshold = activation_threshold
                st.session_state.louie.cascade_system.signal_scale = signal_scale

        st.markdown("---")

        # Network status
        if st.session_state.louie.network:
            st.subheader("📊 Network Status")
            st.write(f"**Concepts:** {len(st.session_state.louie.network.word_to_neuron)}")
            st.write(f"**Connections:** {len(st.session_state.louie.network.inertial_mass)}")
            st.write(f"**Conversations:** {len(st.session_state.louie.conversation_history)}")

            # Show Hebbian learning stats
            if st.session_state.louie.conversation_history:
                latest = st.session_state.louie.conversation_history[-1]
                st.write(f"**Growth:**")
                initial_concepts = st.session_state.louie.conversation_history[0]['network_size']
                current_concepts = latest['network_size']
                concept_growth = current_concepts - initial_concepts
                st.write(f"  +{concept_growth} concepts learned")

        if st.button("🔄 Reset Network"):
            st.session_state.louie = LouieIAC()
            if 'network_ready' in st.session_state:
                del st.session_state.network_ready
            st.rerun()

    # Main interface
    st.subheader("1. Initialize Louie's Network")

    # Check for training files
    try:
        louie_dir = '/Users/josephwoelfel/louie'
        if os.path.exists(louie_dir):
            training_files = [f for f in os.listdir(louie_dir) if f.endswith('.txt')]
        else:
            training_files = []
    except Exception as e:
        st.error(f"File detection error: {e}")
        training_files = []

    if training_files:
        selected_file = st.selectbox("Select training file:", [''] + training_files)

        if selected_file and st.button("📚 Load Training File"):
            try:
                file_path = os.path.join('/Users/josephwoelfel/louie', selected_file)
                with open(file_path, 'r', encoding='utf-8') as f:
                    training_text = f.read()

                success, message = st.session_state.louie.initialize_network(training_text)

                if success:
                    st.success(f"✅ {message}")
                    st.session_state.network_ready = True
                else:
                    st.error(f"❌ {message}")
            except Exception as e:
                st.error(f"Error reading file: {e}")
    else:
        st.info("No .txt training files found in /Users/josephwoelfel/louie")

    # Manual text input
    training_text = st.text_area("Or enter training text:", height=100)

    if training_text and st.button("🚀 Initialize from Text"):
        with st.spinner("Building Hebbian network..."):
            success, message = st.session_state.louie.initialize_network(training_text)

        if success:
            st.success(f"✅ {message}")
            st.session_state.network_ready = True
        else:
            st.error(f"❌ {message}")

    # Chat interface
    if hasattr(st.session_state, 'network_ready') and st.session_state.network_ready:
        st.subheader("2. Chat with Louie")

        # Chat input
        user_input = st.text_input("You:", key="chat_input")

        send_button = st.button("💬 Send")

        if user_input and send_button:
            # Show learning indicator
            with st.spinner("🧠 Louie is learning and thinking (IAC cascade)..."):
                # Get Louie's response (includes Hebbian learning)
                louie_response = st.session_state.louie.chat(
                    user_input,
                    max_concepts=max_concepts,
                    threshold=activation_threshold
                )

            # Display response
            st.write(f"**Louie:** {louie_response}")
            st.success("✅ Louie learned from this conversation!")

            # Show cascade debug information
            if st.session_state.louie.conversation_history:
                latest_exchange = st.session_state.louie.conversation_history[-1]
                if 'debug_info' in latest_exchange and latest_exchange['debug_info']:
                    with st.expander("🔬 IAC Cascade Debug"):
                        st.text(latest_exchange['debug_info'])

            st.info("💡 Clear the text field manually for your next message")

        # Conversation history
        if st.session_state.louie.conversation_history:
            st.subheader("📜 Conversation History")

            for i, exchange in enumerate(reversed(st.session_state.louie.conversation_history[-5:])):
                with st.expander(f"Exchange {len(st.session_state.louie.conversation_history) - i}"):
                    st.write(f"**You:** {exchange['user']}")
                    st.write(f"**Concepts:** {', '.join(exchange['concepts'])}")
                    st.write(f"**Louie:** {exchange['louie']}")
                    st.write(f"**Network:** {exchange['network_size']} concepts, {exchange['connections']} connections")

                    if 'debug_info' in exchange and exchange['debug_info']:
                        with st.expander("🔬 Debug Info"):
                            st.text(exchange['debug_info'])

    # Information panel
    with st.expander("ℹ️ About Louie IAC"):
        st.markdown("""
        ## Interactive Activation & Competition

        Louie uses neurobiologically realistic IAC dynamics:

        ### Signed States
        - **Symmetric activation** (tanh) enables true neural inhibition
        - Positive activations represent excitation
        - Negative activations represent inhibition
        - Competition between concepts creates semantic structure

        ### Leak/Mixing Dynamics
        - New signals gradually integrate with existing state
        - `x_next = (1 - λ) * x_old + λ * σ(z_new)`
        - Prevents sudden jumps, creates smooth transitions

        ### Natural Decay
        - Neurons lose activation over time (realistic fading)
        - Rate controlled by decay parameter (default 0.8 = retain 80%)
        - Combined with leak/mixing for biologically plausible dynamics

        ### Hebbian Learning
        - **Cross-situational learning**: Accumulates experience over conversations
        - **Inertial mass**: Connection weights build up through co-occurrence
        - **Persistent identity**: Network remembers and evolves
        - Unlike transformers: Louie has memory and continuity

        ### Fire-Once Neurons
        - Each neuron fires once when crossing threshold
        - Signals propagate with delays based on connection strength
        - Temporal cascade creates ordered activation sequence

        ---

        **This is a Hebbian learner, not an LLM.**

        Louie builds identity through experience.
        """)


if __name__ == "__main__":
    main()
