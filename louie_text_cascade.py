#!/usr/bin/env python3
"""
Louie: Text-Based Interactive Activation Cascade
===============================================

Simple text interface to Huey's temporal IAC system.
- Text input: You type to Louie
- IAC processing: Same temporal cascade with signed states and pruning
- Text output: Activated concepts stream as text responses

No graphics, no complexity - just the core IAC dynamics with linguistic I/O.
"""

import streamlit as st
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import time
import sys
import os

# Import Huey's core system
try:
    from huey_time import HueyTime, HueyTimeConfig, build_vocab
    from huey_activation_cascade import HueyActivationCascade, create_cascade_interface
except ImportError:
    st.error("❌ Cannot import Huey components. Ensure huey_time.py and huey_activation_cascade.py are available.")
    st.stop()

class LouieTextCascade:
    """
    Simple text-based version of Huey's IAC cascade system.
    """

    def __init__(self):
        self.network = None
        self.cascade_system = None
        self.conversation_history = []

    def initialize_network(self, text_data: str):
        """Initialize Huey network from text data."""
        try:
            # Process text through Huey
            words = text_data.lower().split()
            vocab = build_vocab(words)

            if len(vocab) < 3:
                return False, "Need at least 3 unique words for network initialization"

            # Create Huey instance
            config = HueyTimeConfig(vocab)
            self.network = HueyTime(config)
            self.network.update_doc(words)

            # Add the mappings that cascade system expects
            self.network.neuron_to_word = {idx: word for word, idx in vocab.items()}
            self.network.word_to_neuron = vocab

            # Add connection data that cascade system expects
            # Use the directed weight matrix W as connection source
            W = self.network.export_W(copy=True)
            if W is not None:
                self.network.inertial_mass = {}
                # Convert matrix to connection dictionary format
                for i in range(W.shape[0]):
                    for j in range(W.shape[1]):
                        if abs(W[i, j]) > 1e-6:  # Only store non-zero connections
                            self.network.inertial_mass[(i, j)] = abs(W[i, j])
            else:
                return False, "Could not generate connection matrix"

            # Initialize cascade system using Huey's standard interface
            # This ensures same behavior as Huey's cascade system
            self.cascade_system = create_cascade_interface(self.network)

            return True, f"Network initialized with {len(vocab)} concepts"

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

    def cascade_to_text(self, input_concepts: List[str], target_concept: str = None) -> Tuple[str, str]:
        """Run cascade and return text output of activated concepts plus debug info."""
        if not self.cascade_system or not input_concepts:
            return "No valid concepts to process.", ""

        # If no target specified, use first concept as target
        if not target_concept:
            target_concept = input_concepts[0]

        # Ensure target is valid
        if target_concept not in self.network.word_to_neuron:
            target_concept = input_concepts[0]

        debug_info = []

        try:
            # Run the sophisticated temporal IAC cascade
            debug_info.append(f"🧠 Running cascade: {input_concepts} -> {target_concept}")

            cascade_steps = self.cascade_system.run_cascade(
                input_concepts=input_concepts,
                target_concept=target_concept,
                input_strength=0.8
            )

            # Check if cascade actually ran
            if not cascade_steps:
                return "Cascade failed to produce results.", "\n".join(debug_info)

            debug_info.append(f"🔬 Cascade completed: {len(cascade_steps)} steps")
            final_step = cascade_steps[-1]

            # Extract strongly activated concepts
            strong_activations = []
            medium_activations = []
            all_activations = []

            # Get user-controlled threshold (default to 0.002 if not set)
            threshold = getattr(st.session_state, 'activation_threshold', 0.002)
            max_concepts = getattr(st.session_state, 'max_concepts', 6)

            for concept, activation in final_step.activations.items():
                all_activations.append((concept, activation))
                if abs(activation) > threshold:
                    strong_activations.append((concept, activation))

            # Sort by activation strength
            strong_activations.sort(key=lambda x: abs(x[1]), reverse=True)
            medium_activations.sort(key=lambda x: abs(x[1]), reverse=True)
            all_activations.sort(key=lambda x: abs(x[1]), reverse=True)

            # Add detailed activation info to debug
            debug_info.append(f"🎛️ Threshold: {threshold:.4f}, Max concepts: {max_concepts}")
            debug_info.append(f"🔍 Above threshold: {len(strong_activations)}")
            debug_info.append(f"🔍 Total activations: {len(all_activations)}")

            # Show top 10 activations regardless of strength
            debug_info.append("\n📊 Top 10 activations:")
            for i, (concept, activation) in enumerate(all_activations[:10]):
                debug_info.append(f"  {i+1}. {concept}: {activation:.4f}")

            # Generate text response from cascade results using TEMPORAL ORDER
            response_parts = []

            # Collect concepts in temporal sequence (when they first activated)
            temporal_sequence = []
            seen_concepts = set()

            # Track when each concept first crosses the threshold across all steps
            for step in cascade_steps:
                for concept, activation in step.activations.items():
                    if concept not in seen_concepts and abs(activation) > threshold:
                        temporal_sequence.append((concept, activation, step.step_number))
                        seen_concepts.add(concept)

            debug_info.append(f"⏰ Temporal sequence found: {len(temporal_sequence)} concepts")

            if temporal_sequence:
                # Take up to max_concepts following temporal order
                selected_temporal = temporal_sequence[:max_concepts]
                temporal_words = [concept for concept, _, _ in selected_temporal]
                response_parts.append(" ".join(temporal_words))
                debug_info.append(f"🕒 Using temporal sequence: {[(c, f'step{s}') for c, _, s in selected_temporal]}")
            elif strong_activations:
                # Fallback to activation strength order
                selected_words = [concept for concept, _ in strong_activations[:max_concepts]]
                response_parts.append(" ".join(selected_words))
                debug_info.append(f"✨ Fallback to activation strength: {selected_words}")
            else:
                # Last resort: use top activations
                if all_activations:
                    top_words = [concept for concept, _ in all_activations[:max_concepts]]
                    response_parts.append(" ".join(top_words))
                    debug_info.append(f"💫 Final fallback to top activations: {top_words}")
                else:
                    response_parts.append(" ".join(input_concepts))
                    debug_info.append(f"🔄 No activations, echo input: {input_concepts}")

            final_response = " ".join(response_parts)
            debug_info.append(f"💬 Final response: {final_response}")
            return final_response, "\n".join(debug_info)

        except Exception as e:
            debug_info.append(f"❌ Cascade error: {str(e)}")
            return f"Cascade error: {str(e)}", "\n".join(debug_info)

    def chat(self, user_input: str) -> str:
        """Main chat interface with learning."""
        if not self.network:
            return "Network not initialized. Please load training data first."

        # Clean and process input for learning
        import re
        clean_text = re.sub(r'[^\w\s]', ' ', user_input.lower())
        words = clean_text.split()

        # LEARNING: Update network with new input
        try:
            # Learn from the conversation turn
            self.network.update_doc(words)

            # Rebuild connection matrices for cascade system
            W = self.network.export_W(copy=True)
            if W is not None:
                # Update connection data
                self.network.inertial_mass = {}
                for i in range(W.shape[0]):
                    for j in range(W.shape[1]):
                        if abs(W[i, j]) > 1e-6:
                            self.network.inertial_mass[(i, j)] = abs(W[i, j])

                # Reinitialize cascade system with updated network
                from huey_activation_cascade import HueyActivationCascade
                self.cascade_system = HueyActivationCascade(
                    network=self.network,
                    activation_threshold=0.01,
                    max_cascade_steps=50
                )
        except Exception as e:
            # Continue even if learning fails
            print(f"Learning error: {e}")

        # Convert input to concepts (after potential vocabulary expansion)
        input_concepts = self.text_to_concepts(user_input)

        if not input_concepts:
            return "I'm learning new words but don't recognize those yet."

        # Run cascade and get response
        response, debug_info = self.cascade_to_text(input_concepts)

        # Store conversation
        self.conversation_history.append({
            'user': user_input,
            'concepts': input_concepts,
            'louie': response,
            'debug_info': debug_info,
            'learning': True
        })

        return response

def main():
    st.title("🗣️ Louie: Text Cascade Interface")
    st.markdown("*Simple text interface to Huey's temporal IAC system*")

    # Initialize Louie
    if 'louie' not in st.session_state:
        st.session_state.louie = LouieTextCascade()

    # Training data input
    st.subheader("1. Initialize Louie's Network")

    # Check for existing training files
    try:
        # First try current working directory
        training_files = [f for f in os.listdir('.') if f.endswith('.txt')]

        if not training_files:
            # Try the script's directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            training_files = [f for f in os.listdir(script_dir) if f.endswith('.txt')]

        if not training_files:
            # Try the louie directory specifically
            louie_dir = '/Users/josephwoelfel/louie'
            if os.path.exists(louie_dir):
                training_files = [f for f in os.listdir(louie_dir) if f.endswith('.txt')]
    except Exception as e:
        st.error(f"File detection error: {e}")
        training_files = []

    if training_files:
        selected_file = st.selectbox("Select training file:", [''] + training_files)

        if selected_file and st.button("Load Training File"):
            try:
                # Try different possible paths for the file
                possible_paths = [
                    selected_file,
                    os.path.join('.', selected_file),
                    os.path.join('/Users/josephwoelfel/louie', selected_file)
                ]

                training_text = None
                for file_path in possible_paths:
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            training_text = f.read()
                        break
                    except FileNotFoundError:
                        continue

                if training_text is None:
                    st.error(f"Could not find file: {selected_file}")
                else:
                    success, message = st.session_state.louie.initialize_network(training_text)

                    if success:
                        st.success(f"✅ {message}")
                        st.session_state.network_ready = True
                    else:
                        st.error(f"❌ {message}")

            except Exception as e:
                st.error(f"Error reading file: {e}")
    else:
        st.info("No .txt training files found. You can type training text below.")

    # Manual text input
    training_text = st.text_area("Or enter training text:", height=100)

    if training_text and st.button("Initialize from Text"):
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

        send_button = st.button("Send")

        if user_input and send_button:
            # Show learning indicator
            with st.spinner("🧠 Louie is learning and thinking..."):
                # Get Louie's response (now includes learning)
                louie_response = st.session_state.louie.chat(user_input)

            # Display response
            st.write(f"**Louie:** {louie_response}")
            st.success("✅ Louie learned from this conversation!")

            # Show cascade debug information
            if st.session_state.louie.conversation_history:
                latest_exchange = st.session_state.louie.conversation_history[-1]
                if 'debug_info' in latest_exchange and latest_exchange['debug_info']:
                    with st.expander("🔬 Cascade Debug Information"):
                        st.text(latest_exchange['debug_info'])

            # Note: We can't clear the input due to Streamlit limitations
            st.info("💡 Clear the text field manually for your next message")

            # Show conversation history
            if st.session_state.louie.conversation_history:
                st.subheader("Conversation History")

                for i, exchange in enumerate(reversed(st.session_state.louie.conversation_history[-5:])):
                    with st.expander(f"Exchange {len(st.session_state.louie.conversation_history) - i}"):
                        st.write(f"**You:** {exchange['user']}")
                        st.write(f"**Concepts:** {', '.join(exchange['concepts'])}")
                        st.write(f"**Louie:** {exchange['louie']}")
                        if 'debug_info' in exchange and exchange['debug_info']:
                            with st.expander("Debug Info"):
                                st.text(exchange['debug_info'])

    # Network status and controls
    if st.session_state.louie.network:
        with st.sidebar:
            st.subheader("Network Status")
            st.write(f"Concepts: {len(st.session_state.louie.network.word_to_neuron)}")
            st.write(f"Conversations: {len(st.session_state.louie.conversation_history)}")

            st.subheader("Response Controls")

            # Activation threshold slider
            activation_threshold = st.slider(
                "Activation Threshold",
                min_value=0.0001,
                max_value=0.01,
                value=0.002,
                step=0.0001,
                format="%.4f",
                help="Minimum activation level to include in response"
            )

            # Number of concepts slider
            max_concepts = st.slider(
                "Max Concepts in Response",
                min_value=1,
                max_value=10,
                value=6,
                help="Maximum number of activated concepts to include"
            )

            # Store in session state for use in cascade
            st.session_state.activation_threshold = activation_threshold
            st.session_state.max_concepts = max_concepts

            if st.button("Reset Network"):
                st.session_state.louie = LouieTextCascade()
                if 'network_ready' in st.session_state:
                    del st.session_state.network_ready
                st.rerun()

if __name__ == "__main__":
    main()