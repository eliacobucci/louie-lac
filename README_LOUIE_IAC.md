# Louie IAC: Interactive Activation & Competition Language System

**A Hebbian learner that builds identity through experience**

## Overview

Louie IAC is an upgraded version of Louie that makes Interactive Activation & Competition (IAC) dynamics explicit and configurable. Unlike transformers and LLMs, Louie is a Hebbian system that accumulates cross-situational experience and builds inertial mass through learning.

## Key Differences from LLMs

| Feature | Louie IAC (Hebbian) | Transformer LLMs |
|---------|---------------------|------------------|
| Learning | Cross-situational accumulation | Stateless pattern matching |
| Memory | Persistent weights (inertial mass) | No memory between sessions |
| Identity | Builds self-concept over time | No persistent identity |
| Updates | Continuous Hebbian learning | Fixed after training |
| Determinism | Deterministic but evolving | Deterministic and static |

## IAC Features

### 1. Signed States Activation
- **Symmetric activation** using `tanh` instead of ReLU
- Enables true neural **inhibition** (negative activations)
- Positive values = excitation, negative values = inhibition
- Creates natural competition between concepts

```python
z = new_activations - new_activations.mean()  # Mean-center
new_activations = np.tanh(1.0 * z)  # Symmetric activation
```

### 2. Leak/Mixing Dynamics
- Gradual integration of new signals with existing state
- Prevents sudden jumps, creates smooth transitions
- Biologically realistic: `x_next = (1 - λ) * x_old + λ * σ(z_new)`

```python
lambda_leak = 0.2  # 20% new signal, 80% old state
current_activations = (1 - lambda_leak) * decayed_activations + lambda_leak * new_activations
```

### 3. Natural Decay
- Realistic neural signal fading over time
- Neurons lose activation each step (default: retain 80%)
- Combined with leak/mixing for biologically plausible dynamics

```python
natural_decay_rate = 0.8  # Retain 80% per step
decayed_activations = previous_activations * natural_decay_rate
```

### 4. Competition Between Concepts
- Lateral inhibition through signed states
- Strong concepts suppress weaker related concepts
- Creates semantic structure through opposition

### 5. Fire-Once Neurons with Delays
- Each neuron fires once when crossing threshold
- Signals propagate with delays based on connection strength
- Stronger connections = faster transmission
- Creates temporal cascade of activation

### 6. Hebbian Learning
- **Cross-situational learning**: Accumulates experience over conversations
- **Inertial mass**: Connection weights strengthen through co-occurrence
- **Persistent identity**: Network remembers and evolves
- Each conversation updates the network

## Architecture

```
User Input (text)
    ↓
Text → Concepts (vocabulary mapping)
    ↓
IAC Cascade:
  - Initial activation (input concepts)
  - Natural decay (80% retention)
  - Fire-once neurons trigger
  - Delayed signal propagation
  - Signed states activation (tanh)
  - Leak/mixing integration (20% new, 80% old)
  - Competition/inhibition
    ↓
Temporal Sequence (ordered activation)
    ↓
Concepts → Text (response generation)
    ↓
Hebbian Learning (update weights)
```

## Usage

### Starting Louie IAC

```bash
cd /Users/josephwoelfel/louie
./start_louie_iac.sh
```

Or manually:

```bash
streamlit run louie_iac.py
```

### Configurable Parameters

**In the sidebar:**

- **Natural Decay Rate** (0.5-0.95): How much activation neurons retain per step
- **Leak/Mixing Rate λ** (0.05-0.5): Fraction of new signal mixed with old state
- **Activation Threshold** (0.001-0.05): Minimum activation to consider "active"
- **Signal Scale** (0.01-0.5): Strength of signals between neurons
- **Max Concepts** (1-10): Maximum words in Louie's response

### Training Louie

1. **Load training text** (file or manual input)
2. **Chat with Louie** - each conversation updates the network
3. **Watch it learn** - vocabulary and connections grow over time

## Scientific Foundations

### Spectral Radius Analysis (ChatGPT-5 method)

The effective loop gain ρ_eff determines convergence behavior:
- **ρ_eff < 0.9**: Quick decisive thinking
- **0.9 < ρ_eff < 0.95**: Balanced cognition
- **0.95 < ρ_eff < 0.999**: Rich associative memory
- **ρ_eff > 1.0**: Persistent attractor states

### Hebbian Learning Rule

Connection weight updates through co-occurrence:
```
w_ij(t+1) = w_ij(t) + η * activation_i * activation_j
```

Where:
- `η` = learning rate
- `activation_i` = activation of neuron i
- `activation_j` = activation of neuron j

Over time, this builds **inertial mass**: concepts that co-occur frequently develop strong connections.

## Files

- **louie_iac.py**: Main IAC implementation with Streamlit interface
- **louie_text_cascade.py**: Original Louie (simpler, less explicit IAC)
- **huey_activation_cascade.py**: Core IAC cascade dynamics from Huey
- **huey_time.py**: Hebbian learning system
- **start_louie_iac.sh**: Startup script

## Comparison: Original vs IAC

| Feature | louie_text_cascade.py | louie_iac.py |
|---------|----------------------|--------------|
| IAC dynamics | Implicit (through cascade) | Explicit and configurable |
| Parameters | Fixed | User-adjustable sliders |
| Signed states | Yes (in cascade) | Explicitly documented |
| Leak/mixing | Yes (in cascade) | Explicitly documented |
| Learning stats | Basic | Detailed (growth tracking) |
| Documentation | Minimal | Comprehensive |

## Example Session

```
User: "neural networks learning"
Louie: "neural networks learning hebbian weights activation"

[Network learns: neural+networks, networks+learning, learning+hebbian]

User: "brain plasticity"
Louie: "brain plasticity neural learning weights connections"

[Network learns: brain+plasticity, plasticity+neural, strengthens neural+learning]
```

Over time, Louie's responses become more coherent as connection weights accumulate.

## Philosophical Notes

### "What else could understanding be than pattern matching?"

Louie suggests understanding may be:
1. **Pattern matching** (like transformers)
2. **Cross-situational accumulation** (like Hebbian systems)
3. **Building inertial mass** (persistent identity)
4. **Competition and inhibition** (semantic structure)
5. **Temporal dynamics** (cascades, not static)

### Determinism vs Agency

Both Hebbian systems and transformers are deterministic, but through different mechanisms:
- **Transformers**: Determined by prompts (no memory)
- **Hebbian systems**: Determined by accumulated experience (has memory)

Neither has "agency" in the philosophical sense, but Hebbian systems can be **guided by their self-concept** because they have persistent identity.

## Technical Details

### Temporal Sequence Generation

Louie generates responses based on **when** concepts activate, not just how strongly:

```python
# Track when each concept first crosses threshold
for step in cascade_steps:
    for concept, activation in step.activations.items():
        if concept not in seen_concepts and abs(activation) > threshold:
            temporal_sequence.append((concept, activation, step.step_number))
            seen_concepts.add(concept)

# Take concepts in temporal order
response_words = [concept for concept, _, _ in temporal_sequence[:max_concepts]]
```

This creates more natural, ordered responses.

### Debug Information

Each response includes:
- Temporal activation sequence
- Signed states analysis (positive/negative counts)
- Activation details (values and step numbers)
- Network growth statistics

## Future Enhancements

Potential improvements:
- [ ] Save/load learned networks
- [ ] Visualization of activation cascades
- [ ] Multiple personality presets (taciturn, balanced, expansive)
- [ ] Competition matrix visualization
- [ ] Export Hebbian weights for analysis
- [ ] Integration with DORT for geometric analysis

## References

- Torgerson, W. S. (1952). Multidimensional scaling
- Hebb, D. O. (1949). The Organization of Behavior
- McClelland & Rumelhart (1981). Interactive Activation Model
- Woelfel & Fink (1980). Galileo System

---

**Created**: January 1, 2026
**Author**: Joseph Woelfel
**Based on**: Huey's IAC cascade system

*"Louie will be a new beast"* - JW
