# Louie IAC

**Interactive Activation & Competition Language System**

A Hebbian learner that builds identity through experience.

![Version](https://img.shields.io/badge/version-1.0.0-blue)
![Python](https://img.shields.io/badge/python-3.8+-green)
![License](https://img.shields.io/badge/license-MIT-orange)

## What is Louie?

Louie is a text-based neural language system that uses **Interactive Activation & Competition (IAC)** dynamics. Unlike transformer-based LLMs, Louie is a Hebbian learner that:

- **Accumulates experience** through cross-situational learning
- **Builds inertial mass** as connection weights strengthen
- **Has persistent identity** that evolves over conversations
- **Learns continuously** from every interaction

## Key Features

### IAC Dynamics
- ✅ **Signed states** - Symmetric activation (tanh) enabling true neural inhibition
- ✅ **Leak/mixing** - Gradual integration of new signals with existing state
- ✅ **Natural decay** - Realistic neural signal fading
- ✅ **Competition** - Lateral inhibition between concepts
- ✅ **Fire-once neurons** - Neurons fire once when crossing threshold
- ✅ **Delayed propagation** - Connection strength determines signal delay

### Hebbian Learning
- ✅ **Cross-situational accumulation** - Learns from each conversation
- ✅ **Inertial mass** - Connection weights build through co-occurrence
- ✅ **Persistent identity** - Network remembers and evolves
- ✅ **Slow, steady growth** - Like human learning, not one-shot training

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/louie-iac.git
cd louie-iac
pip install -r requirements.txt
```

### Run Louie

```bash
./start_louie_iac.sh
```

Or manually:

```bash
streamlit run louie_iac.py
```

Then open http://localhost:8504 in your browser.

### First Steps

1. **Load training text** - Select `english_primer.txt` or provide your own
2. **Initialize network** - Louie builds its initial Hebbian connections
3. **Start chatting** - Each conversation updates the network
4. **Watch it learn** - See vocabulary and connections grow in the sidebar

## Files

- **louie_iac.py** - Main IAC implementation with Streamlit interface
- **louie_text_cascade.py** - Original simpler version
- **huey_time.py** - Hebbian learning system
- **huey_activation_cascade.py** - Core IAC cascade dynamics
- **english_primer.txt** - Simple training text (100 words, 232 total)
- **start_louie_iac.sh** - Startup script
- **README_LOUIE_IAC.md** - Detailed documentation

## IAC vs Transformers

| Feature | Louie IAC | Transformer LLMs |
|---------|-----------|------------------|
| Learning | Cross-situational accumulation | Stateless pattern matching |
| Memory | Persistent weights (inertial mass) | No memory between sessions |
| Identity | Builds self-concept over time | No persistent identity |
| Updates | Continuous Hebbian learning | Fixed after training |
| Determinism | Deterministic but evolving | Deterministic and static |

## Example Usage

```python
# Initialize Louie with training text
louie = LouieIAC()
louie.initialize_network(training_text)

# Chat with Louie - it learns from each turn
response = louie.chat("hello louie")
# Response: "hello my name is louie"

response = louie.chat("what do you know")
# Response: "learning words talking understanding"

# Network grows with each conversation
# Connections strengthen through co-occurrence
```

## Configurable Parameters

Via the Streamlit sidebar:

- **Natural Decay Rate** (0.5-0.95): How much activation neurons retain
- **Leak/Mixing Rate λ** (0.05-0.5): Fraction of new signal mixed with old
- **Activation Threshold** (0.001-0.05): Minimum to consider "active"
- **Signal Scale** (0.01-0.5): Strength of inter-neuron signals
- **Max Concepts** (1-10): Maximum words in response

## Scientific Foundations

### Hebbian Learning

> "Neurons that fire together, wire together"

Connection weights update through co-occurrence:
```
w_ij(t+1) = w_ij(t) + η * activation_i * activation_j
```

### Interactive Activation & Competition

Based on McClelland & Rumelhart (1981):
- Excitatory connections between related concepts
- Inhibitory competition between alternatives
- Signed states allow both excitation and inhibition

### Torgerson Scaling

Louie's internal representation uses geometric principles:
- Scalar products capture similarity
- Pseudo-Riemannian geometry for signed states
- No Euclidean assumptions imposed

## Philosophy

> "What else could understanding be than pattern matching?"

Louie suggests understanding involves:
1. **Pattern matching** (like transformers)
2. **Cross-situational accumulation** (unlike transformers)
3. **Building inertial mass** (persistent identity)
4. **Competition and inhibition** (semantic structure)
5. **Temporal dynamics** (cascades, not static inference)

Both Hebbian systems and transformers are deterministic, but Hebbian systems can be **guided by their self-concept** because they have persistent identity.

## Related Projects

- **Huey** - Parent IAC cascade system for neural network analysis
- **Quey** - Galileo questionnaire maker
- **DORT** - Dynamic Observation of Real-Time processes

## Contributing

Contributions welcome! Louie is a slow learner, and so are we.

## License

MIT License - See LICENSE file

## Citation

```bibtex
@software{louie_iac_2026,
  title={Louie IAC: Interactive Activation & Competition Language System},
  author={Woelfel, Joseph},
  year={2026},
  url={https://github.com/YOUR_USERNAME/louie-iac}
}
```

## Acknowledgments

- Based on Huey's IAC cascade system
- Inspired by McClelland & Rumelhart's Interactive Activation Model
- Built on Hebbian learning principles
- Developed in Buffalo, NY during winter 2026

---

**"Louie will be a new beast"** - JW

*Slow learning, lasting longer*
