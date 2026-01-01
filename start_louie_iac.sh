#!/bin/bash
# Startup script for Louie IAC
# Interactive Activation & Competition language system

echo "========================================="
echo "🧠 Louie IAC"
echo "Interactive Activation & Competition"
echo "========================================="
echo ""
echo "IAC Features:"
echo "  ✓ Signed states (tanh activation)"
echo "  ✓ Leak/mixing dynamics"
echo "  ✓ Natural decay"
echo "  ✓ Competition/inhibition"
echo "  ✓ Hebbian learning"
echo ""
echo "Starting Streamlit interface..."
echo ""

cd /Users/josephwoelfel/louie-iac
streamlit run louie_iac.py
