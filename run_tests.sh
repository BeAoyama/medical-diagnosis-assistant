#!/bin/bash

# Test runner script for medical-diagnosis-assistant

echo "Running tests for Medical Diagnosis Assistant..."
echo ""

# Set PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

# Run pytest with coverage
python -m pytest tests/ -v --tb=short --cov=src --cov-report=term-missing --cov-report=html

echo ""
echo "Test complete! Coverage report generated in htmlcov/index.html"
