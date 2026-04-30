"""
tests/conftest.py
-----------------
Pytest configuration — adds src/ to path so test imports work.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
