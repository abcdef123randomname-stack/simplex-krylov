"""Benchmark: compare solver backends and export results."""

from simplex_krylov.benchmark.runner import run_benchmark
from simplex_krylov.benchmark.excel_export import export_to_excel

__all__ = ["run_benchmark", "export_to_excel"]
