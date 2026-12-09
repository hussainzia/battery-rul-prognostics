"""Rebuild data/nasa_cycles.csv from the raw NASA .mat files (downloaded automatically)."""

from .data import build_dataset

if __name__ == "__main__":
    df = build_dataset()
    print(f"Saved {len(df)} cycles from {df['cell'].nunique()} cells to data/nasa_cycles.csv")
