"""
orchestrator.py — System Conductor
-----------------------------------
Executes the SeismicSense pipeline end-to-end or runs specific phases.

Usage:
    python orchestrator.py            # Run all 5 agents in sequence
    python orchestrator.py --phase 3  # Run only Agent 3 (Classifier)
"""

import argparse
import sys
import time

from agents import classifier, loader, mapper, preprocessor, reporter

PHASES = {
    1: ("Data Loader", loader.run),
    2: ("Feature Preprocessor", preprocessor.run),
    3: ("Model Classifier", classifier.run),
    4: ("Moonquake Cartographer", mapper.run),
    5: ("Timeline & Report Generator", reporter.run),
}


def main():
    parser = argparse.ArgumentParser(description="SeismicSense: Apollo Moonquake Map 2.0 Pipeline")
    parser.add_argument("--phase", type=int, choices=list(PHASES.keys()), help="Run a specific phase (1-5)")
    args = parser.parse_args()

    phases_to_run = [args.phase] if args.phase else sorted(PHASES.keys())

    print("=" * 65)
    print("      SEISMICSENSE: APOLLO MOONQUAKE MAP 2.0 PIPELINE")
    print("=" * 65)

    start_total = time.time()
    for phase_num in phases_to_run:
        phase_name, phase_func = PHASES[phase_num]
        print(f"\n>>> Running Phase {phase_num}: {phase_name}...")
        t0 = time.time()
        try:
            phase_func()
            print(f">>> Phase {phase_num} finished in {time.time() - t0:.2f}s")
        except Exception as e:
            print(f"\n[ERROR] Phase {phase_num} ({phase_name}) failed: {e}", file=sys.stderr)
            sys.exit(1)

    print("\n" + "=" * 65)
    print(f"✓ All tasks completed successfully in {time.time() - start_total:.2f}s!")
    print("  Outputs available in: SeismicSense/outputs/")
    print("=" * 65)


if __name__ == "__main__":
    main()
