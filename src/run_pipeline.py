"""
===========================================================================
  EARTHQUAKE PREDICTION WITH MACHINE LEARNING
  Full Pipeline Runner — One command to run everything!

  KKR Gen AI Innovations | https://kkrgenaiinnovations.com
  Email: info@kkrgenaiinnovations.com | WhatsApp: +1 470-861-6312
===========================================================================

HOW TO RUN:
  python src/run_pipeline.py

This script runs all steps in order:
  Step 1 → Generate Data
  Step 2 → Preprocess Data
  Step 3 → Train Models
  Step 4 → Make Predictions
  Step 5 → Generate Visualizations
"""

import time

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║    EARTHQUAKE PREDICTION — MACHINE LEARNING PIPELINE        ║
║                                                              ║
║    KKR Gen AI Innovations                                    ║
║    https://kkrgenaiinnovations.com                           ║
║    info@kkrgenaiinnovations.com  |  +1 470-861-6312          ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""


def run_step(step_num: int, title: str, module_func):
    print(f"\n{'='*65}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'='*65}")
    t0 = time.time()
    module_func()
    elapsed = time.time() - t0
    print(f"\n  Step {step_num} completed in {elapsed:.1f}s")


def main():
    print(BANNER)

    from src.generate_data  import main as generate_data
    from src.preprocessing  import preprocess_pipeline as preprocess
    from src.train          import main as train
    from src.predict        import batch_predict
    from src.visualize      import main as visualize

    steps = [
        (1, "Generate Synthetic Earthquake Data",   generate_data),
        (2, "Preprocess & Engineer Features",        preprocess),
        (3, "Train ML Models",                       train),
        (4, "Batch Prediction on Test Set",          batch_predict),
        (5, "Generate Visualizations",               visualize),
    ]

    total_start = time.time()
    for num, title, func in steps:
        run_step(num, title, func)

    total = time.time() - total_start
    print(f"\n{'='*65}")
    print(f"  ALL STEPS COMPLETE in {total:.1f}s")
    print(f"  Results in: outputs/sample_outputs/")
    print(f"  Plots in  : outputs/plots/")
    print(f"{'='*65}")
    print("""
  What to do next:
  ─────────────────
  • Open notebooks/earthquake_prediction_guide.ipynb for the full
    interactive walkthrough
  • Run  python src/predict.py --interactive  to try your own inputs
  • Check outputs/plots/ for all generated charts

  Connect with us:
  ─────────────────
  Website  : https://kkrgenaiinnovations.com
  LinkedIn : https://www.linkedin.com/company/kkr-genai-innovations/about/
  Twitter  : https://x.com/kkr_genai_
  Instagram: https://www.instagram.com/kkrgenaiinnovations/
  Facebook : https://www.facebook.com/kkrgenaiinnovations
  WhatsApp : +1 470-861-6312
""")


if __name__ == "__main__":
    main()
