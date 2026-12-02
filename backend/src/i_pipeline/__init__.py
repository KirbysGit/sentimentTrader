"""Input pipeline (stage i): fixed universe -> per-input features -> 5-day excess-return label
-> per-input out-of-sample scoring -> combine only passing inputs -> walk-forward backtest.

See backend/INPUT_PIPELINE.md for the design and how to plug in a new source."""
