"""Blotto Poker bot training pipeline.

Three modules:

  - encode.py  — JSONL → tensor encoding
  - model.py   — value + policy network definition + joint loss
  - train.py   — training loop + dataset caching
  - export.py  — checkpoint → runtime-loadable weights.json

Typical workflow:

  1. Generate self-play data:
        npm run bot:datagen:parallel -- --workers 8 --games 100000 \\
            --out-dir bot/data/gen0

  2. Train:
        python -m bot.training.train \\
            --data 'bot/data/gen0/selfplay.jsonl' \\
            --out  bot/data/models/gen0 \\
            --epochs 20

  3. Export for runtime:
        python -m bot.training.export \\
            --ckpt bot/data/models/gen0/best.pt \\
            --out  bot/data/models/gen0/weights.json
"""
