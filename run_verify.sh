#!/bin/bash
source venv/bin/activate
export PYTHONPATH=$PYTHONPATH:.
python -m src.train --n_epochs 1 --limit_batches 10 --batch_size 32
