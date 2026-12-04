"""
================================================================================
SUTRA-X / nanoGPT Poor Man's Configurator (sutra_x/configurator.py)
================================================================================
Allows dynamic configuration override via command line:
  python sutra_x/train.py config/train_sutra_fast.py
  python sutra_x/train.py --batch_size=8 --learning_rate=5e-4
================================================================================
"""

import sys
from ast import literal_eval

for arg in sys.argv[1:]:
    if '=' not in arg:
        # Assume it is a configuration file path (ignore binary .pt checkpoint args)
        if not arg.startswith('--') and not arg.endswith('.pt'):
            config_file = arg
            print(f"[CONFIGURATOR] Overriding configuration using file: {config_file}")
            with open(config_file, 'r', encoding='utf-8') as f:
                code = f.read()
            exec(code)
    else:
        # Assume it is a --key=value override
        assert arg.startswith('--'), f"Invalid argument format: {arg}"
        key, val = arg.split('=', 1)
        key = key[2:]
        if key in globals():
            try:
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                attempt = val
            # Type preservation check
            curr_val = globals()[key]
            if curr_val is not None:
                assert type(attempt) == type(curr_val), f"Type mismatch for {key}: expected {type(curr_val)}, got {type(attempt)}"
            print(f"[CONFIGURATOR] Overriding: {key} = {attempt}")
            globals()[key] = attempt
        else:
            print(f"[CONFIGURATOR WARNING] Unknown configuration key: {key}")

