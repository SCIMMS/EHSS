from pathlib import Path
import argparse, json, re, hashlib
import numpy as np

def extract(text, handb=False):
    label = ' Happel&Brenner' if handb else ''
    pattern = 'The average collision cross section' + re.escape(label) + ' for Model 1 is\\s+([\\d.eE+\\-]+)\\s+A'
    values = re.findall(pattern, text)
    assert len(values) == 1, (pattern, values)
    return float(values[0])
