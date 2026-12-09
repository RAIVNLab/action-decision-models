#!/usr/bin/env python3
"""Fill the ${ACTOR} ${DATA} ${OUT} ${LLAMAFACTORY_REPO} placeholders of a release yaml from the environment.

Usage: python render_yaml.py <release yaml> <output yaml>
"""
import os
import sys

src, dst = sys.argv[1:]
text = open(src).read()
for key in ('ACTOR', 'DATA', 'OUT', 'LLAMAFACTORY_REPO'):
    text = text.replace('${' + key + '}', os.environ[key])
assert '${' not in text, 'unfilled placeholder'
open(dst, 'w').write(text)
print('YAML', dst)
