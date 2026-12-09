"""Strict parsing of the actor's <tool_call> blocks against the tool schemas in its prompt (stdlib only).

Shared by the online-RL ADM hook (openwebrl.rl.turn_bonus) and the preference-pair builder
(scripts/build_preference_pairs.py). Moved unchanged from scripts/audit_adm_preference_pairs.py.
"""
import json
import math
import re


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def validate(value, schema):
    kind = schema.get('type')
    types = {'object': dict, 'array': list, 'string': str, 'boolean': bool}
    if kind in types and not isinstance(value, types[kind]):
        raise ValueError('wrong_type_' + kind)
    if kind in ('number', 'integer'):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('invalid_number')
        if kind == 'integer' and int(value) != value:
            raise ValueError('not_integer')
        for bound, comparator in [('minimum', lambda a, b: a < b), ('maximum', lambda a, b: a > b)]:
            if bound in schema and comparator(value, schema[bound]):
                raise ValueError(bound)
        value = int(value) if int(value) == value else value
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError('enum')
    if kind == 'object':
        props = schema.get('properties', {})
        if set(schema.get('required', [])) - value.keys():
            raise ValueError('missing_required')
        if value.keys() - props.keys():
            raise ValueError('unknown_argument')
        value = {k: validate(v, props[k]) for k, v in value.items()}
        for k, prop in props.items():
            if k not in value and 'default' in prop:
                value[k] = validate(prop['default'], prop)
    if kind == 'array':
        if len(value) < schema.get('minItems', 0) or len(value) > schema.get('maxItems', math.inf):
            raise ValueError('array_length')
        value = [validate(v, schema.get('items', {})) for v in value]
    return value


def schemas(prompt):
    blocks = [m for m in re.finditer(r'<tools>\s*(.*?)\s*</tools>', prompt, re.S) if m[1].strip()]
    if not blocks:
        raise ValueError('missing_tool_schema')
    block = blocks[0]
    result = {}
    for line in block[1].splitlines():
        if line.strip():
            f = json.loads(line)['function']
            result[f['name']] = f['parameters']
    return result


def parse_action(response, tools):
    # Mirrors ToolParser._parse_regex's XML/JSON format, with stricter checks
    # for malformed extra blocks and schemas. Does not import transformers.
    spans = list(re.finditer(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', response, re.S))
    if not spans or len(spans) != response.count('<tool_call>') or len(spans) != response.count('</tool_call>'):
        raise ValueError('malformed_or_missing_tool_call')
    calls = []
    for match in spans:
        call = json.loads(match[1])
        if not isinstance(call, dict) or call.get('name') not in tools:
            raise ValueError('unknown_tool')
        args = call.get('arguments', call.get('parameters', {}))
        calls.append({'name': call['name'], 'arguments': validate(args, tools[call['name']])})
    return calls, [[s.start(), s.end()] for s in spans]


def coordinate_distance(left, right):
    """Max Euclidean coordinate distance if ALL other call semantics match."""
    if len(left) != len(right):
        return None
    distances = []
    for a, b in zip(left, right):
        if a['name'] != b['name'] or a['arguments'].keys() != b['arguments'].keys():
            return None
        for key, value in a['arguments'].items():
            other = b['arguments'][key]
            if key in ('point_2d', 'start_point_2d', 'end_point_2d'):
                distances.append(math.dist(value, other))
            elif value != other:
                return None
    return max(distances, default=0.)
