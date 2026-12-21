"""
rcm_reader.py - read a DART-Studio robot configuration file (.rcm).

DART-Studio saves a project's workcell settings (safety limits, tools, TCPs,
tool shapes, installation pose...) in <project>.rcm. When DART-Studio runs a
program it applies these settings to the controller first; a program started from
the PC through the API gets none of them, so the dashboard applies the tools and
TCPs from this file itself (see drl_remote.py).

File layout (little-endian): int32 entry count, then entries:
    char key[32]; int32 type; value
types: 1 bool (int32), 2 int32, 3 float32, 5 string (int32 length + bytes),
       6 array (int32 count + typed values without keys), 7 object (int32 count + entries)
"""
import struct

KEY = 32


class RcmError(Exception):
    pass


def _value(d, p, t):
    if t in (1, 2):
        return struct.unpack_from('<i', d, p)[0], p + 4
    if t == 3:
        return struct.unpack_from('<f', d, p)[0], p + 4
    if t == 4:
        return struct.unpack_from('<d', d, p)[0], p + 8
    if t == 5:
        n = struct.unpack_from('<i', d, p)[0]
        return d[p + 4:p + 4 + n].decode('utf-8', 'replace'), p + 4 + n
    if t == 6:
        n = struct.unpack_from('<i', d, p)[0]
        p += 4
        out = []
        for _ in range(n):
            tt = struct.unpack_from('<i', d, p)[0]
            v, p = _value(d, p + 4, tt)
            out.append(v)
        return out, p
    if t == 7:
        n = struct.unpack_from('<i', d, p)[0]
        return _entries(d, p + 4, n)
    raise RcmError(f'unknown value type {t} at byte {p}')


def _entries(d, p, n):
    obj = []                                  # list of (key, value): keys repeat (ItemArray items)
    for _ in range(n):
        key = d[p:p + KEY].split(b'\0', 1)[0].decode('ascii', 'replace')
        t = struct.unpack_from('<i', d, p + KEY)[0]
        v, p = _value(d, p + KEY + 4, t)
        obj.append((key, v))
    return obj, p


def parse(path):
    d = open(path, 'rb').read()
    n = struct.unpack_from('<i', d, 0)[0]
    obj, end = _entries(d, 4, n)
    # DART-Studio can leave old bytes after the data when a save is shorter than the
    # previous one; the configuration ends where the top-level entries end.
    if not any(k == 'TargetModel' for k, _ in obj):
        raise RcmError(f'{path}: not a DART-Studio robot configuration (no TargetModel)')
    return obj


def _get(obj, key, default=None):
    for k, v in obj:
        if k == key:
            return v
    return default


def _items(obj, section):
    """WorkcellData items of a section such as Tool > ToolWeight > ItemArray."""
    arr = _get(obj, 'ItemArray', [])
    out = []
    for it in arr if isinstance(arr, list) else []:
        if isinstance(it, list):                      # one object per item: Version + WorkcellData
            wd = _get(it, 'WorkcellData')
            if isinstance(wd, list):
                out.append(wd)
        elif isinstance(it, tuple) and it[0] == 'WorkcellData':
            out.append(it[1])
    return out


def _vector(obj, key):
    v = _get(obj, key)
    if isinstance(v, list):
        vec = _get(v, 'Vector') if v and isinstance(v[0], tuple) else v
        if isinstance(vec, list):
            return [round(float(x), 4) for x in vec]
    return None


def workcell(path):
    """Tools and TCPs of a .rcm file:
    {'model': 'A0509S', 'tools': [{'name', 'weight_kg', 'cog_mm', 'inertia', 'selected'}],
     'tcps': [{'name', 'pos', 'selected'}]}"""
    root = parse(path)
    out = {'file': path, 'model': None, 'tools': [], 'tcps': []}

    def walk(obj):
        for k, v in obj:
            if k == 'TargetModel' and isinstance(v, str) and not out['model']:
                out['model'] = v
            if k == 'ToolWeight' and isinstance(v, list):
                for it in _items(v, 'ToolWeight'):
                    out['tools'].append({
                        'name': _get(it, 'ItemName'), 'weight_kg': round(float(_get(it, 'Weight', 0.0)), 4),
                        'cog_mm': _vector(it, 'CenterOfGravity') or [0.0, 0.0, 0.0],
                        'inertia': (_vector(it, 'Inertia') if _get(it, 'IsInertiaEnabled') else None) or [0.0] * 6,
                        'selected': bool(_get(it, 'IsSelected'))})
            elif k == 'ToolCenter' and isinstance(v, list):
                for it in _items(v, 'ToolCenter'):
                    out['tcps'].append({'name': _get(it, 'ItemName'),
                                        'pos': _vector(it, 'ToolCenterPosition') or [0.0] * 6,
                                        'selected': bool(_get(it, 'IsSelected'))})
            elif isinstance(v, list) and v and isinstance(v[0], tuple):
                walk(v)
    walk(root)
    return out


if __name__ == '__main__':
    import json
    import sys
    print(json.dumps(workcell(sys.argv[1]), indent=1))
