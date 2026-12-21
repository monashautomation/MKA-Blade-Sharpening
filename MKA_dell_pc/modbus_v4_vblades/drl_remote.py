"""
drl_remote.py - start, stop and pause the robot's DRL program from the PC.

Uses Doosan's PC library DRFL (API-DRFL, https://github.com/doosan-robotics/API-DRFL)
through ctypes, so no compiler is needed on Windows. The PC sends the text of
modbus.drl to the controller (drl_start), so the robot always runs the file that
sits next to the backend.

Setup (Windows, 64-bit Python):
    Copy from API-DRFL/library/Windows/64bits into a folder named  drfl  next to the
    backend:  DRFLWin64.dll, PocoFoundation64.dll, PocoNet64.dll
    (or point the environment variable DRFL_DIR at the folder holding them).
Linux: build a shared library from libDRFL.a and set DRFL_LIB to it:
    g++ -shared -o libdrfl.so -Wl,--whole-archive libDRFL.a -Wl,--no-whole-archive \
        -L<dir> -lPocoNet -lPocoFoundation -lpthread -Wl,-rpath,<dir>

Robot side: the controller must be reachable on TCP 12345 and in Auto mode
(teach pendant key/menu). The PC asks for control; whoever holds it (the pendant,
or DART-Studio when it is connected) gets a pop-up to accept. When they ask for
control back, the PC hands it over. Works with DRCF v2 controllers (e.g. GF02120200
= v2.12.2) and v3: none of the functions used here differ between the two.

Only these C functions of the library are used (all exported by name):
    _CreateRobotControl _DestroyRobotControl _open_connection _close_connection
    _setup_monitoring_version _get_system_version _get_library_version
    _manage_access_control _get_robot_state _get_robot_mode _set_robot_mode
    _set_robot_system _set_robot_control _drl_start _drl_stop _drl_pause _drl_resume
    _get_program_state _get_last_alarm _set_on_monitoring_access_control
    _set_on_monitoring_state _set_on_program_stopped _set_on_disconnected
"""
import ctypes
import os
import re
import struct
import sys
import threading
import time

DRFL_PORT = 12345

# ── enum values (API-DRFL include/DRFC.h) ─────────────────────────────────────
ROBOT_SYSTEM_REAL = 0
ROBOT_MODE_MANUAL, ROBOT_MODE_AUTONOMOUS = 0, 1
MODE_NAMES = {0: 'MANUAL', 1: 'AUTO', 2: 'RECOVERY', 3: 'BACKDRIVE', 4: 'MEASURE', 5: 'INITIALIZE'}
STATE_INITIALIZING, STATE_STANDBY, STATE_MOVING, STATE_SAFE_OFF = 0, 1, 2, 3
STATE_SAFE_STOP, STATE_EMERGENCY_STOP, STATE_SAFE_STOP2, STATE_SAFE_OFF2 = 5, 6, 9, 10
STATE_NAMES = {0: 'INITIALIZING', 1: 'STANDBY', 2: 'MOVING', 3: 'SERVO OFF', 4: 'TEACHING',
               5: 'PROTECTIVE STOP', 6: 'EMERGENCY STOP', 7: 'HOMING', 8: 'RECOVERY',
               9: 'PROTECTIVE STOP 2', 10: 'SERVO OFF 2', 15: 'NOT READY'}
MANAGE_FORCE_REQUEST, MANAGE_REQUEST, MANAGE_RESPONSE_YES, MANAGE_RESPONSE_NO = 0, 1, 2, 3
ACCESS_REQUEST, ACCESS_DENY, ACCESS_GRANT, ACCESS_LOSS = 0, 1, 2, 3
ACCESS_NAMES = {0: 'pendant asking', 1: 'refused', 2: 'PC', 3: 'pendant'}   # who has control
PROGRAM_PLAY, PROGRAM_STOP, PROGRAM_HOLD = 0, 1, 2
PROGRAM_NAMES = {0: 'RUNNING', 1: 'STOPPED', 2: 'PAUSED'}
STOP_CAUSE_NAMES = {0: 'ended normally', 1: 'stopped', 2: 'stopped on an error'}
CONTROL_SERVO_ON = 3
STOP_TYPE_SLOW = 2

MAX_SYMBOL_SIZE = 32
MAX_STRING_SIZE = 256


class LOG_ALARM(ctypes.Structure):          # DRFS.h, #pragma pack(1)
    _pack_ = 1
    _fields_ = [('_iLevel', ctypes.c_ubyte), ('_iGroup', ctypes.c_ubyte), ('_iIndex', ctypes.c_uint),
                ('_szParam', (ctypes.c_char * MAX_STRING_SIZE) * 3)]


class ControlDenied(Exception):
    """The pendant operator refused the control request: never offer to force it."""


CB_INT = ctypes.CFUNCTYPE(None, ctypes.c_int)
CB_VOID = ctypes.CFUNCTYPE(None)

_ASCII = {'\u2014': '-', '\u2013': '-', '\u2192': '->', '\u2190': '<-', '\u00b0': ' deg', '\u2264': '<=',
          '\u2265': '>=', '\u00d7': 'x', '\u00b5': 'u', '\u2018': "'", '\u2019': "'", '\u201c': '"',
          '\u201d': '"', '\u2026': '...', '\u00b1': '+/-', '\u2248': '~', '\u2260': '!='}


def format_version(raw):
    """'GF02120200' (how Doosan controllers report it) -> 'v2.12.2 (GF02120200)'."""
    m = re.match(r'^[A-Z]{2}(\d{2})(\d{2})(\d{2})(\d{2})$', raw or '')
    if not m:
        return raw
    return f'v{int(m.group(1))}.{int(m.group(2))}.{int(m.group(3))} ({raw})'


def prepare_program(path):
    """Read a .drl file and return (text, info) ready for drl_start: plain ASCII,
    CR-LF line ends (as Doosan's examples send them)."""
    raw = open(path, 'rb').read()
    text = raw.decode('utf-8', errors='replace')
    changed = 0
    out = []
    for ch in text:
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.append(_ASCII.get(ch, '?'))
            changed += 1
    text = ''.join(out).replace('\r\n', '\n').replace('\r', '\n').replace('\n', '\r\n')
    info = {'file': os.path.basename(path), 'bytes': len(raw), 'lines': text.count('\r\n') + 1,
            'non_ascii_replaced': changed, 'modified': time.strftime('%Y-%m-%d %H:%M:%S',
                                                                     time.localtime(os.path.getmtime(path)))}
    return text, info


def _find_library(here):
    """Path of the DRFL shared library, or (None, reason)."""
    env = os.environ.get('DRFL_LIB')
    if env:
        return (env, None) if os.path.isfile(env) else (None, f'DRFL_LIB={env} not found')
    win = sys.platform.startswith('win')
    names = ['DRFLWin64.dll'] if win else ['libdrfl.so', 'libDRFL.so']
    dirs = [d for d in (os.environ.get('DRFL_DIR'), os.path.join(here, 'drfl'), here) if d]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                return p, None
    where = ' or '.join(os.path.join(d, names[0]) for d in dirs)
    return None, f'Doosan DRFL library not found ({where})'


class DrlRemote:
    """One connection to the robot controller through DRFL. Thread-safe."""

    def __init__(self, here=None, lib_path=None, log=print):
        self.here = here or os.path.dirname(os.path.abspath(__file__))
        self.log = log
        self.lib = None
        self.ctrl = None
        self.lib_path = None
        self.load_error = None
        self._lock = threading.RLock()
        self._cbs = []
        self.ip = None
        self.connected = False
        self.access = None              # last access-control event
        self.robot_state_cb = None
        self.last_stop = None           # {'cause':..., 'time':..., 'alarm':...}
        self.last_error = None
        self.controller_version = None
        self.library_version = None
        self.started = None             # {'file':..., 'time':...}
        self.workcell_log = []          # what the last start registered / selected
        self.has_workcell = False
        self._load(lib_path)

    # ── library ────────────────────────────────────────────────────────────
    def _load(self, lib_path=None):
        if struct.calcsize('P') != 8:
            self.load_error = 'needs 64-bit Python (the DRFL library is 64-bit)'
            return
        path, why = (lib_path, None) if lib_path else _find_library(self.here)
        if not path:
            self.load_error = why
            return
        try:
            d = os.path.dirname(os.path.abspath(path))
            if sys.platform.startswith('win'):
                if hasattr(os, 'add_dll_directory'):
                    os.add_dll_directory(d)          # PocoFoundation64.dll / PocoNet64.dll beside it
                os.environ['PATH'] = d + os.pathsep + os.environ.get('PATH', '')
            lib = ctypes.CDLL(path)
            self._bind(lib)
            self.lib, self.lib_path = lib, path
        except Exception as e:                       # missing Poco DLLs, wrong bitness, ...
            self.load_error = f'could not load {os.path.basename(path)}: {e}'

    def _bind(self, L):
        P, B, I = ctypes.c_void_p, ctypes.c_bool, ctypes.c_int
        sig = {
            '_CreateRobotControl': ([], P), '_DestroyRobotControl': ([P], None),
            '_open_connection': ([P, ctypes.c_char_p, ctypes.c_uint], B), '_close_connection': ([P], B),
            '_setup_monitoring_version': ([P, I], B), '_get_system_version': ([P, P], B),
            '_get_library_version': ([P], ctypes.c_char_p),
            '_manage_access_control': ([P, I], B),
            '_get_robot_state': ([P], I), '_get_robot_mode': ([P], I), '_set_robot_mode': ([P, I], B),
            '_set_robot_system': ([P, I], B), '_set_robot_control': ([P, I], B),
            '_drl_start': ([P, I, ctypes.c_char_p], B), '_drl_stop': ([P, ctypes.c_ubyte], B),
            '_drl_pause': ([P], B), '_drl_resume': ([P], B), '_get_program_state': ([P], I),
            '_get_last_alarm': ([P], ctypes.POINTER(LOG_ALARM)),
            '_set_on_monitoring_access_control': ([P, CB_INT], None),
            '_set_on_monitoring_state': ([P, CB_INT], None),
            '_set_on_program_stopped': ([P, CB_INT], None),
            '_set_on_disconnected': ([P, CB_VOID], None),
        }
        for name, (args, res) in sig.items():
            f = getattr(L, name)                     # AttributeError = wrong / old library
            f.argtypes, f.restype = args, res
        FA = ctypes.POINTER(ctypes.c_float)
        self.has_workcell = True
        for name, (args, res) in {
                '_add_tool': ([P, ctypes.c_char_p, ctypes.c_float, FA, FA], B), '_del_tool': ([P, ctypes.c_char_p], B),
                '_set_tool': ([P, ctypes.c_char_p], B), '_get_tool': ([P], ctypes.c_char_p),
                '_add_tcp': ([P, ctypes.c_char_p, FA], B), '_del_tcp': ([P, ctypes.c_char_p], B),
                '_set_tcp': ([P, ctypes.c_char_p], B), '_get_tcp': ([P], ctypes.c_char_p)}.items():
            f = getattr(L, name, None)
            if f is None:
                self.has_workcell = False
                continue
            f.argtypes, f.restype = args, res

    @property
    def available(self):
        return self.lib is not None

    # ── callbacks (run on the library's own threads) ───────────────────────
    def _on_access(self, ev):
        self.access = int(ev)
        if ev == ACCESS_REQUEST:
            # the teach pendant (or another client) asks for control: always hand it over,
            # from a separate thread (never call into the library from its callback)
            self.log('🤝 DRFL: the pendant asked for control — handing it back')
            threading.Thread(target=self._respond_yes, daemon=True).start()
        elif ev == ACCESS_LOSS:
            self.log('🤝 DRFL: control passed to the pendant / another client')

    def _respond_yes(self):
        try:
            with self._lock:
                if self.ctrl:
                    self.lib._manage_access_control(self.ctrl, MANAGE_RESPONSE_YES)
        except Exception as e:
            self.log(f'⚠ DRFL: hand-back failed: {e}')

    def _on_state(self, st):
        self.robot_state_cb = int(st)

    def _on_stopped(self, cause):
        stop = {'cause': STOP_CAUSE_NAMES.get(int(cause), f'cause {int(cause)}'),
                'time': time.strftime('%H:%M:%S'), 'alarm': None}
        if int(cause) == 2:
            stop['alarm'] = self._read_alarm()
        self.last_stop = stop
        self.log(f"🛑 DRFL: robot program {stop['cause']}" + (f" — {stop['alarm']}" if stop['alarm'] else ''))

    def _on_disconnected(self):
        self.connected = False
        self.access = None
        self.log('🔌 DRFL: connection to the controller closed')

    def _read_alarm(self):
        try:
            p = self.lib._get_last_alarm(self.ctrl)
            if not p:
                return None
            a = p.contents
            params = [bytes(x.value).decode('ascii', 'replace') if hasattr(x, 'value') else ''
                      for x in a._szParam]
            params = [s for s in params if s]
            return f"alarm {a._iGroup}-{a._iIndex}" + (f" ({', '.join(params)})" if params else '')
        except Exception:
            return None

    # ── connection / control ───────────────────────────────────────────────
    def _connect(self, ip):
        if not self.available:
            raise RuntimeError(self.load_error or 'DRFL library not loaded')
        if self.connected and self.ctrl and self.ip == ip:
            return
        self._disconnect()
        self.ctrl = self.lib._CreateRobotControl()
        if not self.ctrl:
            raise RuntimeError('DRFL: could not create a robot control handle')
        self._cbs = [CB_INT(self._on_access), CB_INT(self._on_state), CB_INT(self._on_stopped),
                     CB_VOID(self._on_disconnected)]                  # keep references alive
        self.lib._set_on_monitoring_access_control(self.ctrl, self._cbs[0])
        self.lib._set_on_monitoring_state(self.ctrl, self._cbs[1])
        self.lib._set_on_program_stopped(self.ctrl, self._cbs[2])
        self.lib._set_on_disconnected(self.ctrl, self._cbs[3])
        if not self.lib._open_connection(self.ctrl, ip.encode('ascii'), DRFL_PORT):
            self._destroy()
            raise RuntimeError(f'cannot reach the robot controller at {ip}:{DRFL_PORT} '
                               f'(Auto mode? network? another PC connected?)')
        self.ip, self.connected = ip, True
        try:
            self.lib._setup_monitoring_version(self.ctrl, 1)
        except Exception:
            pass
        self.library_version = self._lib_version()
        self.controller_version = self._ctrl_version()
        self.log(f'🔌 DRFL connected to {ip}:{DRFL_PORT} — controller {self.controller_version}, '
                 f'library {self.library_version}')

    def _lib_version(self):
        try:
            v = self.lib._get_library_version(self.ctrl)
            return v.decode('ascii', 'replace') if v else None
        except Exception:
            return None

    def _ctrl_version(self):
        try:
            buf = ctypes.create_string_buffer(64 * MAX_SYMBOL_SIZE)   # SYSTEM_VERSION is smaller
            if self.lib._get_system_version(self.ctrl, ctypes.cast(buf, ctypes.c_void_p)):
                raw = buf.raw[MAX_SYMBOL_SIZE:2 * MAX_SYMBOL_SIZE]     # _szController
                return format_version(raw.split(b'\0', 1)[0].decode('ascii', 'replace')) or None
        except Exception:
            pass
        return None

    def _take_control(self, force, timeout):
        if self.access == ACCESS_GRANT:
            return
        self.lib._manage_access_control(self.ctrl, MANAGE_FORCE_REQUEST if force else MANAGE_REQUEST)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.access == ACCESS_GRANT:
                return
            if self.access == ACCESS_DENY:
                raise ControlDenied('the pendant operator refused the control request')
            time.sleep(0.1)
        raise PermissionError('control was not granted — accept the request on the teach pendant '
                              '(or in DART-Studio, if it is connected)')

    def _disconnect(self):
        if self.ctrl:
            try:
                self.lib._close_connection(self.ctrl)
            except Exception:
                pass
            self._destroy()
        self.connected, self.access = False, None

    def _destroy(self):
        try:
            if self.ctrl:
                self.lib._DestroyRobotControl(self.ctrl)
        except Exception:
            pass
        self.ctrl = None

    def _farr(self, vals, n):
        vals = list(vals or [])[:n] + [0.0] * max(0, n - len(vals or []))
        return (ctypes.c_float * n)(*[float(v) for v in vals])

    def _apply_workcell(self, wc, tcp=None, tool=None):
        """Register the tools and TCPs of a DART-Studio .rcm on the controller (an
        existing entry with the same name is replaced) and select the TCP / tool to start
        with. Robot must be in manual mode. Returns log lines; raises if the TCP to
        select cannot be selected."""
        L, c, log = self.lib, self.ctrl, []
        if not self.has_workcell:
            raise RuntimeError('this DRFL library has no tool/TCP functions')
        for t in (wc or {}).get('tools', []):
            n = t['name'].encode('ascii', 'replace')
            args = (c, n, float(t.get('weight_kg', 0.0)), self._farr(t.get('cog_mm'), 3), self._farr(t.get('inertia'), 6))
            ok = L._add_tool(*args)
            if not ok:                                   # already there: replace it
                L._del_tool(c, n)
                ok = L._add_tool(*args)
            log.append(f"tool {t['name']} ({t.get('weight_kg', 0)} kg): {'registered' if ok else 'kept the controller copy'}")
        for t in (wc or {}).get('tcps', []):
            n = t['name'].encode('ascii', 'replace')
            ok = L._add_tcp(c, n, self._farr(t.get('pos'), 6))
            if not ok:
                L._del_tcp(c, n)
                ok = L._add_tcp(c, n, self._farr(t.get('pos'), 6))
            log.append(f"TCP {t['name']} {t.get('pos')}: {'registered' if ok else 'kept the controller copy'}")
        if tool:
            if not L._set_tool(c, tool.encode('ascii', 'replace')):
                raise RuntimeError(f"could not select tool '{tool}' on the controller")
            log.append(f'selected tool {tool}')
        if tcp:
            if not L._set_tcp(c, tcp.encode('ascii', 'replace')):
                raise RuntimeError(f"could not select TCP '{tcp}' on the controller (is it in the .rcm file?)")
            log.append(f'selected TCP {tcp}')
        for line in log:
            self.log('🔧 DRFL: ' + line)
        return log

    def _current(self, fn):
        try:
            v = getattr(self.lib, fn)(self.ctrl) if self.has_workcell else None
            return v.decode('ascii', 'replace') if v else None
        except Exception:
            return None

    # ── public ─────────────────────────────────────────────────────────────
    def run(self, program_text, ip, file_info=None, force=False, control_timeout=20.0,
            workcell=None, tcp=None, tool=None):
        """Connect, take control, servo on if needed, apply the DART-Studio workcell
        (tools + TCPs, select tcp / tool), Auto mode, start the program."""
        with self._lock:
            self.last_error = None
            try:
                self._connect(ip)
                if self.lib._get_program_state(self.ctrl) in (PROGRAM_PLAY, PROGRAM_HOLD):
                    raise RuntimeError('a program is already running on the controller — stop it first')
                self._take_control(force, control_timeout)
                st = self.lib._get_robot_state(self.ctrl)
                if st in (STATE_SAFE_STOP, STATE_SAFE_STOP2):
                    raise RuntimeError('the robot is in a protective stop — reset it on the pendant first')
                if st == STATE_EMERGENCY_STOP:
                    raise RuntimeError('the robot is in emergency stop — release it and reset on the pendant')
                if st in (STATE_SAFE_OFF, STATE_SAFE_OFF2):
                    self.log('⚡ DRFL: servo on')
                    self.lib._set_robot_control(self.ctrl, CONTROL_SERVO_ON)
                    t0 = time.time()
                    while time.time() - t0 < 15 and self.lib._get_robot_state(self.ctrl) != STATE_STANDBY:
                        time.sleep(0.2)
                    st = self.lib._get_robot_state(self.ctrl)
                if st != STATE_STANDBY:
                    raise RuntimeError(f"the robot is not ready ({STATE_NAMES.get(st, st)}) — it must be in "
                                       f"standby to start a program")
                if workcell or tcp or tool:
                    if self.lib._get_robot_mode(self.ctrl) != ROBOT_MODE_MANUAL:
                        self.lib._set_robot_mode(self.ctrl, ROBOT_MODE_MANUAL)   # settings change in manual
                    self.workcell_log = self._apply_workcell(workcell, tcp, tool)
                if not self.lib._set_robot_mode(self.ctrl, ROBOT_MODE_AUTONOMOUS):
                    raise RuntimeError('the controller would not switch to Auto mode')
                self.lib._set_robot_system(self.ctrl, ROBOT_SYSTEM_REAL)
                self.last_stop = None
                if not self.lib._drl_start(self.ctrl, ROBOT_SYSTEM_REAL, program_text.encode('ascii', 'replace')):
                    raise RuntimeError('the controller refused to start the program')
                t0 = time.time()
                while time.time() - t0 < 5 and self.lib._get_program_state(self.ctrl) != PROGRAM_PLAY:
                    if self.last_stop:                 # stopped straight away (syntax error...)
                        raise RuntimeError(f"the program {self.last_stop['cause']}"
                                           + (f" — {self.last_stop['alarm']}" if self.last_stop['alarm'] else ''))
                    time.sleep(0.1)
                self.started = dict(file_info or {}, time=time.strftime('%H:%M:%S'))
                return {'success': True, 'message': f"Robot program started ({(file_info or {}).get('file', 'DRL')})"}
            except ControlDenied as e:
                self.last_error = str(e)
                return {'success': False, 'message': str(e), 'need_force': False}
            except PermissionError as e:          # nobody answered on the pendant
                self.last_error = str(e)
                return {'success': False, 'message': str(e), 'need_force': not force}
            except Exception as e:
                self.last_error = str(e)
                return {'success': False, 'message': str(e)}

    def _simple(self, fn, verb, *args):
        with self._lock:
            if not (self.available and self.connected and self.ctrl):
                return {'success': False, 'message': 'not connected to the controller (press RUN PROGRAM first)'}
            if self.access != ACCESS_GRANT:            # the pendant took control back: ask for it again
                try:
                    self._take_control(False, 10.0)
                except Exception as e:
                    msg = f'the pendant has control — {verb.split()[0]} the program there, or accept the request ({e})'
                    self.last_error = msg
                    return {'success': False, 'message': msg}
            try:
                ok = bool(getattr(self.lib, fn)(self.ctrl, *args))
            except Exception as e:
                ok, e_msg = False, str(e)
            else:
                e_msg = None
            msg = f'Robot program {verb}' if ok else (e_msg or f'the controller refused to {verb.split()[0]} the program')
            if not ok:
                self.last_error = msg
            return {'success': ok, 'message': msg}

    def stop(self):
        r = self._simple('_drl_stop', 'stopped', STOP_TYPE_SLOW)
        if r['success']:
            self.started = None
        return r

    def pause(self):
        return self._simple('_drl_pause', 'paused')

    def resume(self):
        return self._simple('_drl_resume', 'resumed')

    def release(self):
        """Close the connection: control goes back to the pendant. The program keeps
        whatever state it is in on the controller."""
        with self._lock:
            was = self.connected
            self._disconnect()
            return {'success': True, 'message': 'Disconnected from the controller — control is free for the pendant'
                    if was else 'Not connected'}

    def status(self):
        s = {'available': self.available, 'load_error': self.load_error, 'lib': self.lib_path,
             'connected': self.connected, 'ip': self.ip, 'port': DRFL_PORT,
             'access': ACCESS_NAMES.get(self.access) if self.access is not None else None,
             'has_control': self.access == ACCESS_GRANT,
             'controller_version': self.controller_version, 'library_version': self.library_version,
             'robot_state': None, 'robot_mode': None, 'program': None,
             'last_stop': self.last_stop, 'last_error': self.last_error, 'started': self.started,
             'workcell_log': self.workcell_log, 'tcp': None, 'tool': None, 'windows': os.name == 'nt'}
        if self.available and self.connected and self.ctrl:
            got = self._lock.acquire(timeout=0.5)        # never block the dashboard poll for long
            if got:
                try:
                    st = self.lib._get_robot_state(self.ctrl)
                    s['robot_state'] = STATE_NAMES.get(st, str(st))
                    s['robot_mode'] = MODE_NAMES.get(self.lib._get_robot_mode(self.ctrl))
                    ps = self.lib._get_program_state(self.ctrl)
                    s['program'] = PROGRAM_NAMES.get(ps, str(ps))
                    s['tcp'], s['tool'] = self._current('_get_tcp'), self._current('_get_tool')
                    if ps == PROGRAM_STOP:
                        self.started = None
                except Exception as e:
                    s['last_error'] = f'status read failed: {e}'
                finally:
                    self._lock.release()
        return s
