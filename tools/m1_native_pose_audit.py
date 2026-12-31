#!/usr/bin/env python3
"""Audit-only stock Gazebo chassis evidence. No ROS node or command path.

Keep the tape in private process memory. This optional sandbox supervisor
runs the unchanged Mission child and exports only after all children exit.
"""
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
from time import monotonic, monotonic_ns, sleep

TOPIC = '/world/training_room/dynamic_pose/info'
MODEL = 'training_robot'
BIN_NS, RACK_BIN_NS, SHORT_BIN_NS = 20_000_000, 15_000_000, 10_000_000
MAX_ROWS, MAX_BYTES = 8_000, 2*1024*1024
if os.getenv('M1_LOCAL_MODE') in ('rack', 'search', 'dock', 'pick'):
    MAX_ROWS, MAX_BYTES = 20_000, 5*1024*1024
elif os.getenv('M1_LOCAL_MODE') == 'deliver':
    # Up to 1600 sim seconds at 10 ms for the chassis, 20 ms for each cargo, plus startup.
    MAX_ROWS, MAX_BYTES = 160_000, 40*1024*1024
elif os.getenv('M1_LOCAL_MODE') == 'deliver_all':
    # Up to 5000 sim seconds for continuous 4-item delivery + 3 returns.
    MAX_ROWS, MAX_BYTES = 500_000, 140*1024*1024
TARGET_CLASS = (
    os.getenv('M1_TARGET_CLASSES', 'tool,instrument,food,medicine').split(',')[0].strip()
    if os.getenv('M1_LOCAL_MODE') == 'deliver_all'
    else os.getenv('M1_TARGET_CLASS', 'tool')
)
MISSION = ('/usr/bin/python3', '-B', 'tools/m1.py', TARGET_CLASS)
ROOT = Path('/work/mission')
OUTPUT = Path('/capture/m1')
TAPE_NAME = 'native-chassis-audit.json'
FIELDS = ('sim_ns', 'receipt_steady_ns', 'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw')


def native_stamp(message):
    if not message.HasField('header') or not message.header.HasField('stamp'):
        raise ValueError('missing_native_stamp')
    t = message.header.stamp
    if type(t.sec) is not int or type(t.nsec) is not int or not (t.sec >= 0 and 0 <= t.nsec < 10**9):
        raise ValueError('invalid_native_stamp')
    return t.sec*10**9+t.nsec


def capture_bin_ns():
    if os.getenv('M1_LOCAL_MODE') in ('rack', 'search', 'dock', 'pick', 'deliver', 'deliver_all'):
        return SHORT_BIN_NS
    # Denser evidence only in the named passive holdouts; no capacity or
    # acceptance change if the originals still leave a coverage gap.
    if not all(os.getenv(k) == '1' for k in ('M1_PASSIVE_ODOM','M1_PASSIVE_AMCL_OMNI')):
        return BIN_NS
    if os.getenv('M1_APRON_CALIBRATION') == '1':
        return SHORT_BIN_NS
    if (not os.getenv('M1_FACE_OBSERVE') and all(os.getenv(k) == '1' for k in
            ('M1_RACK_FRONT_VIEW','M1_RACK_SEARCH','M1_VISUAL_ALIGN'))):
        return RACK_BIN_NS
    return BIN_NS


class ChassisTape:
    def __init__(self, bin_ns=BIN_NS, *, model=MODEL):
        self.model = model
        if bin_ns not in (BIN_NS, RACK_BIN_NS, SHORT_BIN_NS):
            raise ValueError('invalid_native_audit_bin')
        self.bin_ns = bin_ns
        self.lock = threading.Lock()
        self.model_id = self.last = self.last_bin = self.failure = None
        self.rows = []
        self.capped = self.closed = False

    def receive(self, message):
        received = monotonic_ns()
        with self.lock:
            if self.closed or self.failure or self.capped:
                return
            try:
                models = [p for p in message.pose if p.name == self.model]
                if not models:
                    return
                if len(models) != 1 or models[0].id <= 0:
                    raise ValueError('ambiguous_native_chassis')
                pose = models[0]
                if self.model_id is None:
                    self.model_id = pose.id
                if pose.id != self.model_id:
                    raise ValueError('changed_native_chassis')
                stamp = native_stamp(message)
                p, q = pose.position, pose.orientation
                xyzq = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
                if not all(map(math.isfinite, xyzq)) or abs(math.hypot(*xyzq[3:])-1.) > 1e-4:
                    raise ValueError('invalid_native_chassis_pose')
                if self.last is not None:
                    before, before_rx, *previous = self.last
                    if stamp < before or received <= before_rx:
                        raise ValueError('nonmonotonic_native_chassis')
                    if stamp == before:
                        if xyzq != tuple(previous):
                            raise ValueError('conflicting_native_chassis')
                        return  # do not renew or store a duplicate native stamp
                self.last = (stamp, received, *xyzq)
                slot = stamp//self.bin_ns
                if slot != self.last_bin:
                    self.last_bin = slot
                    if len(self.rows) == MAX_ROWS:
                        self.capped = True
                    else:
                        self.rows.append(self.last)
            except (AttributeError, TypeError, ValueError) as exc:
                self.failure = str(exc) if isinstance(exc, ValueError) else 'invalid_native_pose_message'

    def close(self):
        with self.lock:
            self.closed = True

    def seal(self, mission_exit, exit_rx):
        with self.lock:
            if not self.closed:
                raise RuntimeError('audit_not_closed')
            rows = tuple(self.rows)
            failure = self.failure or (None if rows else 'no_native_chassis')
            model_id, capped = self.model_id, self.capped
        sealed_rx = monotonic_ns()
        if not 0 < exit_rx <= sealed_rx or (rows and rows[-1][1] > sealed_rx):
            raise ValueError('invalid_native_audit_fence')
        packed = json.dumps(rows, separators=(',', ':'), allow_nan=False)
        result = dict(schema='stock_gz_chassis_pose_audit/v1', topic=TOPIC, model=self.model,
                      model_id=model_id, bin_ns=self.bin_ns, fields=FIELDS,
                      rows_sha256=hashlib.sha256(packed.encode('ascii')).hexdigest(),
                      rows=rows, capped=capped, failure=failure, mission_exit=mission_exit,
                      mission_exit_rx_ns=exit_rx, audit_sealed_rx_ns=sealed_rx)
        if os.getenv('M1_LOCAL_MODE') in ('deliver', 'deliver_all'):
            result['local_mode'] = os.getenv('M1_LOCAL_MODE')
        body = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if len(body.encode('ascii'))+1 > MAX_BYTES:
            raise ValueError('native_chassis_tape_too_large')
        return body, failure


def private_supervisor():
    # Linux per-process flags, inside the same already isolated sandbox.
    # A Mission child may not inspect the observer's resident pose tape.
    status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines()
                  if ':' in line)
    if any(int(status[key], 16) & (1 << 19) for key in ('CapEff', 'CapPrm')):
        raise RuntimeError('native_audit_ptrace_capability')
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise RuntimeError('native_audit_unwaitable_children')
    lib = ctypes.CDLL(None, use_errno=True)
    prctl = lib.prctl
    prctl.argtypes = (ctypes.c_int, *(ctypes.c_ulong,)*4)
    prctl.restype = ctypes.c_int

    def call(option, value=0):
        result = prctl(option, value, 0, 0, 0)
        if result < 0:
            raise OSError(ctypes.get_errno(), 'native_audit_prctl')
        return result

    call(4, 0)  # PR_SET_DUMPABLE
    if call(3) != 0:  # PR_GET_DUMPABLE
        raise RuntimeError('native_audit_not_private')
    call(36, 1)  # PR_SET_CHILD_SUBREAPER
    enabled = ctypes.c_int(0)
    call(37, ctypes.addressof(enabled))  # PR_GET_CHILD_SUBREAPER
    if enabled.value != 1:
        raise RuntimeError('native_audit_not_subreaper')


def descendants_drained():
    # Called only after Popen.wait reaps Mission itself. Its adopted
    # descendants must also have exited before any tape is exported.
    deadline = monotonic()+1.
    while True:
        try:
            child, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:  # ECHILD, not an extant child with no exit yet
            return True
        if child == 0:
            if monotonic() >= deadline:
                return False
            sleep(.025)


def export(body, name=TAPE_NAME):
    root_fd = os.open(OUTPUT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        fd = os.open(name, flags, 0o600, dir_fd=root_fd)
        with os.fdopen(fd, 'w', encoding='ascii', newline='\n') as f:
            f.write(body+'\n')
    finally:
        os.close(root_fd)


def main():
    if (Path.cwd() != ROOT or os.environ.get('M1_OUTPUT') != str(OUTPUT)
            or not os.environ.get('GZ_PARTITION', '').startswith('p11-forward-')):
        raise ValueError('native_audit_outside_scope')
    private_supervisor()
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    capture = ChassisTape(capture_bin_ns())
    cargo = []
    if os.getenv('M1_LOCAL_MODE') in ('pick', 'deliver', 'deliver_all'):
        cargo = [ChassisTape(model=f'cargo_{i}') for i in range(8)]

    last_slot = None

    def observe(message):
        nonlocal last_slot
        capture.receive(message)
        if not cargo or capture.failure or not capture.last:
            return
        slot = capture.last[0]//BIN_NS
        if slot == last_slot:
            return
        last_slot = slot
        for tape in cargo:
            tape.receive(message)

    node = Node()
    if not node.subscribe(Pose_V, TOPIC, observe):
        raise RuntimeError('native_chassis_subscription_unavailable')
    print('M1_NATIVE_CHASSIS_READY', file=sys.stderr, flush=True)
    # Exact inherited cwd, environment and stdio; no audit descriptor, file,
    # publisher or signal is given to the unchanged Mission executable.
    mission = subprocess.Popen(MISSION, close_fds=True)
    status = mission.wait()
    exit_rx = monotonic_ns()
    capture.close()
    try:
        if not descendants_drained():
            raise RuntimeError('native_audit_live_mission_descendants')
        if not node.unsubscribe(TOPIC):
            raise RuntimeError('native_chassis_unsubscribe_failed')
        body, failure = capture.seal(status, exit_rx)
        export(body)
        for tape in cargo:
            tape.close()
            payload, fault = tape.seal(status, exit_rx)
            export(payload, f'native-{tape.model}-audit.json')
            failure = failure or fault
        if failure:
            print('M1_NATIVE_CHASSIS_BLOCKED '+failure, file=sys.stderr, flush=True)
    except (OSError, RuntimeError, ValueError) as exc:
        print('M1_NATIVE_CHASSIS_BLOCKED '+str(exc), file=sys.stderr, flush=True)
    return status if status >= 0 else 128-status


if __name__ == '__main__':
    sys.exit(main())
