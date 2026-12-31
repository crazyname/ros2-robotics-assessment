"""Transfer a measured visual stop to the arm in the isolated local profile."""
from math import dist, isfinite
from time import monotonic_ns

from m1_manipulation_floor import measure_floor
from m1_navigation import require


def pick(node, proof):
    require(node.local_mode in ('pick', 'deliver', 'deliver_all') and node.docking and node.summary.get('docked')
            and node.zero and node.passive_motion is None and node.camera_holding,
            'unqualified_pick_entry')
    arm = node.parked_arm
    node.arm_task = arm
    station = None

    def ready():
        nonlocal station
        if monotonic_ns()-node.last_write >= 50_000_000:
            node.write()
        require(arm.stage == 'idle', 'arm_initial_fault')
        if not arm.ready():
            return False
        lock = node.local_lock(proof, node.docking.anchor)
        if not lock:
            return False
        world, fix, row, point, _, _ = lock
        stamp = fix[0]
        if stamp != node.pair[0] or not node.rack_probe.current(stamp, monotonic_ns()):
            return False
        yaw = row.get('box_yaw_rad')
        require(yaw is not None and isfinite(yaw) and abs(yaw) < .05
                and dist(world,node.docking.anchor) <= .012, 'pick_identity_or_orientation')
        floor = measure_floor(node.rack_probe.clouds[stamp], outer=abs(fix[2][1]) > 1.)
        station = floor.station(fix[2], (*point[:2], yaw))
        require(station.stamp_ns == stamp and node.exclusive(), 'pick_unbound_station')
        node.record('pick_station', stamp=stamp, pose=fix[2], box=station.box_xyyaw,
                    floor_z=floor.floor_z, counts=floor.counts)
        return True

    def held():
        if monotonic_ns()-node.last_write >= 50_000_000:
            node.write()
        stage = arm.tick()
        if node.local_mode in ('deliver', 'deliver_all') and stage == 'approaching' and 'camera' in node.children:
            node.finish_delivery_camera()
        require(stage != 'fault', 'pick_fault:'+str(arm.fault_reason))
        return stage == 'carrying' and node.sealed is True and arm.sealed is True

    try:
        node.wait_for(ready, 5., 'no_current_pick_station')
        node.vision_floor_ns = None
        node.summary.update(pickup_authorized=True)
        arm.start_pick(station)
        node.wait_for(held, 45., 'pick_timeout', require_pair=False)
        node.wait_for(lambda: node.rack_probe.current(node.pair[0], monotonic_ns()),
                      3., 'post_pick_wall_timeout', require_pair=False)
        node.summary.update(lift_confirmed=True, attachment=arm.attachment)
        node.record('pick_lifted', attachment=arm.attachment, stamp=arm.stamp)
    except BaseException:
        arm.cancel('pick_interrupted')
        raise
    finally:
        node.write()
