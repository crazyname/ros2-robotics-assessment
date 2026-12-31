"""Run deterministic physics acceptance; record failures as well as successes.

Usage from go2_ws: python tests/validate_physics.py runs/<new-run>
No ROS graph or hardware is required or claimed by this acceptance.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import math
from statistics import mean
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"go2_b3"))
from go2_b3.sim import DT, Go2Sim, JOINTS, PAYLOAD_MASS, MAX_VX, MAX_WZ

TARGET=np.array([.65,.27])
TARGET_RADIUS=.15

def yawdiff(a,b):
    return math.atan2(math.sin(b-a),math.cos(b-a))

def flat(s,phase):
    row={"t":round(s["t"],6),"phase":phase,"watchdog":s["watchdog"],"enabled":s["enabled"],"attached":s["attached"],
         "fault":s["fault"],"foot_contacts":sum(s["foot_contacts"]),"payload_error":s["payload_distance"]}
    for keys,values in ((("x","y","z"),s["position"]), (("roll","pitch","yaw"),s["rpy"]), (("vx_cmd","wz_cmd"),s["cmd"]),
                        (("vx_filtered","wz_filtered"),s["filtered"]), (("vx_world","vy_world","vz_world"),s["velocity"]),
                        (("payload_x","payload_y","payload_z"),s["payload"]), (("gyro_x","gyro_y","gyro_z"),s["gyro"]),
                        (("accel_x","accel_y","accel_z"),s["accel"])):
        row.update(zip(keys, values))
    for prefix,k in (("q","joints"),("qd","joint_vel"),("tau","efforts"),("qref","target")):
        row.update({prefix+"_"+n:v for n,v in zip(JOINTS,s[k])})
    return {k:(round(v,6) if isinstance(v,float) else v) for k,v in row.items()}

def run_case(out,name,loaded,turns,sim_factory=Go2Sim):
    s=sim_factory(loaded)
    phases=[("disabled",.5,None),("stand",2,None),("forward",5,(.13,0)),
            ("drop_cmd_stop",2,None),("hold",1,None)]
    if turns:
        phases += [("left",4,(0,.35)),("left_stop",2,(0,0)),
                   ("right",4,(0,-.35)),("right_stop",2,(0,0))]
    if loaded and not turns:
        phases += [("release_hold",2,None)]
    records=[]; checks={}; report={}; metrics={}
    def check(key,predicate):
        checks[key]=bool(predicate)
    max_angle=0.; max_error=0.; min_z=10.; max_tau_ratio=0.; max_q_error=0.
    airborne=False; fault_observed=False; early_detach=False
    turn_origin=None
    for phase,duration,cmd in phases:
        if phase=="stand":
            check("enable",s.enable(True))
        if phase=="release_hold":
            before=s.state()
            check("payload_over_target_before_release",np.linalg.norm(np.asarray(before["payload"][:2])-TARGET)<=TARGET_RADIUS)
            good,msg=s.release()
            check("release_at_stop",good)
            report["release_response"]=msg
        start=s.state()
        if phase in ("left", "right"):
            turn_origin=np.asarray(start["position"][:2])
        in_turn=phase in ("left", "right", "left_stop", "right_stop")
        peak_turn_drift=0.
        per_angle=[]; q_errors=[]; zvals=[]; qvals=[]; last=[]
        for i in range(round(duration/DT)):
            if cmd is not None and i%25==0:
                s.cmd_vel(*cmd)
            s.step()
            z=s.state()
            if in_turn:
                peak_turn_drift=max(peak_turn_drift,np.linalg.norm(np.asarray(z["position"][:2])-turn_origin))
            max_angle=max(max_angle,abs(z["rpy"][0]),abs(z["rpy"][1]))
            min_z=min(min_z,z["position"][2])
            max_q_error=max(max_q_error,max(np.abs(np.asarray(z["joints"])-z["target"])))
            max_tau_ratio=max(max_tau_ratio,max(np.abs(z["efforts"])/s.torque_limits[:,1]))
            per_angle.append(z["rpy"][:2])
            q_errors.append(np.asarray(z["joints"])-z["target"])
            qvals.append(z["joints"])
            zvals.append(z["position"][2])
            if loaded and phase!="release_hold":
                max_error=max(max_error,z["payload_distance"])
                early_detach |= not z["attached"]
            if phase=="forward" and sum(z["foot_contacts"])<4:
                airborne=True
            fault_observed |= bool(z["fault"])
            if i%100==0 or i==round(duration/DT)-1:
                records.append(flat(z,phase))
            if i>=(duration-1)/DT:
                last.append(z)
        end=s.state()
        delta=np.array(end["position"])-start["position"]
        stnp=np.array(last[0]["position"]) if last else np.array(start["position"])
        max_drift=max(np.linalg.norm(np.asarray(z["position"])-stnp) for z in last) if last else 0.
        report[phase]={"start":start["position"],"end":end["position"],"delta":delta.tolist(),
                       "yaw_delta":yawdiff(start["rpy"][2],end["rpy"][2]),"rpy_end":end["rpy"],
                       "last_sec_max_base_drift":float(max_drift),"end_speed":float(np.linalg.norm(end["velocity"])),
                       "joint_tracking_rms_rad":float(np.sqrt(np.mean(np.square(q_errors)))),
                       "joint_mean_rad":np.mean(qvals,axis=0).tolist(),
                       "attitude_rms_rad":np.sqrt(np.mean(np.square(per_angle),axis=0)).tolist(),
                       "height_mean_m":mean(zvals),"watchdog":end["watchdog"],
                       "end_foot_contacts":sum(end["foot_contacts"])}
        if in_turn:
            report[phase].update(peak_turn_drift_xy_m=float(peak_turn_drift),
                                 end_turn_drift_xy_m=float(np.linalg.norm(np.asarray(end["position"][:2])-turn_origin)))
        if phase=="stand":
            check("stand_rise",end["position"][2]-start["position"][2]>.025)
            check("stand_four_feet",sum(end["foot_contacts"])==4)
        elif phase=="forward":
            check("forward_distance",delta[0]>.35 and abs(delta[1])<.15)
        elif phase in ("hold","left_stop","right_stop"):
            check(phase+"_stable",max_drift<.025 and np.linalg.norm(end["velocity"])<.04
                  and abs(end["gyro"][2])<.12 and sum(end["foot_contacts"])==4)
        elif phase=="drop_cmd_stop":
            check("deadman_zero",end["watchdog"] and np.allclose(end["filtered"],0,atol=1e-9))
        elif phase=="left":
            check("left_turn",report[phase]["yaw_delta"]>.5)
        elif phase=="right":
            check("right_turn",report[phase]["yaw_delta"]<-.5)
        elif phase=="release_hold":
            ep=np.asarray(end["payload"])
            payload_drift=max(np.linalg.norm(np.asarray(z["payload"])-last[0]["payload"]) for z in last)
            report["payload_rest"]={"xyz":ep.tolist(),"target_center_xy":TARGET.tolist(),"radius":TARGET_RADIUS,
                       "error_xy":float(np.linalg.norm(ep[:2]-TARGET)),"last_sec_drift":float(payload_drift)}
            check("payload_detached",not end["attached"])
            check("payload_on_ground",abs(ep[2]-.035)<.005 and payload_drift<.01)
            check("payload_in_target",np.linalg.norm(ep[:2]-TARGET)<=TARGET_RADIUS)
    check("no_fall",not fault_observed and min_z>.18 and max_angle<.3)
    check("torque_clipped",max_tau_ratio<=1.000001)
    check("foot_swing_observed",airborne)
    if loaded:
        check("physical_attachment",not early_detach and max_error<.01)
    s.reset()
    check("reset_ready",s.now==0 and not s.enabled and np.allclose(s.filtered,0) and
          s.state()["attached"]==loaded and not s.fault)
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    metrics.update(max_abs_roll_pitch_rad=max_angle,min_base_height_m=min_z,max_torque_fraction=float(max_tau_ratio),
                   max_joint_error_rad=float(max_q_error),max_clamped_payload_position_error_m=max_error,
                   sampled_rows=len(records))
    return {"checks":checks,"metrics":metrics,"phases":report,"pass":all(checks.values())}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    cases={}
    for name,loaded,turns in (("empty_route",False,True),("loaded_route",True,True),("carry_release",True,False)):
        cases[name]=run_case(out,name,loaded,turns)
        print(name,cases[name]["pass"],{k:v for k,v in cases[name]["checks"].items() if not v})
    a=cases["empty_route"]["phases"]["forward"]
    b=cases["loaded_route"]["phases"]["forward"]
    result={"scope":"MuJoCo headless simulated physics; ROS graph not exercised","python":platform.python_version(),
            "platform":platform.platform(),"mujoco":mujoco.__version__,"numpy":np.__version__,
            "dt_s":DT,"payload_mass_kg":PAYLOAD_MASS,"joint_names":list(JOINTS),"cases":cases,
            "loaded_empty_forward_comparison":{"distance_delta_m":b["delta"][0]-a["delta"][0],
              "attitude_rms_empty_rad":a["attitude_rms_rad"],"attitude_rms_loaded_rad":b["attitude_rms_rad"],
              "joint_tracking_rms_empty_rad":a["joint_tracking_rms_rad"],
              "joint_tracking_rms_loaded_rad":b["joint_tracking_rms_rad"],
              "joint_mean_delta_rad":(np.asarray(b["joint_mean_rad"])-a["joint_mean_rad"]).tolist()},
            "pass":all(c["pass"] for c in cases.values())}
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print("summary:",out/"summary.json","pass:",result["pass"])
    return 0 if result["pass"] else 1

if __name__=="__main__":
    raise SystemExit(main())

