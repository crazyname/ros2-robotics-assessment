"""Go2 physics-only simulator, using the upstream inertial and collision model."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
import numpy as np
import mujoco

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{l}_{j}_joint" for l in LEGS for j in ("hip", "thigh", "calf"))
AXES = np.tile(((1, 0, 0), (0, 1, 0), (0, 1, 0)), (4, 1))
DT = 0.002
L1 = .213
L2 = math.hypot(.213,.002)
D = .0955
TOE_ANGLE = math.atan2(.002,.213)
NOMINAL = np.array([[.1934,.142,-.276],[.1934,-.142,-.276],[-.1934,.142,-.276],[-.1934,-.142,-.276]])
HIP = np.array([[.1934,.0465,0],[.1934,-.0465,0],[-.1934,.0465,0],[-.1934,-.0465,0]])
PAYLOAD_MASS = .15
FIXTURE_POS = np.array([0.,.265,.065])
MAX_VX=.20
MAX_WZ=.45
DEADMAN=.40
STAND_READY=1.0

def make_xml(loaded=False, use_visuals=None):
    models_dir=Path(__file__).with_name("models")
    assets_dir=models_dir/"assets"
    has_assets=(assets_dir/"base_0.obj").is_file()
    keep_visuals=has_assets if use_visuals is None else bool(use_visuals and has_assets)
    root=ET.parse(models_dir/"go2.upstream.xml").getroot()
    if keep_visuals:
        root.find("compiler").set("meshdir",str(assets_dir.resolve()))
    else:
        # Fallback when decorative meshes are absent: keep all dynamic geometry and inertia.
        for parent in root.iter():
            for el in list(parent):
                if el.tag=="mesh" or (el.tag=="geom" and el.get("class")=="visual"):
                    parent.remove(el)
        root.find("compiler").attrib.pop("meshdir",None)
    root.find("option").set("timestep",str(DT))
    root.find("option").set("gravity","0 0 -9.81")
    root.remove(root.find("keyframe"))
    visual=root.find("visual")
    if visual is None:
        visual=ET.SubElement(root,"visual")
    ET.SubElement(visual,"global",offwidth="1280",offheight="720")
    asset=root.find("asset")
    if asset is None:
        asset=ET.SubElement(root,"asset")
    ET.SubElement(asset,"texture",name="grid_tex",type="2d",builtin="checker",rgb1=".26 .29 .33",rgb2=".20 .23 .27",width="512",height="512")
    ET.SubElement(asset,"material",name="floor_mat",texture="grid_tex",texrepeat="20 20",reflectance="0.05")
    world=root.find("worldbody")
    ET.SubElement(world,"geom",name="floor",type="plane",size="20 20 .1",material="floor_mat",friction="1 0.02 0.01",condim="6")
    ET.SubElement(world,"light",pos="0 -1.5 3.0",dir="0 0.4 -1",diffuse=".85 .85 .85")
    ET.SubElement(world,"light",pos="2.0 2.0 3.0",dir="-0.4 -0.4 -1",diffuse=".45 .45 .45")
    ET.SubElement(world,"geom",name="target_marker",type="cylinder",pos=".65 .27 .001",size=".15 .001",rgba=".15 .82 .32 .55",contype="0",conaffinity="0")
    base=root.find("./worldbody/body[@name='base']")
    base.set("pos","0 0 .315")
    # Explicit visual/collision fixture on the side, with mass. Clamp is an idealized
    # MuJoCo weld constraint, not a simulated grasp actuator.
    mount=ET.SubElement(base,"body",name="fixture",pos="0 .265 .065")
    ET.SubElement(mount,"geom",type="box",name="fixture_bar",pos="0 -.106 .035",size=".025 .106 .012",mass=".08",rgba=".9 .62 .15 1")
    ET.SubElement(mount,"geom",type="box",name="fixture_head",pos="0 0 .038",size=".032 .035 .012",mass=".06",rgba=".9 .62 .15 1")
    payload=ET.SubElement(world,"body",name="payload",pos=("0 .265 .380" if loaded else "1.5 1 .05"))
    ET.SubElement(payload,"freejoint",name="payload_free")
    ET.SubElement(payload,"geom",type="box",name="payload_geom",size=".035 .035 .035",mass=str(PAYLOAD_MASS),rgba=".1 .65 .85 1",friction=".8 .01 .001")
    ET.SubElement(mount,"site",name="fixture_anchor",size=".008",rgba="1 0 0 1")
    equality=ET.SubElement(root,"equality")
    ET.SubElement(equality,"weld",name="fixture_weld",body1="fixture",body2="payload",relpose="0 0 0 1 0 0 0",active=("true" if loaded else "false"),solref=".02 1")
    # No payload-robot self-contact while clamped at the fixture; not excluding foot/ground.
    contact=ET.SubElement(root,"contact")
    ET.SubElement(contact,"exclude",body1="fixture",body2="payload")
    sensor=ET.SubElement(root,"sensor")
    ET.SubElement(sensor,"gyro",name="imu_gyro",site="imu")
    ET.SubElement(sensor,"accelerometer",name="imu_accel",site="imu")
    ET.SubElement(sensor,"framequat",name="imu_quat",objtype="site",objname="imu")
    return ET.tostring(root,encoding="unicode")

def ik(target):
    result=[]
    for i, p in enumerate(np.asarray(target)-HIP):
        x,y,z=p
        d=D if i in (0,2) else -D
        n=max(y*y+z*z-d*d,1e-6)
        plane=-math.sqrt(n)
        q0=math.atan2(z,y)-math.atan2(plane,d)
        q0=math.atan2(math.sin(q0),math.cos(q0))
        c=np.clip((x*x+plane*plane-L1*L1-L2*L2)/(2*L1*L2),-.999,.999)
        q2=-math.acos(c)
        q1=math.atan2(-x,-plane)-math.atan2(L2*math.sin(q2),L1+L2*math.cos(q2))
        result.extend((q0,q1,q2-TOE_ANGLE))
    return np.array(result)

def roll_pitch_yaw(R):
    return (math.atan2(R[2,1],R[2,2]),math.asin(float(np.clip(-R[2,0],-1,1))),math.atan2(R[1,0],R[0,0]))

class Go2Sim:
    def __init__(self,loaded=False):
        self.loaded=bool(loaded)
        self.model=mujoco.MjModel.from_xml_string(make_xml(loaded))
        self.data=mujoco.MjData(self.model)
        self.jids=np.array([self.model.joint(n).id for n in JOINTS])
        self.qidx=self.model.jnt_qposadr[self.jids]
        self.vidx=self.model.jnt_dofadr[self.jids]
        self.aidx=np.array([self.model.actuator(n.removesuffix("_joint")).id for n in JOINTS])
        assert np.array_equal(self.model.jnt_axis[self.jids],AXES)
        assert np.array_equal(self.model.actuator_trnid[self.aidx,0],self.jids)
        self.limits=self.model.jnt_range[self.jids]
        self.torque_limits=self.model.actuator_ctrlrange[self.aidx]
        self.baseid=self.model.body("base").id
        self.payloadid=self.model.body("payload").id
        self.fixtureid=self.model.body("fixture").id
        self.weldid=self.model.equality("fixture_weld").id
        self.footids=[self.model.geom(n).id for n in LEGS]
        self.floorid=self.model.geom("floor").id
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model,self.data)
        # Only initialization/reset writes qpos, never the locomotion loop. Starting
        # low makes enable a real stand-up motion powered by joint motor torques.
        z=.248
        self.data.qpos[:7]=[0,0,z,1,0,0,0]
        p=NOMINAL.copy(); p[:,2]=-.228
        self.data.qpos[self.qidx]=ik(p)
        if self.loaded:
            adr=self.model.joint("payload_free").qposadr[0]
            self.data.qpos[adr:adr+7]=[*([0,0,z]+FIXTURE_POS),1,0,0,0]
        self.data.eq_active[self.weldid]=self.loaded
        mujoco.mj_forward(self.model,self.data)
        self.enabled=False
        self.fault=""
        self.command=np.zeros(2)
        self.filtered=np.zeros(2)
        self.last_command=-math.inf
        self.phase=0.
        self.enabled_at=0.
        self.last_target=self.data.qpos[self.qidx].copy()

    @property
    def now(self):
        return self.data.time

    def enable(self,value):
        if value and self.fault:
            return False
        self.enabled=bool(value)
        self.command[:]=0
        self.filtered[:]=0
        self.last_command=-math.inf
        self.phase=0
        if value:
            self.enabled_at=self.now
        # Disable safely returns to static crouched joint control, not motor freefall.
        return True

    def cmd_vel(self,vx,wz):
        self.cmd_twist((vx, 0., 0.), (0., 0., wz))

    def cmd_twist(self, linear, angular):
        vx, vy, vz = linear
        wx, wy, wz = angular
        error = ""
        if not all(map(math.isfinite, (vx, vy, vz, wx, wy, wz))):
            error = "non-finite velocity"
        elif any(abs(v) > 1e-8 for v in (vy, vz, wx, wy)):
            error = "non-planar velocity"
        if error:
            self.command[:]=0
            self.last_command=-math.inf
            raise ValueError(error)
        if not self.enabled or self.fault:
            return
        self.command[:]=[np.clip(vx,-MAX_VX,MAX_VX),np.clip(wz,-MAX_WZ,MAX_WZ)]
        self.last_command=self.now

    def contacts(self):
        return [any({c.geom1,c.geom2}=={fid,self.floorid}
                    for c in self.data.contact[:self.data.ncon]) for fid in self.footids]

    def release(self):
        s=self.state()
        if not self.data.eq_active[self.weldid]:
            return False,"not carrying payload"
        pending_motion = not s["watchdog"] and np.any(self.command)
        if (not self.enabled or self.fault or self.now-self.enabled_at<=STAND_READY
                or pending_motion or np.linalg.norm(self.filtered)>.01
                or np.linalg.norm(s["velocity"][:2])>.05 or abs(s["gyro"][2])>.15
                or not all(s["foot_contacts"])):
            return False,"release requires stable stopped stance"
        self.data.eq_active[self.weldid]=False
        return True,"released"

    def state(self):
        d=self.data
        R=d.xmat[self.baseid].reshape(3,3)
        payload=d.xpos[self.payloadid].copy()
        fixture=d.xpos[self.fixtureid].copy()
        return dict(t=float(d.time),position=d.xpos[self.baseid].tolist(),
            rpy=list(roll_pitch_yaw(R)),velocity=d.qvel[:3].tolist(),
            joints=d.qpos[self.qidx].tolist(),joint_vel=d.qvel[self.vidx].tolist(),
            efforts=d.ctrl[self.aidx].tolist(),target=self.last_target.tolist(),
            imu_quat=d.sensor("imu_quat").data.tolist(),gyro=d.sensor("imu_gyro").data.tolist(),
            accel=d.sensor("imu_accel").data.tolist(),foot_contacts=self.contacts(),
            enabled=self.enabled,fault=self.fault,cmd=self.command.tolist(),
            filtered=self.filtered.tolist(),watchdog=self.now-self.last_command>DEADMAN,
            attached=bool(d.eq_active[self.weldid]),payload=payload.tolist(),fixture=fixture.tolist(),
            payload_distance=float(np.linalg.norm(payload-fixture)))

    def _foot_velocity(self, vx, wz):
        return np.column_stack((vx-wz*NOMINAL[:, 1], wz*NOMINAL[:, 0]))

    def step(self):
        d=self.data
        R=d.xmat[self.baseid].reshape(3,3)
        roll,pitch,yaw=roll_pitch_yaw(R)
        if abs(roll)>0.65 or abs(pitch)>0.65 or d.xpos[self.baseid,2]<.13:
            self.fault="fallen; reset required"
        active=self.enabled and not self.fault
        want=self.command if active and self.now-self.last_command<=DEADMAN and self.now-self.enabled_at>STAND_READY else np.zeros(2)
        # Rate limiter and phase/target envelope suppress discontinuities on stopping.
        self.filtered+=np.clip(want-self.filtered,[-.9*DT,-2*DT],[.9*DT,2*DT])
        moving=float(max(abs(self.filtered[0])/.10,abs(self.filtered[1])/.30))
        env=min(1.,moving)
        p=NOMINAL.copy()
        stand=min(1.,max(0.,(self.now-self.enabled_at)/.8)) if active else 0.
        p[:,2]=-.228-.048*stand
        if env>.001:
            self.phase=(self.phase+DT/.60)%1
        else:
            self.phase=0.
        vx,wz=self.filtered
        # Opposite legs in phase. Shift stance feet backward wrt desired body twist;
        # swing return on an elevated cosine trajectory. At zero envelope stand.
        duty=.65; period=.60
        travels=self._foot_velocity(vx,wz)*(period*duty*1.8)
        for i in range(4):
            phi=(self.phase+(0.5 if i in (1,2) else 0.0))%1.
            if phi<duty:
                s=.5-phi/duty
                lift=0.
            else:
                u=(phi-duty)/(1-duty)
                s=-.5+.5*(1-math.cos(math.pi*u))
                lift=.075*math.sin(math.pi*u)*env
            p[i,:2]+=s*travels[i]
            p[i,2]+=lift
        q=np.clip(ik(p),self.limits[:,0]+.01,self.limits[:,1]-.01)
        self.last_target=q
        tau=150*(q-d.qpos[self.qidx])-4*d.qvel[self.vidx]+d.qfrc_bias[self.vidx]
        d.ctrl[self.aidx]=np.clip(tau,self.torque_limits[:,0],self.torque_limits[:,1])
        mujoco.mj_step(self.model,d)

