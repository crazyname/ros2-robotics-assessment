import unittest
import numpy as np
import mujoco
from go2_b3.sim import Go2Sim, AXES, NOMINAL, ik, MAX_VX, MAX_WZ
from verify_repeatability_and_faults import (
    verify_fault_reset, verify_invalid_twist, verify_release, verify_watchdog,
)

class Go2Contracts(unittest.TestCase):
    def test_model_and_ik(self):
        s=Go2Sim(False)
        self.assertEqual(s.model.nu,12)
        self.assertEqual(len(set(s.qidx)),12)
        self.assertTrue(np.array_equal(s.model.jnt_axis[s.jids],AXES))
        self.assertTrue(np.all(s.model.jnt_type[s.jids]==mujoco.mjtJoint.mjJNT_HINGE))
        self.assertTrue(np.allclose(s.model.actuator_gear[s.aidx,0],1))
        # Numerical FK of the real MJCF tests axis, signs, order and radians.
        # A separate scratch data object is used; no runtime base position is edited.
        d=mujoco.MjData(s.model)
        for shift in ((0,0,0),(.025,.012,.03),(-.02,-.008,.01)):
            p=NOMINAL+np.array(shift)
            d.qpos[s.qidx]=ik(p)
            mujoco.mj_forward(s.model,d)
            R=d.xmat[s.baseid].reshape(3,3)
            foot=np.array([R.T@(d.geom_xpos[i]-d.xpos[s.baseid]) for i in s.footids])
            self.assertTrue(np.allclose(foot,p,atol=1e-6),str(foot-p))
    def test_commands_and_reset(self):
        s=Go2Sim(True)
        s.cmd_vel(.1,.2)
        self.assertTrue(np.allclose(s.command,0))
        self.assertTrue(s.enable(True))
        s.cmd_vel(10,-10)
        np.testing.assert_allclose(s.command,[MAX_VX,-MAX_WZ])
        self.assertFalse(s.state()["watchdog"])
        with self.assertRaises(ValueError):
            s.cmd_vel(float("nan"),0)
        self.assertTrue(s.state()["watchdog"])
        self.assertTrue(np.allclose(s.command,0))
        s.enable(False)
        s.reset()
        self.assertEqual(s.now,0)
        self.assertFalse(s.enabled)
        self.assertTrue(s.state()["attached"])
        self.assertEqual(s.state()["payload_distance"],0)
        self.assertEqual(s.state()["fault"],"")
        self.assertTrue(np.allclose(s.filtered,0))
    def test_release_refuses_motion_or_disarmed(self):
        for phase, result in verify_release()["checks"].items():
            with self.subTest(phase=phase):
                self.assertFalse(result["accepted"], result)
                self.assertTrue(result["attached"], result)
                self.assertTrue(result["pass"], result)

    def test_non_planar_or_non_finite_twists_clear_command(self):
        result = verify_invalid_twist()
        self.assertTrue(result["pass"], result)

    def test_deadman_rate_limits_to_a_stable_stop(self):
        result = verify_watchdog()
        self.assertTrue(result["pass"], result)

    def test_physical_fall_latch_clears_and_locomotion_recovers_on_reset(self):
        result = verify_fault_reset()
        self.assertTrue(result["pass"], result)
    def test_empty_release_refused(self):
        s=Go2Sim(False)
        self.assertFalse(s.release()[0])

if __name__=="__main__":
    unittest.main()

