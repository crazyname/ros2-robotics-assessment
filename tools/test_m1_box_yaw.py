"""Depth-only far-edge geometry, using the stock camera pose."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/training_vision/scripts'))
from cargo_geometry import box_yaw, rotation_matrix, shared_top, separate_far_return


def image(angle, distance):
    a = .75
    c, s = math.cos(a/2), math.sin(a/2)
    tf = NS(translation=NS(x=.245, y=0., z=.53),
            rotation=NS(x=(-c-s)/2, y=(s+c)/2, z=(-c+s)/2, w=(c-s)/2))
    info = NS(k=(351.,0.,240.,0.,351.,135.,0.,0.,1.))
    v,u = np.indices((270,480))
    rays = np.stack(((u-240)/351., (v-135)/351., np.ones_like(v)), axis=2)
    directions = rays @ rotation_matrix(tf.rotation).T
    z = -.33/directions[:,:,2]
    x = directions[:,:,0]*z+.245-distance
    y = directions[:,:,1]*z
    c,s = math.cos(angle), math.sin(angle)
    mask = (abs(c*x+s*y)<.1) & (abs(c*y-s*x)<.1)
    depth = np.where(mask,z,np.inf).astype(np.float32)
    i,j = np.nonzero(mask)
    return depth, (j.min(),i.min(),j.max()+1,i.max()+1),info,tf,(distance,0.,.20)


class BoxOrientation(unittest.TestCase):
    def test_angle(self):
        for d in (.445, .56):
            for a in (-.04, 0., .04):
                self.assertAlmostEqual(box_yaw(*image(a,d)),a,delta=.009)

    def test_shared_patch_requires_both_boxes_and_all_depth_probes(self):
        z, box, info, tf, point = image(.01,.59)
        roi = (*box[:3], 270)
        self.assertIsNotNone(shared_top(z,roi,roi,info,tf,point))
        self.assertIsNone(shared_top(z,roi,(220,60,330,270),info,tf,point))
        z[:,235:246] -= .025
        self.assertIsNone(shared_top(z,roi,roi,info,tf,point))

    def test_all_secondary_returns_must_be_behind(self):
        z, box, info, tf, point = image(0., .56)
        far = (210.,0.,268.,12.)
        z[:12,210:268] = 1.1
        self.assertGreater(separate_far_return(z,box,far,info,tf,point), .73)
        for bad in [np.nan, .4, np.inf]:
            z[7,226] = bad
            self.assertIsNone(separate_far_return(z,box,far,info,tf,point))
        self.assertIsNone(separate_far_return(z,box,box,info,tf,point))

    def test_clipped_center_is_measured_from_far_edge(self):
        for d in (.445,.49):
            z, box, info, tf, _ = image(.01,d)
            p = box_yaw(z, box, info, tf, (d+.019,0.,.20), refine=True)
            self.assertAlmostEqual(p[0],d,delta=.003)
            self.assertLess(abs(p[1]),.003)

    def test_hidden(self):
        frame = image(.02, .445)
        frame[0][:,225:255] = np.inf
        self.assertIsNone(box_yaw(*frame))


if __name__ == '__main__':
    unittest.main()
