"""Describe real selected native depth faces; no certified geometry or permits.

This read-only diagnostic does not authenticate the selected box or camera
frame. A caller must bind original stopped capture data before using it.
Fit quality and repeatability are not absolute measurement accuracy.
"""
from math import atan2, hypot, isfinite
import numpy as np


def _need(ok, why):
    if not ok:
        raise ValueError(why)


def _row(row, n):
    return isinstance(row, (tuple, list)) and len(row)==n and all(
        type(v) in (int,float) and isfinite(v) for v in row)


def _fit(points, plane_coords, axis):
    _need(len(points)>=150, 'insufficient_face_returns')
    mean = points.mean(axis=0)
    normal = np.linalg.svd(points-mean, full_matrices=False)[2][-1]
    if normal[axis]<0:
        normal=-normal
    err = abs((points-mean) @ normal)
    med,p95 = np.quantile(err,[.50,.95])
    _need(med<=.004 and p95<=.009 and err.max()<=.030, 'multimodal_or_noisy_surface')
    # Preserve the size and quality of the original inlier support separately.
    points = points[err<=.010]
    uv = points @ plane_coords.T
    lo,hi = uv.min(axis=0),uv.max(axis=0)
    extent = hi-lo
    _need(min(extent)>.105 and max(extent)<.235, 'insufficient_observed_extent')
    ij = np.clip(((uv-lo)/extent*6).astype(int),0,5)
    counts = np.bincount(6*ij[:,0]+ij[:,1],minlength=36)
    _need(min(counts)>=3, 'partial_or_occluded_face')
    return mean,normal,lo,hi,dict(raw_support=len(err),plane_support=len(points),
                                  grid_cells=int(np.count_nonzero(counts)),min_points_per_cell=int(min(counts)),
                                  median_residual_m=float(med),p95_residual_m=float(p95),
                                  maximum_residual_m=float(err.max()),
                                  observed_span_m=list(map(float,extent)))


def _visibility(z, rays, origin, center, normal, axes, lo, hi):
    den = rays @ normal
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = float((center-origin) @ normal)/den
        chart = (origin+expected[:,:,None]*rays) @ axes.T
    inside = ((expected>=.20)&(expected<=2.) & (chart[:,:,0]>=lo[0]+.010)
              & (chart[:,:,0]<=hi[0]-.010) & (chart[:,:,1]>=lo[1]+.010)
              & (chart[:,:,1]<=hi[1]-.010))
    n = int(inside.sum())
    _need(n>=100,'no_projected_surface')
    observed, projected = z[inside], expected[inside]
    valid = np.isfinite(observed)&(observed>=.20)&(observed<=2.)
    close = int(np.count_nonzero(valid&(observed<projected-.012)))
    far = int(np.count_nonzero(valid&(observed>projected+.012)))
    agrees = int(np.count_nonzero(valid&(abs(observed-projected)<=.012)))
    _need(close==0 and agrees/n>=.98, 'missing_or_conflicting_depth')
    return dict(interior_rays=n,agreeing_depth_rays=agrees,
                missing_depth_rays=n-int(valid.sum()),near_conflicts=close,far_conflicts=far)


def inspect_selected_faces(depth, *, bbox_px, target_xyz_m, k, translation_m, rotation, origin_px=(0,0)):
    """Summarize original selected depth in meters, in a native 480x270 crop.

    origin_px is the crop's integer top-left pixel in native coordinates, never
    a resize or remap. Coordinates and quantities describe visible returns.
    """
    _need(isinstance(depth,np.ndarray) and depth.dtype==np.float32 and depth.ndim==2
          and isinstance(origin_px,(tuple,list)) and len(origin_px)==2
          and all(type(i) is int and i>=0 for i in origin_px), 'not_native_float_depth')
    ox,oy = origin_px
    h,w = depth.shape
    _need(0<w<=480-ox and 0<h<=270-oy and _row(bbox_px,4) and _row(target_xyz_m,3),
          'bad_native_crop_or_target')
    x0,y0,x1,y1 = bbox_px
    tx,ty,tz = target_xyz_m
    _need(6<=x0<x1<=474 and 6<=y0<y1<=264 and x1-x0>=40 and y1-y0>=40
          and .40<tx<1.20 and abs(ty)<.35 and .17<tz<.23, 'clipped_or_outside_stock_view')
    a,b,c,d = int(x0),int(y0),int(np.ceil(x1)),int(np.ceil(y1))
    _need(ox<=a<c<=ox+w and oy<=b<d<=oy+h, 'crop_does_not_cover_selection')
    _need(_row(k,9) and _row(translation_m,3) and _row(rotation,9), 'missing_camera_projection')
    fx,skew,cx,ky,fy,cy,p,q,r0 = k
    rot = np.asarray(rotation).reshape(3,3)
    _need(fx>0 and fy>0 and 0<=cx<480 and 0<=cy<270
          and max(abs(skew),abs(ky),abs(p),abs(q),abs(r0-1))<=1e-6
          and np.max(abs(rot.T@rot-np.eye(3)))<=1e-6 and abs(np.linalg.det(rot)-1)<=1e-6,
          'bad_camera_projection')
    z = depth[b-oy:d-oy,a-ox:c-ox].astype(np.float64,copy=True)
    ok = np.isfinite(z)&(z>=.20)&(z<=2.)
    iy,ix = np.indices(z.shape)
    rays = np.stack(((ix+a-cx)/fx,(iy+b-cy)/fy,np.ones_like(z)),axis=-1) @ rot.T
    origin = np.asarray(translation_m)
    cloud = np.full((*z.shape,3),np.nan)
    cloud[ok] = origin+z[ok,None]*rays[ok]
    dh = cloud[1:-1,2:]-cloud[1:-1,:-2]
    dv = cloud[2:,1:-1]-cloud[:-2,1:-1]
    cp = np.cross(dh,dv)
    length = np.linalg.norm(cp,axis=2)
    usable = (length>1e-9)&(np.linalg.norm(dh,axis=2)<.020)&(np.linalg.norm(dv,axis=2)<.020)
    surface = np.zeros_like(cloud)
    np.divide(cp,length[:,:,None],out=surface[1:-1,1:-1],where=usable[:,:,None])
    x,y,z_world = np.moveaxis(cloud,2,0)
    radius = np.hypot(x-tx,y-ty)
    front_points = cloud[(abs(surface[:,:,0])>.84)&(radius<.185)&(abs(x-(tx-.10))<.065)
                         &(z_world>tz-.195)&(z_world<tz-.012)]
    top_points = cloud[(abs(surface[:,:,2])>.86)&(radius<.185)&(abs(z_world-tz)<.018)]
    _need(len(front_points)>=150 and len(top_points)>=150,'insufficient_face_returns')
    side_axes=np.array([[0.,1.,0.],[0.,0.,1.]])
    fc,fn,fl,fh,front = _fit(front_points,side_axes,0)
    _need(fn[0]>.85,'unobservable_front_direction')
    angle=atan2(float(fn[1]),float(fn[0]))
    u=np.array([fn[0],fn[1],0.]); u/=np.linalg.norm(u)
    v=np.array([-u[1],u[0],0.]); top_axes=np.stack((u,v))
    tc,tn,tl,th,top = _fit(top_points,top_axes,2)
    _need(abs(float(fn @ tn))<=.14 and tn[2]>.98, 'faces_not_orthogonal')
    _need(min(fh[0]-fl[0],*(th-tl))>=.165 and fh[1]-fl[1]>=.135
          and abs(float(fc@u)-tl[0])<.020 and abs(float(tc[2])-tz)<.010
          and abs(float(fh[1])-tc[2])<.027, 'incomplete_or_disagreeing_box_edges')
    front.update(_visibility(z,rays,origin,fc,fn,side_axes,fl,fh))
    top.update(_visibility(z,rays,origin,tc,tn,top_axes,tl,th))
    front.update(sample_center_xyz_m=list(map(float,fc)),normal_base_xyz=list(map(float,fn)),
                 inward_yaw_rad=float(angle),observed_x_median_m=float(np.median(front_points[:,0])))
    top.update(sample_center_xyz_m=list(map(float,tc)),normal_base_xyz=list(map(float,tn)),
               observed_z_median_m=float(np.median(top_points[:,2])),
               observed_normal_tilt_rad=atan2(hypot(*tn[:2]),float(tn[2])))
    return dict(scope='nominal_visible_surfaces',absolute_bounds_verified=False,
                motion_authorized=False,pickup_authorized=False,
                selected_xyz_m=list(target_xyz_m),selected_planar_range_m=hypot(tx,ty),
                front=front,top=top)
