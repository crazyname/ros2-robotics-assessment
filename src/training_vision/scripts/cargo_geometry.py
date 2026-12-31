"""Recover the centre of the visible box top from aligned depth."""
import cv2
import numpy as np

CLASSES = ('food', 'tool', 'instrument', 'medicine')
BOX_EDGE = 0.20


def rotation_matrix(q):
    vector = np.array([q.x, q.y, q.z])
    norm = np.linalg.norm(np.r_[q.w, vector])
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError('invalid TF rotation')
    x, y, z = vector / norm
    w = q.w / norm
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def box_center(depth, box, info, transform):
    """Fit the cargo top or recover its centre from a visible vertical face."""
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError('invalid camera intrinsics')

    height, width = depth.shape
    x1, y1, x2, y2 = np.rint(box).astype(int)
    if x1 < 2 or x2 >= width - 2:
        return None
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2 + 1), min(height, y2 + 1)
    sample = depth[y1:y2:2, x1:x2:2]
    rows, columns = np.nonzero(np.isfinite(sample) & (sample >= 0.2) & (sample <= 5.0))
    if len(rows) < 20:
        return None
    z = sample[rows, columns]
    optical = np.column_stack((
        (x1 + 2*columns - cx) * z / fx, (y1 + 2*rows - cy) * z / fy, z,
    ))
    origin = transform.translation
    points = optical @ rotation_matrix(transform.rotation).T + [origin.x, origin.y, origin.z]
    top = points[np.abs(points[:, 2] - BOX_EDGE) < 0.023]
    camera = np.array([origin.x, origin.y])
    if len(top) >= 20 and y1 >= 2:
        centre = fit_top(top, camera, y2 >= height - 5)
        if centre is not None:
            return centre
    side = points[(points[:, 2] > 0.055) & (points[:, 2] < 0.17), :2]
    return fit_face(side, camera)


def fit_top(top, camera, cropped_near_edge):
    # The long side of the visible rectangle gives the lateral axis when
    # the camera clips the near part of the top. Use a square fit otherwise.
    xy = top[:, :2]
    _, size, angle = cv2.minAreaRect(xy.astype(np.float32))
    if min(size) < 0.035:
        return None
    theta = np.deg2rad(angle)
    first = np.array([np.cos(theta), np.sin(theta)])
    second = np.array([-first[1], first[0]])
    axes = np.stack((first, second))
    extents = xy @ axes.T
    lo, hi = np.quantile(extents, [0.01, 0.99], axis=0)
    spans = hi - lo
    if np.any(spans > BOX_EDGE + 0.025):
        return None
    mid = (lo + hi) * 0.5
    short = int(np.argmin(spans))
    long = 1 - short
    if spans[long] < BOX_EDGE - 0.035:
        return None
    if spans[short] < BOX_EDGE - 0.035:
        # The observed far edge must face away from the camera. A clipped
        # lateral edge or an ambiguous, almost diagonal view is rejected.
        if not cropped_near_edge:
            return None
        from_camera = np.median(xy, axis=0) - camera
        projected = from_camera @ axes.T
        if abs(projected[short]) <= abs(projected[long]):
            return None
        mid[short] = hi[short] - BOX_EDGE/2 if projected[short] > 0 else lo[short] + BOX_EDGE/2
    x, y = mid @ axes
    return np.array([x, y, np.median(top[:, 2])])


def fit_face(points, camera):
    if len(points) < 25:
        return None
    # A visible cube face becomes a line segment in the horizontal plane.
    # Fit a supported full-width segment, then offset in the inward direction.
    rng = np.random.default_rng(7)
    pairs = rng.integers(len(points), size=(96, 2))
    best = None
    for first, last in pairs:
        start = points[first]
        direction = points[last] - start
        length = np.linalg.norm(direction)
        if length < 0.075:
            continue
        tangent = direction / length
        normal = np.array([-tangent[1], tangent[0]])
        delta = points - start
        inliers = delta[np.abs(delta @ normal) < 0.009]
        if len(inliers) < max(22, len(points)//3):
            continue
        lo, hi = np.quantile(inliers @ tangent, [0.015, 0.985])
        if not 0.155 <= hi - lo <= 0.218:
            continue
        offset = np.median(inliers @ normal)
        middle = start + tangent*(lo + hi)/2 + normal*offset
        facing = np.dot(middle - camera, normal)
        if abs(facing) < 0.10:
            continue
        centre = middle + np.sign(facing)*normal*BOX_EDGE/2
        if best is None or len(inliers) > best[0]:
            best = len(inliers), centre
    return None if best is None else np.r_[best[1], BOX_EDGE]


def overlap(first, second):
    lo = np.maximum(first[:2], second[:2])
    hi = np.minimum(first[2:], second[2:])
    common = float(np.prod(np.maximum(hi - lo, 0)))
    area = np.prod(first[2:] - first[:2]) + np.prod(second[2:] - second[:2])
    return common / max(float(area) - common, 1.0)


def forward_clear(depth, info, transform):
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        return False
    sample = depth[::4, ::4]
    rows, columns = np.nonzero(np.isfinite(sample) & (sample >= 0.2) & (sample <= 5.0))
    z = sample[rows, columns]
    cloud = np.column_stack(((4*columns - cx)*z/fx, (4*rows - cy)*z/fy, z))
    p = transform.translation
    x, y, height = (cloud @ rotation_matrix(transform.rotation).T + [p.x, p.y, p.z]).T
    corridor = (x > 0.52) & (x < 0.95) & (np.abs(y) < 0.23)
    floor = corridor & (np.abs(height) < 0.03)
    obstacle = (x > 0.32) & (x < 0.95) & (np.abs(y) < 0.23) & (height > 0.045)
    return bool(np.count_nonzero(floor) >= 15 and not np.any(obstacle))


def box_yaw(depth, box, info, transform, position, *, refine=False):
    """Observe the selected square's far edge in base coordinates, modulo pi/2."""
    if not (.40 < position[0] < .82 and abs(position[1]) < .08):
        return None
    x0, y0, x1, y1 = np.rint(box).astype(int)
    h, w = depth.shape
    if not (3 <= x0 < x1 < w-3 and 3 <= y0 < y1 <= h):
        return None
    fx, fy, cx, cy = (info.k[i] for i in (0, 4, 2, 5))
    # Allow a few native pixels of detector rounding at the far silhouette.
    y0 = max(0,y0-4)
    z = depth[y0:y1, x0:x1]
    v, u = np.nonzero(np.isfinite(z) & (z >= .2) & (z < 1.2))
    z = z[v, u]
    rays = np.column_stack(((u+x0-cx)/fx, (v+y0-cy)/fy, np.ones(len(u))))
    t = transform.translation
    pts = (rays*z[:, None]) @ rotation_matrix(transform.rotation).T + [t.x, t.y, t.z]
    offset = pts[:, :2]-position[:2]
    top = offset[(abs(pts[:, 2]-.2) < .004) & (np.linalg.norm(offset, axis=1) < .15)]
    if len(top) < 400:
        return None
    # Use disjoint bins across the central 150 mm. Exclude clipped near edges.
    edges = np.linspace(-.075, .075, 16)
    stripe = np.digitize(top[:, 1], edges)
    bands = [top[stripe == i, 0] for i in range(1, len(edges))]
    if min(map(len, bands)) < 10:
        return None
    far = np.array([np.max(b) for b in bands])
    y = (edges[1:]+edges[:-1])/2
    slope, intercept = np.polyfit(y, far, 1)
    allowed = .025 if refine and y1 >= h-5 else .008
    if abs(intercept-.1) > allowed or np.max(abs(far-intercept-slope*y)) > .003:
        return None
    yaw = float(-np.arctan(slope))
    if abs(yaw) > .08:
        return None
    lateral = top[:, 1]*np.cos(yaw)-top[:, 0]*np.sin(yaw)
    if max(abs(np.quantile(lateral, [.01, .99])-[-.1, .1])) > .008:
        return None
    if refine:
        # Inward distance from the observed far edge is exactly half a
        # stock box. The lateral coordinate comes from both visible sides.
        delta = intercept*np.cos(yaw)-BOX_EDGE/2
        side = float(np.mean(np.quantile(lateral,[.01,.99])))
        return np.array([position[0]+delta*np.cos(yaw)-side*np.sin(yaw),
                         position[1]+delta*np.sin(yaw)+side*np.cos(yaw),position[2]])
    return yaw


def shared_top(depth, first, second, info, transform, point):
    """Verify a common exposed patch when the camera crops only the lower face.

    Both detections must have almost identical extents and 3D centers before
    entry. Sample the rear half of the top, which remains in view near contact.
    Return no witness if either ROI misses any projected interior probe.
    """
    if not (.40 < point[0] < .65 and abs(point[1]) < .012 and abs(point[2]-.20) < .004):
        return None
    if not all(6 <= a < c <= 474 and 6 <= b < 264 < d <= 270 for a,b,c,d in (first,second)):
        return None
    yaw = box_yaw(depth, first, info, transform, point)
    other = box_yaw(depth, second, info, transform, point)
    if yaw is None or other is None or abs(yaw-other) > .01 or abs(yaw) > .05:
        return None
    x,y = np.meshgrid(np.linspace(.01,.085,6), np.linspace(-.085,.085,13))
    c,s = np.cos(yaw), np.sin(yaw)
    t = transform.translation
    chart = np.stack((point[0]+c*x-s*y-t.x, point[1]+s*x+c*y-t.y,
                      np.full_like(x,.2-t.z)), axis=2)
    optical = chart @ rotation_matrix(transform.rotation)
    z = optical[:,:,2]
    if not np.all((.20 < z) & (z < 1.)):
        return None
    u = np.rint(info.k[0]*optical[:,:,0]/z+info.k[2]).astype(int)
    v = np.rint(info.k[4]*optical[:,:,1]/z+info.k[5]).astype(int)
    for x0,y0,x1,y1 in (first,second):
        if not (u.min() >= x0+2 and u.max() <= x1-2 and v.min() >= y0+2 and v.max() <= y1-2):
            return None
    if not np.all(abs(depth[v,u]-z) <= .004):
        return None
    return yaw


def separate_far_return(depth, first, second, info, transform, point):
    """Bound every pixel of a disjoint secondary ROI in base X.

    Only for an already-locked near approach. Does not classify or remove
    distant objects; any missing depth rejects the association.
    """
    if not (.40 < point[0] < .61 and abs(point[1]) < .012 and abs(point[2]-.20) < .004
            and 6 <= first[0] < first[2] <= 474 and 6 <= first[1] < first[3] <= 270
            and 0 <= second[0] < second[2] <= 480 and 0 <= second[1] < second[3] <= 270
            and second[3]+12 < first[1]):
        return None
    x0,y0 = np.floor(second[:2]).astype(int)
    x1,y1 = np.ceil(second[2:]).astype(int)
    z = depth[y0:y1,x0:x1]
    if z.size < 16 or not np.all(np.isfinite(z) & (z >= .2) & (z <= 5.)):
        return None
    v,u = np.indices(z.shape)
    ku = (u+x0-info.k[2])/info.k[0]
    kv = (v+y0-info.k[5])/info.k[4]
    a,b,c = rotation_matrix(transform.rotation)[0]
    far = float((z*(a*ku+b*kv+c)).min()+transform.translation.x)
    if far <= point[0]+.17:
        return None
    return far
