"""
================================================================================
THE MuJoCo SCENE -- everything that is drawn on screen.
================================================================================
This file builds the simulated world and nothing else: the ground, the light,
the flight cage, the virtual obstacles, the two markers and the drones. It
contains no control law and no mission logic.

It takes every dimension as an argument instead of importing the project
configuration, so it can be read (and reused) on its own.

Used by swarm_leader_follower_realworld.py:

    from model.mujoco_scene import build_world
    mj, model, data, qpos_idx, qvel_idx = build_world(start_positions, ...)
================================================================================
"""


def add_cage(spec, mujoco, size, bar=0.025):
    """Draw the flight cage: twelve frame edges plus faint netting.

    Everything is created with ``contype=0`` and ``conaffinity=0``, i.e.
    VISUAL ONLY -- there is no physical collision with the cage. Keeping the
    drones inside is the job of the geofence in the control code, exactly as
    in the real flight.

    Parameters
    ----------
    spec : mujoco.MjSpec
        Scene being assembled; geoms are appended to its ``worldbody``.
    mujoco : module
        The imported ``mujoco`` module, passed in so that this file never
        imports it itself.
    size : sequence of float, shape (3,)
        Cage dimensions ``(x, y, z)`` [m], centred on the origin with the
        floor at ``z = 0``.
    bar : float, optional
        Half-thickness of the frame bars [m]. Default 0.025.
    """
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
    frame = [0.25, 0.28, 0.35, 1.0]      # dark grey frame
    net = [0.45, 0.55, 0.70, 0.10]       # faint blue netting

    def box(pos, half_size, rgba):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos,
                                size=half_size, rgba=rgba,
                                contype=0, conaffinity=0)

    for sx in (-1, 1):                                   # 4 vertical posts
        for sy in (-1, 1):
            box([sx * hx, sy * hy, hz], [bar, bar, hz], frame)

    for z in (0.0, size[2]):                             # 8 horizontal rails
        for sy in (-1, 1):
            box([0, sy * hy, z], [hx, bar, bar], frame)
        for sx in (-1, 1):
            box([sx * hx, 0, z], [bar, hy, bar], frame)

    for sy in (-1, 1):                                   # netting on the walls
        box([0, sy * hy, hz], [hx, 0.002, hz], net)
    for sx in (-1, 1):
        box([sx * hx, 0, hz], [0.002, hy, hz], net)


def add_lighting(spec, mujoco):
    """Add soft, even lighting with no cast shadows.

    Shadows are disabled because the hard shadow under a transparent cylinder
    looks wrong; plenty of ambient light is added instead.

    Parameters
    ----------
    spec : mujoco.MjSpec
        Scene being assembled.
    mujoco : module
        The imported ``mujoco`` module.

    Notes
    -----
    The headlight API differs between MuJoCo versions, so setting it is
    attempted and silently skipped when unavailable.
    """
    light = spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1])
    light.castshadow = False
    light.diffuse = [0.7, 0.7, 0.7]
    light.ambient = [0.45, 0.45, 0.45]
    try:                        # the headlight API varies between MuJoCo versions
        spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
        spec.visual.headlight.diffuse = [0.5, 0.5, 0.5]
    except AttributeError:
        pass


def add_obstacles(spec, mujoco, obstacles, radius, height):
    """Draw one green cylinder per virtual obstacle.

    The cylinders carry NO collision geometry: avoidance lives in the control
    law, not in the physics. A solid obstacle would let the contact solver
    push a drone clear, and it would then be impossible to say whether the
    avoidance rule worked or the simulator did it.

    Parameters
    ----------
    spec : mujoco.MjSpec
        Scene being assembled.
    mujoco : module
        The imported ``mujoco`` module.
    obstacles : iterable of (float, float)
        Obstacle centres ``(x, y)`` [m]. An empty iterable draws nothing.
    radius : float
        Cylinder radius [m].
    height : float
        Cylinder height [m].
    """
    for (ox, oy) in obstacles:
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                pos=[ox, oy, height / 2.0],
                                size=[radius, height / 2.0, 0],
                                rgba=[0.15, 0.55, 0.15, 0.6],
                                contype=0, conaffinity=0)


def add_markers(spec, mujoco, altitude):
    """Add the two spheres that show the tracking error live.

    Both are ``mocap`` bodies: no physics, no collision, teleported every step
    through ``data.mocap_pos``. The gap between them *is* the tracking error,
    visible while the simulation runs.

    - RED, translucent and larger: the commanded centre, i.e. the reference
      the formation chases.
    - BLUE, solid and smaller: the actual centre of the formation.

    Parameters
    ----------
    spec : mujoco.MjSpec
        Scene being assembled.
    mujoco : module
        The imported ``mujoco`` module.
    altitude : float
        Flight altitude at which both markers are placed [m].
    """
    red = spec.worldbody.add_body(name="ref_marker", mocap=True,
                                  pos=[0, 0, altitude])
    red.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.095, 0, 0],
                 rgba=[0.95, 0.15, 0.15, 0.40], contype=0, conaffinity=0)

    blue = spec.worldbody.add_body(name="center_marker", mocap=True,
                                   pos=[0, 0, altitude])
    blue.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.055, 0, 0],
                  rgba=[0.10, 0.30, 0.95, 1.0], contype=0, conaffinity=0)


def build_world(start_positions, drone_xml, drone_body, timestep,
                cage_size, altitude, obstacles=(), obstacle_radius=0.15):
    """Assemble the whole scene and return what the simulation loop needs.

    Gravity is switched off and the drone models are attached without using
    their dynamics: the control code writes ``data.qvel`` directly, which
    makes each drone exactly the single integrator the consensus theory is
    written for.

    Parameters
    ----------
    start_positions : ndarray, shape (N, 3)
        Where each drone starts [m].
    drone_xml : str or pathlib.Path
        Path to the drone model (``cf2.xml``).
    drone_body : str
        Name of the body inside that file.
    timestep : float
        Simulation step [s].
    cage_size : sequence of float, shape (3,)
        Flight cage dimensions ``(x, y, z)`` [m].
    altitude : float
        Flight altitude, used to size the obstacles and place the markers [m].
    obstacles : iterable of (float, float), optional
        Obstacle centres ``(x, y)`` [m]. Default: none.
    obstacle_radius : float, optional
        Radius of each obstacle [m]. Default 0.15.

    Returns
    -------
    mujoco : module
        The imported ``mujoco`` module, so the caller need not import it.
    model : mujoco.MjModel
        The compiled model.
    data : mujoco.MjData
        Fresh state, with the drones placed upright at ``start_positions``.
    qpos_idx : list of int
        For each drone, where its position starts inside ``data.qpos``.
    qvel_idx : list of int
        For each drone, where its velocity starts inside ``data.qvel``.

    Raises
    ------
    RuntimeError
        If a drone body cannot be found under its prefix, which means the
        body name does not match the one inside ``drone_xml``.
    """
    import mujoco
    spec = mujoco.MjSpec()

    # off-screen buffer for the report/slide renders. Without this MuJoCo
    # caps offscreen images at its 640x480 default and refuses anything
    # larger.
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960

    add_lighting(spec, mujoco)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[5, 5, 0.1], rgba=[0.85, 0.87, 0.9, 1.0])
    add_cage(spec, mujoco, cage_size)
    add_obstacles(spec, mujoco, obstacles, obstacle_radius, altitude + 0.4)
    add_markers(spec, mujoco, altitude)

    # one copy of the drone model per vehicle, each with its own name prefix
    prefixes = [f"drone{i+1}-" for i in range(len(start_positions))]
    for i, prefix in enumerate(prefixes):
        drone = mujoco.MjSpec.from_file(str(drone_xml))
        anchor = spec.worldbody.add_site(pos=list(start_positions[i]))
        spec.attach(drone, site=anchor, prefix=prefix)

    model = spec.compile()
    model.opt.gravity[:] = [0, 0, 0]      # single integrator: no gravity
    model.opt.timestep = timestep
    data = mujoco.MjData(model)

    # find where each drone's state lives inside the big state vectors
    qpos_idx, qvel_idx = [], []
    for prefix in prefixes:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                 f"{prefix}{drone_body}")
        if body < 0:
            raise RuntimeError(f"body '{prefix}{drone_body}' not found -- "
                               f"check the body name inside {drone_xml}")
        joint = model.body_jntadr[body]
        qpos_idx.append(model.jnt_qposadr[joint])
        qvel_idx.append(model.jnt_dofadr[joint])

    # place the drones at their starting positions, upright
    for i, idx in enumerate(qpos_idx):
        data.qpos[idx:idx + 3] = start_positions[i]
        data.qpos[idx + 3:idx + 7] = [1.0, 0.0, 0.0, 0.0]

    return mujoco, model, data, qpos_idx, qvel_idx
