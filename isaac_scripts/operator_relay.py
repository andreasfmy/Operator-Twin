"""Rele de operarios para Isaac Sim: TF + oclusion por ROS 2 (ejecutar en el Script Editor).

El rele NO escribe nada en el stage: escribir en USD en cada paso hacia que la
navegacion de los personajes reaccionara y chocaran entre si. Solo lee la pose
real de cada agente de omni.anim.behavior y publica con el rclpy de Isaac:

  /tf                  (tf2_msgs/TFMessage)
      World -> Picker_A_0, Picker_B_0, Receiver_0
      eje +X del frame = direccion frontal del personaje

  /operator_occlusion  (sensor_msgs/JointState)
      name[i]     = frame del operario
      position[i] = fraccion visible del robot en [0, 1]  (0 = ocluido)

Las marcas de tiempo se leen del nodo isaac_read_simulation_time del ActionGraph,
el mismo que alimenta /clock.

Requisito: borrar del ActionGraph el nodo ros2_publish_transform_tree de los
operarios (si no, publicaria los mismos frames congelados).

Uso: Set Up Simulation -> ejecutar este script -> Play.
Para detenerlo:  import builtins; builtins._operator_relay.stop()
"""
import builtins
import math

import omni.anim.behavior.core as bh_core
import omni.graph.core as og
import omni.usd
from omni.physx import get_physx_interface, get_physx_scene_query_interface
from pxr import Usd, UsdGeom

# =====================================================================
# PARAMETROS
# =====================================================================
# Nombre del frame en ROS -> prim raiz del operario creado por IRA
OPERATORS = {
    "Picker_A_0": "/World/Characters/Picker_A/Picker_A_0",
    "Picker_B_0": "/World/Characters/Picker_B/Picker_B_0",
    "Receiver_0": "/World/Characters/Receiver/Receiver_0",
}
WORLD_FRAME = "World"
TF_RATE = 30.0              # Hz
# Salida del nodo que alimenta /clock (misma base de tiempo)
SIM_TIME_ATTR = "/Root/ActionGraph/isaac_read_simulation_time.outputs:simulationTime"

# --- Oclusion ---
ENABLE_OCCLUSION = True
ROBOT_PRIM = "/Root/Nova_Carter_ROS/chassis_link"
# Choques con prims bajo estas rutas no bloquean la vista
IGNORE_PREFIXES = ("/Root/Nova_Carter_ROS", "/World/Characters")
HEAD_HEIGHT = 1.6           # m sobre los pies del operario
# Puntos del robot a los que se apunta, desplazados respecto a su centro [m]
ROBOT_POINTS = [
    (0.0, 0.0, 0.20), (0.0, 0.0, 0.50),     # centro, abajo y arriba
    (0.25, 0.0, 0.35), (-0.25, 0.0, 0.35),  # delante / detras
    (0.0, 0.25, 0.35), (0.0, -0.25, 0.35),  # izquierda / derecha
]
OCCLUSION_RATE = 20.0       # Hz
OCCLUSION_TOPIC = "/operator_occlusion"


def _xyz(v):
    """Convierte un carb.Float3 o una secuencia en una tupla (x, y, z)."""
    try:
        return float(v.x), float(v.y), float(v.z)
    except AttributeError:
        return float(v[0]), float(v[1]), float(v[2])


def _set_stamp(header, t):
    """Escribe el tiempo t [s] en un std_msgs/Header."""
    sec = int(t)
    nanosec = min(int(round((t - sec) * 1e9)), 999_999_999)
    header.stamp.sec = sec
    header.stamp.nanosec = nanosec


class OperatorRelay:
    def __init__(self):
        self._bh = bh_core.acquire_interface()
        self._stage = omni.usd.get_context().get_stage()
        self._physx = get_physx_interface()
        self._sq = get_physx_scene_query_interface()

        self._agents = {}      # frame -> agente de comportamiento
        self._yaw = {}         # frame -> ultimo yaw valido [rad]
        self._positions = {}   # frame -> ultima posicion (x, y, z) de los pies
        self._sim_accum = 0.0  # tiempo de fisica acumulado (alternativa)
        self._time_attr = None
        self._time_source = None
        self._tf_timer = 0.0
        self._occ_timer = 0.0

        self._init_ros()
        # Se llama en cada paso de fisica, solo mientras la simulacion corre
        self._sub = self._physx.subscribe_physics_step_events(self._on_step)
        print("[Relay] Activo. Esperando a los agentes...")

    # ------------------------------------------------------------------
    def _init_ros(self):
        import rclpy
        from geometry_msgs.msg import TransformStamped
        from sensor_msgs.msg import JointState
        from tf2_msgs.msg import TFMessage
        if not rclpy.ok():
            rclpy.init()
        self._TFMessage = TFMessage
        self._TransformStamped = TransformStamped
        self._JointState = JointState
        self._node = rclpy.create_node("operator_relay")
        self._tf_pub = self._node.create_publisher(TFMessage, "/tf", 10)
        self._occ_pub = self._node.create_publisher(JointState, OCCLUSION_TOPIC, 10)

    def _sim_time(self):
        """Tiempo de simulacion: el del grafo de /clock o, si falla, el acumulado."""
        if self._time_source != "physics":
            try:
                if self._time_attr is None:
                    self._time_attr = og.Controller.attribute(SIM_TIME_ATTR)
                t = float(self._time_attr.get())
                if self._time_source != "graph":
                    self._time_source = "graph"
                    print("[Relay] Tiempo: nodo isaac_read_simulation_time")
                return t
            except Exception as e:
                self._time_source = "physics"
                print(f"[Relay] No se pudo leer {SIM_TIME_ATTR} ({e}); "
                      "uso el tiempo de fisica acumulado")
        return self._sim_accum

    # ------------------------------------------------------------------
    def _on_step(self, dt):
        self._sim_accum += dt
        self._update_poses()

        self._tf_timer += dt
        if self._tf_timer >= 1.0 / TF_RATE:
            self._tf_timer = 0.0
            self._publish_tf()

        if ENABLE_OCCLUSION:
            self._occ_timer += dt
            if self._occ_timer >= 1.0 / OCCLUSION_RATE:
                self._occ_timer = 0.0
                self._publish_occlusion()

    # ------------------------------------------------------------------
    # Poses (solo lectura)
    # ------------------------------------------------------------------
    def _find_agent(self, root_path):
        """Busca bajo el operario el prim que tiene agente de comportamiento."""
        root = self._stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            return None
        for prim in Usd.PrimRange(root):
            agent = self._bh.get_agent(str(prim.GetPath()))
            if agent:
                return agent
        return None

    def _update_poses(self):
        for frame, root_path in OPERATORS.items():
            agent = self._agents.get(frame)
            if agent is None:
                agent = self._find_agent(root_path)
                if agent is None:
                    continue                       # aun no existe: reintentar
                self._agents[frame] = agent
                print(f"[Relay] {frame}: agente encontrado")

            try:
                p = agent.get_world_translation()
                f = agent.get_facing_direction()
            except Exception as e:                 # agente invalido (p. ej. tras un reset)
                print(f"[Relay] {frame}: agente perdido ({e}); se buscara de nuevo")
                self._agents.pop(frame, None)
                self._positions.pop(frame, None)
                continue
            if p is None or f is None:
                continue

            fx, fy, _ = _xyz(f)
            if math.hypot(fx, fy) > 1e-6:          # direccion nula: conservar yaw
                self._yaw[frame] = math.atan2(fy, fx)
            self._positions[frame] = _xyz(p)

    def _publish_tf(self):
        if not self._positions:
            return
        t = self._sim_time()
        msg = self._TFMessage()
        for frame, (x, y, z) in self._positions.items():
            yaw = self._yaw.get(frame, 0.0)
            ts = self._TransformStamped()
            _set_stamp(ts.header, t)
            ts.header.frame_id = WORLD_FRAME
            ts.child_frame_id = frame
            ts.transform.translation.x = x
            ts.transform.translation.y = y
            ts.transform.translation.z = z
            ts.transform.rotation.z = math.sin(yaw / 2.0)   # giro solo en Z
            ts.transform.rotation.w = math.cos(yaw / 2.0)
            msg.transforms.append(ts)
        self._tf_pub.publish(msg)

    # ------------------------------------------------------------------
    # Oclusion
    # ------------------------------------------------------------------
    def _robot_position(self):
        """Posicion del robot: primero desde PhysX, si no desde USD."""
        try:
            res = self._physx.get_rigidbody_transformation(ROBOT_PRIM)
            if res and res.get("ret_val"):
                return _xyz(res["position"])
        except Exception:
            pass
        prim = self._stage.GetPrimAtPath(ROBOT_PRIM)
        if not prim.IsValid():
            return None
        tr = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()).ExtractTranslation()
        return float(tr[0]), float(tr[1]), float(tr[2])

    def _ray_blocked(self, origin, target):
        """True si algo del entorno se interpone entre origin y target."""
        d = [target[i] - origin[i] for i in range(3)]
        dist = math.sqrt(sum(c * c for c in d))
        if dist < 1e-3:
            return False
        direction = tuple(c / dist for c in d)
        blocked = [False]

        def report(hit):
            if str(hit.collision).startswith(IGNORE_PREFIXES):
                return True                        # robot o persona: seguir buscando
            if hit.distance < dist:
                blocked[0] = True
                return False                       # basta un obstaculo: parar
            return True

        self._sq.raycast_all(origin, direction, dist, report)
        return blocked[0]

    def _visible_fraction(self, pos, robot):
        """Fraccion de rayos desde la cabeza que llegan al robot."""
        x, y, z = pos
        head = (x, y, z + HEAD_HEIGHT)
        visible = 0
        for ox, oy, oz in ROBOT_POINTS:
            target = (robot[0] + ox, robot[1] + oy, robot[2] + oz)
            if not self._ray_blocked(head, target):
                visible += 1
        return visible / len(ROBOT_POINTS)

    def _publish_occlusion(self):
        robot = self._robot_position()
        if robot is None or not self._positions:
            return
        msg = self._JointState()
        _set_stamp(msg.header, self._sim_time())
        msg.header.frame_id = WORLD_FRAME
        for frame, pos in self._positions.items():
            msg.name.append(frame)
            msg.position.append(self._visible_fraction(pos, robot))
        self._occ_pub.publish(msg)

    # ------------------------------------------------------------------
    def stop(self):
        self._sub = None                           # deja de llamarse en cada paso
        try:
            self._node.destroy_node()
        except Exception:
            pass
        print("[Relay] Detenido.")


# Si ya habia un rele activo (de esta version o de la anterior), se detiene antes
for _name in ("_operator_relay", "_operator_pose_relay"):
    _old = getattr(builtins, _name, None)
    if _old is not None:
        _old.stop()
        setattr(builtins, _name, None)
builtins._operator_relay = OperatorRelay()
