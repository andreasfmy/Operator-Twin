import math
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, TransformException
from operator_twin_msgs.msg import OperatorState, OperatorStates


def yaw_from_quaternion(q):
    """Rotacion en Z (yaw) a partir de un cuaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_angle(angle):
    """Normaliza un angulo a (-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class AwarenessStateNode(Node):
    """Publica la probabilidad de que cada operario sea consciente del robot.

    Entradas:  TF que publica Isaac Sim (world_frame -> operarios y robot)
    Salida:    /operator_states (operator_twin_msgs/OperatorStates)

    Modelo: cadena de Markov de dos estados en tiempo continuo
    (no consciente <-> consciente). A = P(consciente).

        a = lambda_acq * V          (tasa de adquisicion)
        b = lambda_dec * (1 - V)    (tasa de olvido)
        dA/dt = a * (1 - A) - b * A

    V = campo_de_vision * factor_distancia * (no ocluido), en [0, 1].

    Lanzar con use_sim_time:=true junto a Isaac Sim.
    """

    def __init__(self):
        super().__init__("awareness_state")

        # --- parametros del modelo (variables desde el DOE) ---------------
        self.declare_parameter("lambda_acq", 1.0)      # 1/s
        self.declare_parameter("lambda_dec", 0.1)      # 1/s
        self.declare_parameter("fov_half_angle", 90.0) # grados
        self.declare_parameter("d50", 8.0)             # m, factor distancia = 0.5
        self.declare_parameter("d_width", 1.5)         # m, suavidad de la caida
        self.declare_parameter("max_dt", 0.5)          # s, hueco maximo aceptado

        # --- parametros de la escena ------------------------------------------
        self.declare_parameter("world_frame", "World")
        # Un frame por operario; el primero recibe first_operator_id,
        # los siguientes los ids consecutivos.
        self.declare_parameter(
            "operator_frames", ["Picker_A_0", "Picker_B_0", "Receiver_0"])
        self.declare_parameter("first_operator_id", 1)
        self.declare_parameter("robot_frame", "base_link")
        self.declare_parameter("robot_id", 0)
        # Correccion si el eje frontal del personaje no es +X de su prim
        self.declare_parameter("yaw_offset", 0.0)      # grados
        self.declare_parameter("rate", 20.0)           # Hz

        # --- lectura de TF --------------------------------------------------
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # --- estado persistente (se conserva aunque falle una TF) ------------
        self._awareness = {}     # agent_id -> A
        self._last_stamp = {}    # agent_id -> Time de la ultima pose usada

        # --- salida y ritmo -------------------------------------------------
        self._pub = self.create_publisher(OperatorStates, "/operator_states", 10)
        rate = self.get_parameter("rate").value
        self.create_timer(1.0 / rate, self.tick)

    # ------------------------------------------------------------------
    def lookup_pose(self, frame):
        """Ultima pose de un frame en world_frame: (x, y, yaw, stamp)."""
        world = self.get_parameter("world_frame").value
        tf = self._tf_buffer.lookup_transform(world, frame, Time())
        tr = tf.transform.translation
        yaw = yaw_from_quaternion(tf.transform.rotation)
        return tr.x, tr.y, yaw, Time.from_msg(tf.header.stamp)

    # ------------------------------------------------------------------
    def compute_dt(self, agent_id, stamp):
        """dt de simulacion desde la ultima pose usada de este operario."""
        last = self._last_stamp.get(agent_id)
        if last is None:
            self._last_stamp[agent_id] = stamp
            return 0.0                    # primera pose: sin paso de integracion

        dt = (stamp - last).nanoseconds * 1e-9
        if dt <= 0.0:
            return 0.0                    # la pose no ha avanzado: no integrar
        self._last_stamp[agent_id] = stamp

        max_dt = self.get_parameter("max_dt").value
        if dt > max_dt:
            self.get_logger().warn(
                f"Operario {agent_id}: hueco de {dt:.3f} s, se recorta a {max_dt} s",
                throttle_duration_sec=5.0)
            dt = max_dt
        return dt

    # ------------------------------------------------------------------
    def tick(self):
        # --- robot -------------------------------------------------------------
        robot_frame = self.get_parameter("robot_frame").value
        try:
            rx, ry, _, _ = self.lookup_pose(robot_frame)
        except TransformException as e:
            self.get_logger().warn(
                f"Sin TF del robot '{robot_frame}': {e}", throttle_duration_sec=5.0)
            return

        # --- operarios -----------------------------------------------------
        out = OperatorStates()
        out.header.frame_id = self.get_parameter("world_frame").value
        newest = None
        first_id = self.get_parameter("first_operator_id").value

        for i, frame in enumerate(self.get_parameter("operator_frames").value):
            agent_id = first_id + i
            try:
                ax, ay, body_yaw, stamp = self.lookup_pose(frame)
            except TransformException as e:
                self.get_logger().warn(
                    f"Sin TF del operario '{frame}': {e}", throttle_duration_sec=5.0)
                continue                  # su A se conserva hasta que vuelva

            dt = self.compute_dt(agent_id, stamp)

            dx, dy = rx - ax, ry - ay
            distance = math.hypot(dx, dy)
            head_yaw = self.compute_head_yaw(body_yaw)
            rel = wrap_angle(math.atan2(dy, dx) - head_yaw)

            occluded = self.compute_occlusion(agent_id)
            V = self.compute_visual_evidence(rel, distance, occluded)
            A = self.integrate(agent_id, V, dt)

            st = OperatorState()
            st.agent_id = agent_id
            st.robot_id = self.get_parameter("robot_id").value
            st.awareness = A
            st.visual_evidence = V
            st.head_yaw = head_yaw
            st.relative_angle = rel
            st.distance = distance
            st.occluded = occluded
            out.operators.append(st)

            if newest is None or stamp.nanoseconds > newest.nanoseconds:
                newest = stamp

        if out.operators:
            out.header.stamp = newest.to_msg()
            self._pub.publish(out)

    # ------------------------------------------------------------------
    def compute_head_yaw(self, body_yaw):
        # Por ahora la cabeza mira hacia donde mira el cuerpo.
        offset = math.radians(self.get_parameter("yaw_offset").value)
        return wrap_angle(body_yaw + offset)

    # ------------------------------------------------------------------
    def compute_occlusion(self, agent_id):
        # Pendiente: vendra del raycast de Isaac Sim (paso 4 de la lista).
        return False

    # ------------------------------------------------------------------
    def distance_factor(self, distance):
        """1 cerca, 0.5 en d50, tiende a 0 lejos (logistica)."""
        d50 = self.get_parameter("d50").value
        width = max(1e-6, self.get_parameter("d_width").value)
        z = (distance - d50) / width
        if z > 50.0:                      # evita overflow de exp
            return 0.0
        return 1.0 / (1.0 + math.exp(z))

    # ------------------------------------------------------------------
    def compute_visual_evidence(self, relative_angle, distance, occluded):
        if occluded:
            return 0.0
        half = math.radians(self.get_parameter("fov_half_angle").value)
        if abs(relative_angle) >= half:
            return 0.0
        return self.distance_factor(distance)

    # ------------------------------------------------------------------
    def integrate(self, agent_id, V, dt):
        """Paso exacto de la cadena de Markov con V constante durante dt."""
        A = self._awareness.get(agent_id, 0.0)   # operario nuevo entra en 0

        if dt > 0.0:
            lam_acq = self.get_parameter("lambda_acq").value
            lam_dec = self.get_parameter("lambda_dec").value
            a = lam_acq * V
            b = lam_dec * (1.0 - V)
            k = a + b
            if k > 0.0:
                A_inf = a / k
                A = A_inf + (A - A_inf) * math.exp(-k * dt)

        A = min(1.0, max(0.0, A))         # solo por seguridad numerica
        self._awareness[agent_id] = A
        return A


def main():
    rclpy.init()
    node = AwarenessStateNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
