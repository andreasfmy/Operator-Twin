# OperatorState.msg
# Defines the structure of the Operator Awareness model published by the /awareness_state node in /operator_states.
# Published at the node's 'rate' parameter (20 Hz by default), using the operator and robot poses read from TF.
int32 agent_id          # Operator id, assigned by order in the 'operator_frames' parameter (starting at 'first_operator_id')
int32 robot_id
float32 awareness       # A in [0, 1]. Probability that the operator is aware of the robot given its exposure history (two-state continuous-time Markov chain).
float32 visual_evidence # V in [0, 1]. Instantaneous detection evidence: 0 if the robot is outside the field of view (fov_half_angle) or fully occluded; otherwise the logistic distance factor (0.5 at d50) multiplied by the visible fraction of the robot.
float32 head_yaw        # rad
float32 relative_angle  # rad. Angle between the head yaw and the direction of the robot's centroid. Positive anti-clockwise.
float32 distance        # m
bool occluded           # From /operator_occlusion (Isaac Sim raycasts from the operator's head to points of the robot): true when the visible fraction is 0 (every ray hits another collider first). If no recent occlusion data is available, the robot is assumed fully visible (false).
