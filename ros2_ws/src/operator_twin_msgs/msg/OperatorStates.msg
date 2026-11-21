# Groups the awareness of all the operators in the model and fixes the time stamp of the Operator Awareness model published by the /awareness_state node in /operator_states.

std_msgs/Header header  # stamp: simulation time of the most recent operator pose (from TF) used in this cycle. frame_id: the 'world_frame' parameter.
OperatorState[] operators # One entry per operator whose TF was available in this cycle.
