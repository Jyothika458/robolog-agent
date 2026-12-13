# Robot log overview
The `robot` table holds sensor logs of a 6-axis industrial robot arm doing repeated pick-and-place work. One row = one second. `timestamp` is a datetime, `episode` is the pick-and-place cycle number (integer, starting at 1), `step` is the second within the episode (0..299). `payload_kg` is the mass being carried (0 when the gripper is empty).

# Task phases
Column `task` is the phase of the episode, one of: 'approach', 'pick', 'transfer', 'place', 'return' (in that order). The payload is carried during 'pick', 'transfer' and 'place'. Each row is one second, so "time spent in a phase" in seconds = number of rows in that phase.

# Joint naming
Joints are named j1..j6 (j1 = base rotation, j2 = shoulder, j3 = elbow, j4-j6 = wrist). Every joint has six columns named `j{k}_{signal}`, e.g. `j3_temp`. When a question asks "which joint", answer with the joint name string such as 'j3'.

# Joint signals
`j{k}_pos` = joint angle in degrees.
`j{k}_vel` = joint velocity in degrees per second.
`j{k}_torque` = joint torque in Nm (can be negative; use absolute value for magnitude).
`j{k}_current` = motor current in amperes (signed, proportional to torque).
`j{k}_temp` = motor winding temperature in degrees Celsius.
`j{k}_pos_err` = position tracking error in degrees (non-negative), the difference between commanded and measured angle.

# Working with wide joint columns
To compare joints, select columns with a common suffix, e.g. `robot.filter(like='_temp')` or `[f'j{k}_temp' for k in range(1,7)]`, compute the statistic, then strip the suffix to get the joint name: `s.idxmax().split('_')[0]`. Total current across joints = sum of the six `_current` columns (use absolute values for magnitude).
