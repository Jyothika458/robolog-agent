# Failure mode: collision
Signature: an abrupt, short (a few seconds) spike in joint torque and motor current, together with a large jump in position tracking error (pos_err of degrees instead of hundredths). Temperature is unaffected because the event is too short. Typical cause: the arm or payload hits an obstacle, fixture or person, or a gripped part snags. Recommended action: stop the cell, inspect the workspace and the end effector for damage, check the collision-detection threshold, and review the task program path near that timestamp.

# Failure mode: bearing_wear
Signature: a gradual, monotonic increase of joint torque magnitude over tens to hundreds of seconds at otherwise unchanged motion, with motor current rising in proportion and motor temperature drifting upward with a delay. Position error stays small. Typical cause: worn or poorly lubricated bearings or gearbox (rising friction). Recommended action: schedule maintenance, check lubrication and gearbox backlash, run a friction identification test, compare with the joint's historical torque baseline.

# Failure mode: overheating
Signature: motor temperature rises well above its usual level (often 15 degC or more) while torque and current remain normal for the motion. Because heat generation did not change, the cause is reduced cooling. Typical cause: blocked or failed cooling fan, clogged air filter, high ambient temperature in the cabinet, or thermal sensor drift. Recommended action: check the cooling fan and filters of that axis, verify ambient temperature, reduce duty cycle until resolved.

# Failure mode: sensor_dropout
Signature: a signal reads exactly zero (or a frozen constant) for a period while physically related signals are normal; for example motor current exactly 0.0 A while the joint is producing normal torque and moving. Physically impossible combinations point to a measurement fault, not a mechanical one. Typical cause: loose connector, broken sensor cable, ADC or fieldbus communication fault. Recommended action: inspect the sensor wiring and connectors of that axis, check drive diagnostics and fieldbus error counters.

# Failure mode: encoder_noise
Signature: high-frequency noise on joint position and velocity and an elevated, erratic position tracking error, while torque and current show no corresponding load change and temperature is normal. Typical cause: encoder signal interference (EMI), damaged encoder cable shielding, contaminated optical encoder disk. Recommended action: check encoder cable shielding and grounding, inspect the encoder, look for nearby sources of electromagnetic interference.

# Normal operation
Torque and current naturally vary with the task phase (higher when carrying payload in 'pick', 'transfer', 'place' and when the shoulder j2 and elbow j3 hold the arm against gravity). Temperature slowly warms up during the shift. These variations alone are not faults.
