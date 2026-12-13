# C-MAPSS dataset overview
The `engines` table is the NASA C-MAPSS FD001 training set: run-to-failure trajectories of simulated turbofan engines. One row = one operational cycle (flight) of one engine. Column `unit` is the engine number (an integer id), `cycle` is the cycle counter starting at 1. Every engine runs until failure, so the last (maximum) cycle of a unit is its failure cycle and its total life (run-to-failure length). FD001 has one operating condition (sea level) and one fault mode (HPC degradation).

# Remaining useful life (RUL)
Column `RUL` = remaining useful life in cycles = (last cycle of that engine) - (current cycle). RUL is 0 at the final cycle of each engine. "Lifetime", "life", "run-to-failure length" or "number of cycles before failure" of an engine = max(cycle) for that unit. "Final cycle" or "last cycle" of an engine is the row where RUL == 0.

# Operational settings
Columns `op_1`, `op_2`, `op_3` are the three operational settings (altitude / Mach / throttle resolver angle related). In FD001 they are nearly constant.

# Temperature sensors
s_1 = T2, total temperature at fan inlet (degR).
s_2 = T24, total temperature at LPC (low-pressure compressor) outlet (degR).
s_3 = T30, total temperature at HPC (high-pressure compressor) outlet (degR).
s_4 = T50, total temperature at LPT (low-pressure turbine) outlet (degR).
Temperatures s_2, s_3, s_4 increase as the engine degrades.

# Pressure sensors
s_5 = P2, pressure at fan inlet (psia).
s_6 = P15, total pressure in bypass duct (psia).
s_7 = P30, total pressure at HPC outlet (psia); decreases with degradation.
s_11 = Ps30, static pressure at HPC outlet (psia); increases with degradation.
s_10 = epr, engine pressure ratio P50/P2.

# Speed sensors
s_8 = Nf, physical fan speed (rpm).
s_9 = Nc, physical core speed (rpm).
s_13 = NRf, corrected fan speed (rpm).
s_14 = NRc, corrected core speed (rpm).
s_18 = Nf_dmd, demanded fan speed (rpm).
s_19 = PCNfR_dmd, demanded corrected fan speed (rpm).

# Flow and other sensors
s_12 = phi, ratio of fuel flow to Ps30 (pps/psi); decreases with degradation.
s_15 = BPR, bypass ratio.
s_16 = farB, burner fuel-air ratio.
s_17 = htBleed, bleed enthalpy (integer valued).
s_20 = W31, HPT coolant bleed (lbm/s); decreases with degradation.
s_21 = W32, LPT coolant bleed (lbm/s); decreases with degradation.

# Constant sensors in FD001
In FD001 several sensors are (almost) constant and carry no degradation information: s_1, s_5, s_10, s_16, s_18, s_19 (and s_6 nearly constant). Informative sensors for prognostics are s_2, s_3, s_4, s_7, s_8, s_9, s_11, s_12, s_13, s_14, s_15, s_17, s_20, s_21.
