"""
PROJECTILE MOTION: IDEAL vs REALISTIC (WITH AIR DRAG)
========================================================

What this script does:
1. Simulates a projectile launched at an angle, two ways:
   - "Ideal" model: no air resistance (the simple equations from your
     A-level textbook, solved exactly).
   - "Realistic" model: includes air drag (force opposing motion,
     proportional to speed squared), solved numerically step-by-step
     because there's no neat formula once drag is involved.
2. Plots both trajectories on the same graph so you can compare them.
3. Lets you optionally add your OWN measured data points (from your
   real-life experiment) to see how well each model matches reality.

You only need to edit the "SETTINGS" section below. Everything else
runs automatically.

HOW TO RUN:
- Install requirements once:  pip install numpy matplotlib
- Then run:                   python projectile_motion.py
- A window will pop up showing the graph, and it also saves a copy
  as 'projectile_plot.png' in the same folder.
"""

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# SETTINGS — change these to match your experiment
# ============================================================

launch_speed = 8.0       # initial speed of the projectile, in m/s
launch_angle_deg = 40.0  # angle above the ground, in degrees

mass = 0.058              # mass of your object in kg (0.058 kg = a tennis ball)
drag_coefficient = 0.47   # roughly 0.47 for a sphere (dimensionless)
air_density = 1.225       # kg/m^3, density of air at sea level
radius = 0.033             # radius of the object in metres (tennis ball ~3.3cm)

g = 9.81  # acceleration due to gravity, m/s^2

# If you collected real data, put your measured (x, y) landing points
# or full trajectory points here, in metres. Leave empty list [] if
# you don't have any yet.
# Example: real_data_points = [(0, 0), (1.2, 0.8), (2.5, 1.1), (4.0, 0)]
real_data_points = []

# ============================================================
# PART 1: IDEAL MODEL (no air resistance) — exact formula
# ============================================================

theta = np.radians(launch_angle_deg)
vx0 = launch_speed * np.cos(theta)
vy0 = launch_speed * np.sin(theta)

# Time of flight for ideal projectile (lands back at launch height)
t_flight_ideal = 2 * vy0 / g
t_ideal = np.linspace(0, t_flight_ideal, 200)

x_ideal = vx0 * t_ideal
y_ideal = vy0 * t_ideal - 0.5 * g * t_ideal**2

range_ideal = x_ideal[-1]
max_height_ideal = (vy0**2) / (2 * g)

# ============================================================
# PART 2: REALISTIC MODEL (with air drag) — numerical (RK4)
# ============================================================
# Drag force magnitude:  F_drag = 0.5 * air_density * drag_coefficient * Area * v^2
# This force always points opposite to the velocity direction.

area = np.pi * radius**2
k = 0.5 * air_density * drag_coefficient * area  # drag constant

def acceleration(vx, vy):
    """Returns (ax, ay) including gravity and drag, given current velocity."""
    speed = np.sqrt(vx**2 + vy**2)
    drag_x = -k * speed * vx / mass
    drag_y = -k * speed * vy / mass
    ax = drag_x
    ay = -g + drag_y
    return ax, ay

def rk4_step(state, dt):
    """One step of RK4 integration. state = (x, y, vx, vy)."""
    x, y, vx, vy = state

    def deriv(s):
        x_, y_, vx_, vy_ = s
        ax, ay = acceleration(vx_, vy_)
        return np.array([vx_, vy_, ax, ay])

    s = np.array(state)
    k1 = deriv(s)
    k2 = deriv(s + 0.5 * dt * k1)
    k3 = deriv(s + 0.5 * dt * k2)
    k4 = deriv(s + dt * k3)
    return s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

dt = 0.001
state = np.array([0.0, 0.0, vx0, vy0])
x_drag, y_drag = [state[0]], [state[1]]

while True:
    state = rk4_step(state, dt)
    x_drag.append(state[0])
    y_drag.append(state[1])
    if state[1] < 0:  # stop once it hits the ground
        break

x_drag = np.array(x_drag)
y_drag = np.array(y_drag)
range_drag = x_drag[-1]
max_height_drag = y_drag.max()

# ============================================================
# PART 3: RESULTS SUMMARY
# ============================================================

print("=" * 50)
print("IDEAL MODEL (no air resistance)")
print(f"  Range:       {range_ideal:.2f} m")
print(f"  Max height:  {max_height_ideal:.2f} m")
print(f"  Flight time: {t_flight_ideal:.2f} s")
print()
print("REALISTIC MODEL (with air drag)")
print(f"  Range:       {range_drag:.2f} m")
print(f"  Max height:  {max_height_drag:.2f} m")
print("=" * 50)
print(f"Drag reduced the range by "
      f"{100 * (range_ideal - range_drag) / range_ideal:.1f}%")

# ============================================================
# PART 4: PLOT
# ============================================================

plt.figure(figsize=(9, 5.5))
plt.plot(x_ideal, y_ideal, label="Ideal (no drag)", linewidth=2)
plt.plot(x_drag, y_drag, label="Realistic (with drag)", linewidth=2)

if real_data_points:
    rx = [p[0] for p in real_data_points]
    ry = [p[1] for p in real_data_points]
    plt.scatter(rx, ry, color="red", zorder=5, label="My measured data")

plt.title(f"Projectile Motion: {launch_speed} m/s at {launch_angle_deg}°")
plt.xlabel("Horizontal distance (m)")
plt.ylabel("Height (m)")
plt.axhline(0, color="gray", linewidth=0.5)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("projectile_plot.png", dpi=150)
plt.show()