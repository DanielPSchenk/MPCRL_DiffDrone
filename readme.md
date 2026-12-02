# DiffDrone
### End-to-end learning quadrotor control in cluttered environments using JAX

Inspired by Zhang et al. "Learning vision-based agile flight via differentiable physics". The input to the network is somewhat different in inclusing a state estimate relative to the next `n_observable_targets` waypoints. A depth camera like outlay of scene depth sensing rays is optional, but the default has a hedgehog-style depth sensor arrangement. Also no low-level controller is used for rate control, the motor thrusts are commanded directly. I have seen no advantage in using a simplified quadrotor model where rates and total thrust are controlled, but I also did not get the good balance between progress in the target direction and obstacle avoidance Zhang et al. reported. This project was part of the Model Predictive Control and Reinforcement Learning (MPCRL) summer school 2026 in Freiburg.

In `diffdrone.ipynb` a minimal setup for differentiable physics training for quadrotor flight is presented. Balancing reliable obstacle-avoidance and waypoint progress is hard. The small network manages to learn either a hyper-agile waypoint policy or an obstacle-avoiding less aggressive policy in under 10 minutes on a modern laptop CPU.

JAX differentiable physics were used to implement a differentiable simulator and rangefinder style sensors (with some agentic assistance) over a weekend. My learnings from that project were
1. JAX is really great.
2. Differentiable Physics training can work very reliably in unconstrained cases.
3. Obstacle avoidance is difficult to balance with rewards in the differentiable physics training framework.
4. Differentiating through ray-tracing needs some attention to avoid exploding gradients. The gradients from the change of intersection point position were cut, only the part of the gradient from changes in sensor position were used.

### How to run

Requires JAX, numpy and matplotlib.