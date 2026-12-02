# DiffDrone
### Learning quadrotor control in cluttered environments using JAX differentiable simulation

![DiffDrone logo](./logo.png)

Inspired by Zhang et al. "Learning vision-based agile flight via differentiable physics". The input to the network is somewhat different in including a state estimate relative to the next `n_observable_targets` waypoints. A depth camera like outlay of scene depth sensing rays is optional. The default is a hedgehog-style depth sensor arrangement. No low-level controller is used for rate control, the motor thrusts are commanded directly. I have observed no advantage in using a simplified quadrotor model where rates and total thrust are controlled, but I also did not get the good balance between progress in the target direction and obstacle avoidance Zhang et al. reported. This project was part of the Model Predictive Control and Reinforcement Learning (MPCRL) summer school 2026 in Freiburg.

In `diffdrone.ipynb` a minimal setup for differentiable physics training for quadrotor flight is presented. Balancing reliable obstacle-avoidance and waypoint progress is hard. A small weight on collisions gives highly aggressive but wall-ignoring policies while a large weight gives strict obstacle avoidance without waypoint progress.

![Sample trajectory](./sample_trajectory.png)

In this sample trajectory, good progress along the waypoints is visble, but 

JAX differentiable physics were used to implement a differentiable simulator and rangefinder style sensors (with some agentic assistance) over a weekend. My learnings from that project were
1. Differentiable Physics training can work very reliably in unconstrained cases.
2. Obstacle avoidance is difficult to balance with rewards in the differentiable physics training framework.
3. Differentiating through ray-tracing needs some attention to avoid exploding gradients. The gradients from the change of intersection point position were cut, only the part of the gradient from changes in sensor position were used.

### How to run

Requires JAX(0.12.1), equinox(0.13.8), optax(0.2.9), numpy(2.5.5), matplotlib(3.11.2) and tqdm(4.70.1)