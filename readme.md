# DiffDrone
### End-to-end learning quadrotor control in cluttered environments using JAX

Inspired by Zhang et al. "Learning vision-based agile flight via differentiable physics". This project was part of the Model Predictive Control and Reinforcement Learning (MPCRL) summer school 2026 in Freiburg.

In `drone_test_jax.ipynb` a minimal setup for differentiable physics training for quadrotor flight is presented. Balancing reliable obstacle-avoidance and waypoint progress is hard, a small network manages to learn either a hyper-agile waypoint policy or an obstacle-avoiding less aggressive policy in under 10 minutes on a modern laptop CPU.

JAX differentiable physics were used to implement a differentiable simulator and rangefinder style sensors (with some agentic assistance) over a weekend. My learnings from that project were
1. JAX is really great.
2. Differentiable Physics training can work very reliably in unconstrained cases.
3. Hard constraints like obstacle avoidance are difficult to balance with rewards in the differentiable physics training framework.

### How to run

Requires JAX, numpy and matplotlib.