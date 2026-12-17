# Reinforcement Learning for Traffic Signal Control

A simulated four-way intersection using Gymnasium and Stable-Baselines3 PPO. The agent observes four queue lengths, active phase and elapsed phase time; it chooses whether to retain or switch phase subject to a minimum green duration. Reward penalizes queue length and switching.

## Run
```bash
python -m pip install -r requirements.txt
python train.py
python evaluate.py
python benchmark.py
python -m unittest test_env -v
python -m streamlit run app.py
```
A historical PPO checkpoint and evaluation plots are included. Training uses four vectorized environments and 200,000 requested timesteps. The new benchmark compares PPO and a 20-step fixed-time policy across ten seeds and writes a separate CSV; no new benchmark values are claimed. Existing checkpoint was trained with the old observation bounds; retrain before interpreting results as the updated environment's learned policy.

![Historical queue comparison](results/eval_queues_compare.png)

## Limitations
Synthetic single-intersection model, capped queues, simplified service and no physical traffic validation. Random service draws can diverge between policies even with matching seeds. Results do not establish real-world traffic improvements.

Author: Salih Bağcı.
