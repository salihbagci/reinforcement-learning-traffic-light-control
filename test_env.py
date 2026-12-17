import unittest
import numpy as np
from env import SingleJunctionEnv

class EnvTests(unittest.TestCase):
    def test_bounds(self):
        env = SingleJunctionEnv()
        obs, _ = env.reset(seed=42)
        self.assertTrue(env.observation_space.contains(obs))
        for _ in range(1000):
            obs, _, done, _, _ = env.step(0)
            self.assertTrue(env.observation_space.contains(obs))
        self.assertTrue(done)
    def test_seed(self):
        a, b = SingleJunctionEnv(), SingleJunctionEnv()
        a.reset(seed=123)
        b.reset(seed=123)
        for _ in range(20):
            np.testing.assert_array_equal(a.step(0)[0], b.step(0)[0])
    def test_min_green(self):
        env = SingleJunctionEnv(min_green=10)
        env.reset()
        for _ in range(10):
            self.assertEqual(env.step(1)[0][4], 0)
        self.assertEqual(env.step(1)[0][4], 1)
