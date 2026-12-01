import sys
import unittest

import torch

_test_argv = sys.argv
sys.argv = [sys.argv[0]]
from attacks.lie import LIEAdversary
sys.argv = _test_argv


class LIEEdgeCaseTests(unittest.TestCase):

    def test_zero_malicious_clients_returns_updates_unchanged(self):
        adversary = LIEAdversary(adversary_list=[])
        updates = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

        result = adversary.modify_updates(updates, n_malicious=0)

        self.assertIs(result, updates)
        torch.testing.assert_close(result, updates)


if __name__ == '__main__':
    unittest.main()
