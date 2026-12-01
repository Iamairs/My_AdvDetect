import unittest
from research.r015_sar_benchmark.dofa_selection import select_front


class DoFASelectionTest(unittest.TestCase):
    def test_two_front_members_use_higher_auc_not_raw_norm(self):
        cheap={'scan':[8,64,0,1],'subsamples':4,'auroc':.8}
        accurate={'scan':[8,40,0,2],'subsamples':9,'auroc':.99}
        self.assertIs(select_front([cheap,accurate]),accurate)


if __name__=='__main__':
    unittest.main()
