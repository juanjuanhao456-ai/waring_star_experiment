import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from completion import moments
from hybrid import refine,verify,attempt_reduction,completion_proposals
from run_hybrid_experiment import decode

ROOT=Path(__file__).resolve().parent


class HybridTests(unittest.TestCase):
    def test_pairing_keeps_exactly_requested_number_of_columns(self):
        nodes=np.array([[-.7,.2],[.6,-.8]])
        target=moments(nodes,[1,1.4],3)
        result=refine(3,target,nodes+np.array([[.02,-.01],[-.03,.01]]))
        self.assertTrue(result['success'])
        self.assertEqual(len(result['weights']),2)
        self.assertEqual(result['nodes'].shape,(2,2))

    def test_invalid_original_cannot_be_used_as_successful_reduction(self):
        target=moments([(-.7,.2),(.6,-.8)],[1,1.4],3)
        with self.assertRaises(ValueError):
            attempt_reduction(3,target,[(0,0),(1,1)],[1,1],1)

    def test_failure_preserves_original(self):
        nodes=np.array([[-.7,.2],[.6,-.8]])
        weights=np.array([1,1.4]);target=moments(nodes,weights,3)
        with patch('hybrid.completion_proposals',return_value=iter([])):
            result=attempt_reduction(3,target,nodes,weights,1)
        self.assertFalse(result['success'])
        self.assertTrue(result['validation']['success'])
        np.testing.assert_array_equal(result['nodes'],nodes)
        np.testing.assert_array_equal(result['weights'],weights)

    def test_warm_completion_preserves_all_observed_moments(self):
        nodes=np.array([[-.7,.2],[.6,-.8],[.2,.7]])
        weights=np.array([1,1.4,.9]);target=moments(nodes,weights,3)
        for proposal in completion_proposals(3,target,nodes,weights,2,starts=1,checkpoints=(0,2,5)):
            np.testing.assert_array_equal(proposal['completed_moments'][:len(target)],target)

    def test_polishing_does_not_require_completed_high_moments(self):
        payload=decode(json.loads((ROOT/'results'/'pilot_v1'/'quartic_four.json').read_text()))
        candidate=payload['attempts'][0]['recovery']
        self.assertFalse(candidate['success'])
        case=payload['case'];target=moments(case['nodes'],case['weights'],case['degree'])
        result=refine(case['degree'],target,np.asarray(candidate['nodes']))
        self.assertTrue(result['success'])
        self.assertEqual(result['terms'],4)


if __name__=='__main__':unittest.main(verbosity=2)
