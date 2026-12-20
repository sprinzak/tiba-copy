"""Execution recording and approach checks without a robot connection."""
import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np
from tiba.execution_log import save_execution


class ExecutionTests(unittest.TestCase):
    def test_recording_preserves_planned_and_partial_measured_joints(self):
        q = np.arange(35, dtype=float).reshape(5, 7)
        with tempfile.TemporaryDirectory() as folder:
            path = save_execution(q, q*0, q[:3], .001, 'interrupted', folder)
            with np.load(path) as data:
                np.testing.assert_array_equal(data['Q'], q)
                np.testing.assert_array_equal(data['measured_q'], q[:3])
                self.assertEqual(str(data['status']), 'interrupted')
                self.assertEqual(float(data['dt']), .001)

    def approach(self):
        # Extract only the method: do not construct a robot or import panda_py.
        source = Path('tiba/interface.py').read_text()
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'TibaInterface')
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_move_to_motion_start')
        ns = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), '<approach>', 'exec'), ns)
        return ns['_move_to_motion_start']

    def test_approach_is_slow_and_failure_aborts(self):
        panda = SimpleNamespace(move_to_joint_position=Mock(return_value=True),
                                get_state=Mock(return_value=SimpleNamespace()))
        owner = SimpleNamespace(panda=panda)
        target = [0.]*7
        with patch('builtins.print'):
            self.approach()(owner, target)
            panda.move_to_joint_position.assert_called_once_with(target, speed_factor=.05)
            panda.move_to_joint_position.return_value = False
            with self.assertRaises(RuntimeError):
                self.approach()(owner, target)
            panda.get_state.assert_called_once()
