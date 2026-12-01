"""Integration checks against the vendored native Evo configuration."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class NativeEvoConfigTest(unittest.TestCase):
    def test_frozen_base_seeds_native_evo_tree(self):
        from openmle_tta.evo_adapter import imports_from_clean_source, make_solver, BASELINE_CODE
        from openmle_tta.online_tta import seed_solver
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            'DEEPSEEK_API_KEY':'test-only', 'LOGGING_DIR':tmp,
        }):
            api=imports_from_clean_source();api['config_logger'](None)
            solver,_=make_solver(api,{api['TASK_DESCRIPTION']:'test','lower_is_better':True},Path(tmp),max_seconds=120)
            seed_solver(solver,api,BASELINE_CODE,{'metrics':{'mae':1.0},'per_window':[]})
            self.assertEqual(len(solver.journal.nodes),2)
            self.assertEqual(solver.journal.nodes[1].operators_used,['seed'])
            self.assertEqual(solver.journal.nodes[1].metric.value,1.0)
            solver._restore_solution_database_from_journal()

    def test_native_search_parameters_and_task_compatible_prompts(self):
        from openmle_tta.evo_adapter import imports_from_clean_source, make_solver

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "DEEPSEEK_API_KEY": "test-only", "LOGGING_DIR": tmp,
        }):
            api = imports_from_clean_source()
            api["config_logger"](None)
            solver, config = make_solver(
                api, {api["TASK_DESCRIPTION"]: "test task", "lower_is_better": True},
                Path(tmp), max_seconds=120,
            )
            self.assertIsInstance(solver, api["Evolutionary"])
            self.assertEqual((config.crossover_prob, config.num_generations,
                              config.individuals_per_generation, config.fresh_draft_prob),
                             (0.5, 80, 2, 0.2))
            self.assertEqual(set(config.operators), {"draft", "improve", "crossover", "debug", "analyze"})
            self.assertEqual(config.max_wall_time_secs, 120)
            for name, op in config.operators.items():
                parts = [op.system_message_prompt_template.template]
                if op.init_user_message_prompt_template:
                    parts.append(op.init_user_message_prompt_template.template)
                prompt = "\n".join(parts)
                self.assertNotIn("aggregate_improvement", prompt, name)
                self.assertNotIn("DATA_DIR", prompt, name)
                self.assertNotIn(".loom files", prompt, name)
            self.assertIn("{{prev_buggy_code}}", config.operators["debug"].init_user_message_prompt_template.template)
            self.assertIn("{{task_description}}", config.operators["draft"].init_user_message_prompt_template.template)
            self.assertIn("{{prev_terminal_output}}", config.operators["improve"].init_user_message_prompt_template.template)

            # Exercise the upstream search loop without an API call or dataset.
            # The production profile itself is checked above, before this test budget.
            config.num_generations = 1
            config.individuals_per_generation = 1
            solver._draft = lambda: api["Node"](
                code="def adapt(): pass", plan="test", parents=[solver.root_node], operators_used=["draft"])

            class FakeTask:
                def step_task(self, state, action):
                    return state, {
                        api["EXECUTION_OUTPUT"]: api["ExecutionResult"](
                            term_out=["ok"], exec_time=0, exit_code=0, timed_out=False),
                        api["VALIDATION_FITNESS"]: 1.0,
                        api["AUX_EVAL_INFO"]: {"status": "ok", "feedback": "test"},
                        "valid_solution": True,
                    }

            _, code, node = solver(FakeTask(), {"solver_interpreter": None})
            self.assertEqual(code, "def adapt(): pass")
            self.assertEqual(node.metric.value, 1.0)


if __name__ == "__main__":
    unittest.main()
