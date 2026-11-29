"""Source-level checks for Stage 4. They read the code as text and never import PyTorch."""

import ast
import re
import unittest

import support

NEW_MODULES = ["failures", "records", "datacontext", "optimizers", "evaluation", "train", "pipeline"]
PATHS = {name: support.SOURCE_DIR / f"{name}.py" for name in NEW_MODULES}
FORBIDDEN_WRITE_OR_LOAD = {"save", "load", "pickle", "dump", "dumps", "open", "write_text", "write_bytes", "makedirs", "mkdir"}
FORBIDDEN_DEVICE = {"cuda", "to", "device", "pin_memory", "mps", "xpu"}
FORBIDDEN_LOADER = {"DataLoader", "num_workers", "Dataset", "multiprocessing", "Thread", "ThreadPool", "ProcessPool", "Pool"}
STAGE5_FUNCTION_WORDS = ("lauc", "erank", "effective_rank", "dead_relu", "dead_fraction", "confidence_interval", "t_interval", "forgetting")


def tree_of(name):
    return ast.parse(PATHS[name].read_text(encoding="utf-8"))


def names_in(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.alias):
            found.add(node.name.split(".")[-1])
        elif isinstance(node, ast.keyword) and node.arg:
            found.add(node.arg)
    return found


def chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


class Stage4SourceTests(unittest.TestCase):
    def test_pipeline_modules_write_no_files_and_load_no_checkpoints(self):
        for name in NEW_MODULES:
            with self.subTest(module=name):
                self.assertEqual(names_in(tree_of(name)) & FORBIDDEN_WRITE_OR_LOAD, set())

    def test_cpu_only_with_no_loader_workers_or_threads_of_its_own(self):
        for name in NEW_MODULES:
            with self.subTest(module=name):
                names = names_in(tree_of(name))
                self.assertEqual(names & FORBIDDEN_DEVICE, set())
                self.assertEqual(names & FORBIDDEN_LOADER, set())

    def test_no_network_or_test_split_access_in_the_pipeline_modules(self):
        for name in NEW_MODULES:
            text = PATHS[name].read_text(encoding="utf-8")
            with self.subTest(module=name):
                for word in ("urllib", "ensure_file", "ensure_training_files", "verify_training_files", "load_training_data", "load_test_split", "http"):
                    self.assertNotIn(word, text)
                self.assertNotIn("t10k", text)

    def test_only_the_training_data_type_is_imported_from_the_mnist_module(self):
        for name in NEW_MODULES:
            for node in ast.walk(tree_of(name)):
                if isinstance(node, ast.ImportFrom) and node.module == "mnist":
                    self.assertEqual({a.name for a in node.names}, {"TrainingData"}, name)

    def test_no_global_seeding_or_hidden_randomness(self):
        for name in NEW_MODULES:
            with self.subTest(module=name):
                text = PATHS[name].read_text(encoding="utf-8")
                for forbidden in ("manual_seed", "np.random.seed", "random.seed", "np.random.rand", "torch.rand", "torch.randn", "import random"):
                    self.assertNotIn(forbidden, text)

    def test_only_the_training_step_updates_parameters(self):
        for name in NEW_MODULES:
            calls = {chain(n.func) for n in ast.walk(tree_of(name)) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name))}
            backward = {c for c in calls if c.endswith(".backward")}
            steps = {c for c in calls if c.endswith(".step")}
            if name == "train":
                self.assertEqual(backward, {"loss.backward"})
                self.assertEqual(steps, {"optimizer.step"})
            else:
                self.assertEqual(backward, set(), name)
                self.assertEqual(steps, set(), name)

    def test_no_stage_5_metric_functions_exist(self):
        for name in NEW_MODULES:
            for node in ast.walk(tree_of(name)):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    for word in STAGE5_FUNCTION_WORDS:
                        self.assertNotIn(word, node.name.lower(), f"{name}.{node.name}")

    def test_no_model_or_optimizer_construction_outside_the_intended_places(self):
        for name in NEW_MODULES:
            calls = {chain(n.func) for n in ast.walk(tree_of(name)) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name))}
            adam = {c for c in calls if c.endswith("optim.Adam")}
            self.assertEqual(adam, {"torch.optim.Adam"} if name == "optimizers" else set(), name)

    def test_adam_receives_every_setting_explicitly(self):
        tree = tree_of("optimizers")
        call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call) and chain(n.func) == "torch.optim.Adam")
        passed = {k.arg for k in call.keywords}
        self.assertEqual(passed, {"lr", "betas", "eps", "weight_decay", "amsgrad", "foreach", "maximize", "capturable",
                                  "differentiable", "fused", "decoupled_weight_decay"})

    def test_gradient_clipping_is_never_used(self):
        for name in NEW_MODULES:
            self.assertNotIn("clip_grad", PATHS[name].read_text(encoding="utf-8"))

    def test_baseline_configuration_file_is_the_frozen_one(self):
        text = (support.PACKAGE_ROOT / "configs" / "baseline.toml").read_text(encoding="utf-8")
        self.assertIn('status = "frozen"', text)
        self.assertEqual(len(re.findall(r"^revision = 2$", text, flags=re.M)), 1)


if __name__ == "__main__":
    unittest.main()
