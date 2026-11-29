"""Source-level checks for Stage 5. They read the code as text and never import PyTorch."""

import ast
import unittest

import support

TORCH_FREE = ["metrics", "activation_metrics", "aggregation", "seedmetrics", "results", "aggregate"]
TORCH_USERS = ["diagnostics", "seedrun"]
ALL_STAGE5 = TORCH_FREE + TORCH_USERS
TORCH_MODULES = {"models", "losses", "optimizers", "train", "evaluation", "datacontext", "pipeline", "diagnostics", "seedrun"}
RANDOM_NAMES = {"manual_seed", "seed", "default_rng", "RandomState", "rand", "randn", "randint", "shuffle", "permutation", "random"}
TRAINING_NAMES = {"backward", "step", "zero_grad", "load_state_dict", "copy_", "requires_grad_", "set_state", "freeze", "unfreeze_model",
                  "build_optimizer", "training_step"}
TEST_SPLIT_WORDS = ("t10k", "test_images", "test_labels", "TEST_ROLES", "ALL_ROLES")


def path_of(name):
    return support.SOURCE_DIR / f"{name}.py"


def parse(name):
    return ast.parse(path_of(name).read_text(encoding="utf-8"))


def imported_modules(tree):
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            found.add(("." * node.level) + (node.module or ""))
            if node.level:
                found |= {alias.name for alias in node.names} if not node.module else set()
    return found


def local_imports(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            names.add(node.module.split(".")[0])
    return names


def used_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names


class StageFiveSourceTests(unittest.TestCase):
    def test_metric_aggregation_and_result_modules_import_no_pytorch(self):
        for name in TORCH_FREE:
            with self.subTest(module=name):
                tree = parse(name)
                self.assertNotIn("torch", imported_modules(tree))
                self.assertEqual(local_imports(tree) & TORCH_MODULES, set(), "a torch-free module must not import a torch module")

    def test_the_diagnostic_and_run_modules_are_the_only_ones_that_import_pytorch(self):
        for name in TORCH_USERS:
            self.assertIn("torch", imported_modules(parse(name)))

    def test_stage5_modules_draw_no_random_numbers(self):
        for name in ALL_STAGE5:
            with self.subTest(module=name):
                tree = parse(name)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute) and node.value.attr == "random":
                        self.fail(f"{name} uses a random generator: {node.attr}")
                self.assertNotIn("random", imported_modules(tree))
                self.assertEqual(used_names(tree) & {"manual_seed", "default_rng", "RandomState"}, set())

    def test_the_observer_cannot_train_or_modify_a_model(self):
        names = used_names(parse("diagnostics"))
        self.assertEqual(names & TRAINING_NAMES, set())
        self.assertIn("inference_mode", names)
        self.assertIn("eval", names)
        self.assertNotIn("optimizer", {n.lower() for n in names})

    def test_the_observer_only_reads_the_probe_through_the_data_context(self):
        text = path_of("diagnostics").read_text(encoding="utf-8")
        self.assertIn("data.probe_inputs()", text)
        self.assertNotIn("validation_chunks", text)
        self.assertNotIn("train_batch", text)
        self.assertNotIn("stream(", text)

    def test_the_test_split_is_never_referenced(self):
        for name in ALL_STAGE5:
            text = path_of(name).read_text(encoding="utf-8")
            for word in TEST_SPLIT_WORDS:
                with self.subTest(module=name, word=word):
                    self.assertNotIn(word, text)

    def test_every_json_dump_rejects_non_finite_numbers(self):
        for name in ALL_STAGE5:
            for node in ast.walk(parse(name)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("dumps", "dump"):
                    keywords = {k.arg: k.value for k in node.keywords}
                    with self.subTest(module=name, line=node.lineno):
                        self.assertIn("allow_nan", keywords)
                        self.assertIs(keywords["allow_nan"].value, False)

    def test_files_are_only_created_exclusively(self):
        for name in ALL_STAGE5:
            for node in ast.walk(parse(name)):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                    mode = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
                    with self.subTest(module=name, line=node.lineno):
                        self.assertEqual(mode, "xb", "result files are created exclusively and never opened for overwrite or append")
        used = used_names(parse("results"))
        self.assertEqual(used & {"write_text", "write_bytes", "unlink", "rmtree", "remove", "rename", "replace", "truncate"}, set())

    def test_only_the_seed_run_module_touches_the_pipeline(self):
        for name in TORCH_FREE + ["diagnostics"]:
            with self.subTest(module=name):
                self.assertNotIn("SeedPipeline", used_names(parse(name)))

    def test_results_never_delete_anything(self):
        for name in ("results", "aggregate", "seedrun", "diagnostics"):
            names = used_names(parse(name))
            self.assertEqual(names & {"rmtree", "unlink", "rmdir", "remove", "removedirs"}, set(), name)


if __name__ == "__main__":
    unittest.main()
