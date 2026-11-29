"""Source-level checks for Stages 2 and 3. They read the code as text and never import PyTorch."""

import ast
import unittest

import support

MODELS = support.SOURCE_DIR / "models.py"
LOSSES = support.SOURCE_DIR / "losses.py"

FORBIDDEN_LAYER_AND_REGULARIZATION_NAMES = {
    "Dropout", "Dropout1d", "Dropout2d", "AlphaDropout", "BatchNorm1d", "BatchNorm2d", "LayerNorm",
    "GroupNorm", "InstanceNorm1d", "RMSNorm", "LocalResponseNorm", "Softmax", "LogSoftmax", "Sigmoid",
    "Tanh", "GELU", "LeakyReLU", "Embedding", "Conv1d", "Conv2d", "weight_decay", "clip_grad_norm_",
    "clip_grad_value_", "spectral_norm", "weight_norm",
}
FORBIDDEN_IO_NAMES = {"save", "load", "pickle", "dump", "dumps", "open", "write_text", "write_bytes"}
FORBIDDEN_TRAINING_NAMES = {"optim", "step", "zero_grad", "SGD", "Adam", "AdamW"}


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def attribute_and_name_set(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            names.add(node.name.split(".")[-1])
    return names


def attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def called_chains(tree):
    return {attribute_chain(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, (ast.Attribute, ast.Name))}


class ModelSourceTests(unittest.TestCase):
    def setUp(self):
        self.tree = parse(MODELS)
        self.names = attribute_and_name_set(self.tree)

    def test_no_extra_layers_normalization_dropout_or_regularization(self):
        self.assertEqual(self.names & FORBIDDEN_LAYER_AND_REGULARIZATION_NAMES, set())

    def test_only_default_linear_initialization_calls_are_used(self):
        init_calls = {c for c in called_chains(self.tree) if "init." in c}
        self.assertEqual(init_calls, {"nn.init.kaiming_uniform_", "nn.init.uniform_"})

    def test_only_linear_layers_and_relu_are_built(self):
        self.assertIn("Linear", self.names)
        self.assertIn("relu", self.names)
        linear_calls = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and attribute_chain(n.func) == "nn.Linear"]
        self.assertEqual(len(linear_calls), 1, "layers are created in one place")
        keywords = {k.arg: k.value for k in linear_calls[0].keywords}
        self.assertIn("bias", keywords)
        self.assertIs(keywords["bias"].value, True, "biases must be enabled")

    def test_models_module_writes_nothing_and_trains_nothing(self):
        self.assertEqual(self.names & FORBIDDEN_IO_NAMES, set())
        self.assertEqual(self.names & FORBIDDEN_TRAINING_NAMES, set())
        self.assertNotIn("backward", self.names)

    def test_global_random_state_is_restored_around_layer_construction(self):
        text = MODELS.read_text(encoding="utf-8")
        self.assertIn("torch.get_rng_state()", text)
        self.assertIn("torch.set_rng_state(saved)", text)
        self.assertNotIn("manual_seed(", text.replace("generator.manual_seed(", ""), "no global seeding")


class LossSourceTests(unittest.TestCase):
    def setUp(self):
        self.tree = parse(LOSSES)
        self.names = attribute_and_name_set(self.tree)
        self.calls = called_chains(self.tree)

    def test_uses_the_specified_torch_functions(self):
        for chain in ("F.cross_entropy", "F.log_softmax", "F.softmax", "F.kl_div"):
            self.assertIn(chain, self.calls)

    def test_kl_uses_batchmean_and_student_log_probs_first(self):
        kl_calls = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and attribute_chain(n.func) == "F.kl_div"]
        self.assertEqual(len(kl_calls), 1)
        call = kl_calls[0]
        keywords = {k.arg: k.value for k in call.keywords}
        self.assertEqual(keywords["reduction"].value, "batchmean")
        self.assertEqual([a.id for a in call.args], ["student_log_probs", "teacher_probs"], "input is the student, target is the teacher")
        self.assertNotIn("log_target", keywords)

    def test_softmax_calls_divide_by_the_temperature(self):
        text = LOSSES.read_text(encoding="utf-8")
        self.assertIn("F.log_softmax(student_logits / t, dim=1)", text)
        self.assertIn("F.softmax(teacher_logits / t, dim=1)", text)
        self.assertIn("(t * t) * kl", text)

    def test_losses_never_update_a_model_or_write_files(self):
        self.assertEqual(self.names & FORBIDDEN_TRAINING_NAMES, set())
        self.assertEqual(self.names & FORBIDDEN_IO_NAMES, set())
        self.assertNotIn("backward", self.names)
        self.assertNotIn("requires_grad_", self.names, "the loss module must not change gradient flags")

    def test_teacher_inference_runs_without_a_graph(self):
        text = LOSSES.read_text(encoding="utf-8")
        self.assertIn("with torch.no_grad():", text)


class PackageSourceTests(unittest.TestCase):
    def test_no_experiment_entry_point_exists_yet(self):
        # Stage 5 added the metric, aggregation, and result modules. The program that runs the whole experiment is still unwritten.
        names = {path.name for path in support.SOURCE_DIR.glob("*.py")}
        self.assertNotIn("run.py", names)

    def test_no_effective_rank_or_evaluation_metrics_in_the_new_modules(self):
        for path in (MODELS, LOSSES):
            text = path.read_text(encoding="utf-8").lower()
            for word in ("svd", "effective_rank", "erank", "lauc", "dead_relu"):
                self.assertNotIn(word, text, f"{path.name} must not contain {word}")


if __name__ == "__main__":
    unittest.main()
