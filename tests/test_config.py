import hashlib
import unittest
from pathlib import Path

import support
from cc001.config import ConfigError, load_config, validate_config


class ValidConfigTests(unittest.TestCase):
    def test_real_configuration_loads(self):
        cfg = load_config(support.CONFIG_PATH)
        self.assertEqual(cfg.experiment, "CC-001A")
        self.assertEqual(cfg.revision, 2)
        self.assertEqual(cfg.experimental_seeds, (42, 43, 44, 45, 46))
        self.assertEqual(cfg.dataset_split_seed, 2026)
        self.assertEqual((cfg.train_size, cfg.validation_size), (10000, 2000))
        self.assertEqual((cfg.probe_size, cfg.probe_per_class), (500, 50))
        self.assertEqual(cfg.probe_permutation_task_index, 2)
        self.assertEqual((cfg.source_count, cfg.adaptation_count, cfg.task_count), (3, 5, 8))
        self.assertEqual((cfg.num_classes, cfg.input_dim, cfg.batch_size), (10, 784, 128))
        self.assertEqual((cfg.source_updates_per_task, cfg.adaptation_updates_per_task), (100, 100))

    def test_file_checksum_matches_the_bytes_on_disk(self):
        cfg = load_config(support.CONFIG_PATH)
        self.assertEqual(cfg.config_sha256, hashlib.sha256(support.CONFIG_PATH.read_bytes()).hexdigest())

    def test_acquisition_and_resource_fields(self):
        cfg = load_config(support.CONFIG_PATH)
        self.assertTrue(cfg.acquisition.base_url.startswith("https://"))
        self.assertEqual(len(cfg.acquisition.files), 4)
        self.assertEqual(cfg.acquisition.spec("train_images").name, "train-images-idx3-ubyte.gz")
        self.assertGreater(cfg.acquisition.network_timeout_seconds, 0)
        self.assertEqual(cfg.storage.data_root_env, "FLUCTLIGHT_DATA_ROOT")
        self.assertEqual(cfg.storage.work_root_env, "FLUCTLIGHT_WORK_ROOT")
        self.assertTrue(cfg.storage.forbid_system_drive)

    def test_stream_identifiers_are_distinct(self):
        cfg = load_config(support.CONFIG_PATH)
        identifiers = [spec.stream_id for spec in cfg.streams.values()]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        self.assertEqual(sorted(cfg.streams), sorted([
            "dataset_split", "probe_selection", "permutation", "teacher_init",
            "student_init", "source_minibatch", "adaptation_minibatch"]))

    def test_unfrozen_protocol_is_rejected_unless_allowed(self):
        def mutate(raw):
            support.set_path(raw, ["protocol", "status"], "specified")
        with self.assertRaisesRegex(ConfigError, "protocol.status"):
            support.make_config(mutate)
        self.assertEqual(support.make_config(mutate, require_frozen=False).revision, 2)


class InvalidConfigTests(unittest.TestCase):
    def assert_rejected(self, mutate, expected):
        with self.assertRaises(ConfigError) as context:
            support.make_config(mutate)
        self.assertIn(expected, str(context.exception))

    def test_missing_values_are_rejected_without_defaults(self):
        paths = [
            ["protocol", "revision"], ["seeds", "experimental"], ["seeds", "dataset_split"], ["seeds", "smoke"],
            ["dataset", "train", "size"], ["dataset", "validation", "size"], ["dataset", "num_classes"],
            ["dataset", "input_dim"], ["dataset", "acquisition", "base_url"],
            ["dataset", "acquisition", "limits", "network_timeout_seconds"],
            ["dataset", "acquisition", "limits", "max_download_bytes"],
            ["dataset", "idx_validation", "image_magic"], ["dataset", "idx_validation", "train_count"],
            ["tasks", "source_count"], ["tasks", "adaptation_count"], ["tasks", "task_indices"],
            ["evaluation", "diagnostics", "probe", "size"], ["evaluation", "diagnostics", "probe_permutation_task_index"],
            ["training", "batch_size"], ["training", "minibatch_stream", "drop_last"],
            ["execution", "dataloader_workers"], ["execution", "intra_op_threads"],
            ["resources", "storage", "min_free_gib"], ["resources", "storage", "forbid_system_drive"],
            ["rng", "streams", "permutation"], ["rng", "streams", "dataset_split"],
            ["smoke", "train_size"], ["analysis", "seeds_per_group"],
        ]
        for path in paths:
            with self.subTest(path=".".join(path)):
                self.assert_rejected(lambda raw, p=path: support.del_path(raw, p), ".".join(path))

    def test_wrong_types_are_rejected(self):
        cases = [
            (["seeds", "experimental"], "42", "seeds.experimental"),
            (["seeds", "dataset_split"], "2026", "seeds.dataset_split"),
            (["training", "batch_size"], 128.0, "training.batch_size"),
            (["dataset", "train", "size"], True, "dataset.train.size"),
            (["resources", "storage", "min_free_gib"], "2", "min_free_gib"),
            (["resources", "storage", "forbid_system_drive"], "yes", "forbid_system_drive"),
            (["dataset", "acquisition", "base_url"], 7, "base_url"),
            (["rng", "streams"], [1, 2], "rng.streams"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path)):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)

    def test_out_of_range_and_inconsistent_values_are_rejected(self):
        cases = [
            (["training", "batch_size"], 0, "training.batch_size"),
            (["training", "batch_size"], 10001, "training size"),
            (["dataset", "train", "size"], 59000, "exceeds the training pool"),
            (["dataset", "validation", "size"], 0, "dataset.validation.size"),
            (["seeds", "experimental"], [42, 42, 43, 44, 45], "distinct"),
            (["seeds", "experimental"], [42, 43, 44, 45, -1], "at least 0"),
            (["seeds", "experimental"], [42, 43, 44, 45], "seeds_per_group"),
            (["seeds", "smoke"], 42, "smoke seed"),
            (["tasks", "permutations_per_seed"], 9, "permutations_per_seed"),
            (["tasks", "task_indices", "source"], [0, 1, 3], "task_indices.source"),
            (["tasks", "task_indices", "adaptation"], [3, 4, 5, 6], "task_indices.adaptation"),
            (["evaluation", "diagnostics", "probe", "size"], 499, "per_class x num_classes"),
            (["evaluation", "diagnostics", "probe_permutation_task_index"], 1, "third source-task"),
            (["resources", "storage", "min_free_gib"], 0, "min_free_gib"),
            (["dataset", "acquisition", "limits", "network_timeout_seconds"], 0, "network_timeout_seconds"),
            (["dataset", "acquisition", "limits", "total_download_timeout_seconds"], 5, "total_download_timeout_seconds"),
            (["dataset", "acquisition", "limits", "max_download_bytes"], 10**10, "max_download_bytes"),
            (["execution", "intra_op_threads"], 0, "intra_op_threads"),
            (["execution", "dataloader_workers"], 1, "dataloader_workers"),
            (["execution", "device"], "cuda", "execution.device"),
            (["training", "device"], "cuda", "training.device"),
            (["execution", "sequential_execution"], False, "sequential_execution"),
            (["execution", "parallel_runs"], True, "parallel_runs"),
            (["dataset", "idx_validation", "label_max"], 8, "dataset.idx_validation"),
            (["dataset", "input_dim"], 700, "input_dim"),
            (["dataset", "split", "stratification"], "equal", "stratification"),
            (["dataset", "validation", "disjoint_from_train"], False, "disjoint_from_train"),
            (["training", "minibatch_stream", "drop_last"], False, "drop_last"),
            (["smoke", "probe_size"], 95, "smoke.probe_size"),
            (["smoke", "test_access"], "allowed", "smoke.test_access"),
            (["analysis", "seeds_per_group"], 3, "seeds_per_group"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)

    def test_the_test_split_must_stay_locked(self):
        self.assert_rejected(lambda raw: support.set_path(raw, ["dataset", "test", "locked"], False), "dataset.test.locked")

    def test_acquisition_rules_are_enforced(self):
        def http_url(raw):
            support.set_path(raw, ["dataset", "acquisition", "base_url"], "http://example.org/mnist/")
        def no_slash(raw):
            support.set_path(raw, ["dataset", "acquisition", "base_url"], "https://example.org/mnist")
        def bad_hash(raw):
            raw["dataset"]["acquisition"]["files"][0]["sha256"] = "XYZ"
        def short_hash(raw):
            raw["dataset"]["acquisition"]["files"][1]["sha256"] = "ab" * 31
        def missing_role(raw):
            raw["dataset"]["acquisition"]["files"].pop()
        def path_in_name(raw):
            raw["dataset"]["acquisition"]["files"][0]["name"] = "../train-images-idx3-ubyte.gz"
        def duplicate_name(raw):
            raw["dataset"]["acquisition"]["files"][1]["name"] = raw["dataset"]["acquisition"]["files"][0]["name"]
        def test_role_in_download_list(raw):
            support.set_path(raw, ["dataset", "acquisition", "download_roles_before_test_unlock"], ["train_images", "test_images"])
        for mutate, expected in [
            (http_url, "https URL"), (no_slash, "https URL"), (bad_hash, "sha256"), (short_hash, "sha256"),
            (missing_role, "exactly the roles"), (path_in_name, "plain .gz file name"),
            (duplicate_name, "unique"), (test_role_in_download_list, "download_roles_before_test_unlock"),
        ]:
            with self.subTest(case=mutate.__name__):
                self.assert_rejected(mutate, expected)

    def test_stream_rules_are_enforced(self):
        def same_id(raw):
            support.set_path(raw, ["rng", "streams", "teacher_init", "entropy_template"], "[seed, 10]")
        def bad_split_seed(raw):
            support.set_path(raw, ["rng", "streams", "dataset_split", "entropy"], [7, 0])
        def wrong_token(raw):
            support.set_path(raw, ["rng", "streams", "permutation", "entropy_template"], "[seed, 10, source_task_index]")
        def not_a_template(raw):
            support.set_path(raw, ["rng", "streams", "student_init", "entropy_template"], "seed 21")
        def unknown_token(raw):
            support.set_path(raw, ["rng", "streams", "student_init", "entropy_template"], "[seed, 21, banana]")
        for mutate, expected in [
            (same_id, "stream identifiers must all differ"), (bad_split_seed, "seeds.dataset_split"),
            (wrong_token, "index token"), (not_a_template, "entropy_template"), (unknown_token, "entropy_template"),
        ]:
            with self.subTest(case=mutate.__name__):
                self.assert_rejected(mutate, expected)

    def test_malformed_toml_and_missing_files(self):
        with support.scratch_dir() as folder:
            bad = Path(folder) / "bad.toml"
            bad.write_text("this is = = not toml\n", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "not valid TOML"):
                load_config(bad)
            with self.assertRaisesRegex(ConfigError, "cannot read"):
                load_config(Path(folder) / "missing.toml")
            empty = Path(folder) / "empty.toml"
            empty.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "protocol"):
                load_config(empty)

    def test_top_level_must_be_a_table(self):
        with self.assertRaises(ConfigError):
            validate_config([1, 2, 3], config_sha256="0" * 64)


class ModelAndDistillationConfigTests(unittest.TestCase):
    def assert_rejected(self, mutate, expected):
        with self.assertRaises(ConfigError) as context:
            support.make_config(mutate)
        self.assertIn(expected, str(context.exception))

    def test_frozen_architectures_and_hyperparameters(self):
        cfg = support.make_config()
        teacher, student = cfg.models.spec("A"), cfg.models.spec("B")
        self.assertEqual(teacher.layer_sizes, (784, 256, 256, 10))
        self.assertEqual(teacher.trainable_parameters, 269322)
        for key in "BCD":
            self.assertEqual(cfg.models.spec(key).layer_sizes, (784, 64, 64, 10))
            self.assertEqual(cfg.models.spec(key).trainable_parameters, 55050)
        self.assertEqual(student.init_stream, "student_init")
        self.assertEqual(teacher.init_stream, "teacher_init")
        self.assertEqual((cfg.models.hidden_activation, cfg.models.output, cfg.models.initialization),
                         ("relu", "raw_logits", "pytorch_default_linear"))
        self.assertEqual((cfg.distillation.temperature, cfg.distillation.alpha), (2.0, 0.5))
        self.assertNotIn("E", cfg.models.specs, "model E is reserved and has no specification")

    def test_invalid_model_definitions_are_rejected(self):
        cases = [
            (["models", "A", "layer_sizes"], [784, 256, 10], "layer_sizes"),
            (["models", "A", "layer_sizes"], [783, 256, 256, 10], "dataset.input_dim"),
            (["models", "A", "layer_sizes"], [784, 256, 256, 9], "dataset.num_classes"),
            (["models", "A", "trainable_parameters"], 269321, "implied by layer_sizes"),
            (["models", "B", "trainable_parameters"], 55051, "implied by layer_sizes"),
            (["models", "C", "layer_sizes"], [784, 64, 32, 10], "implied by layer_sizes"),
            (["models", "D", "init_stream"], "teacher_init", "models.D.init_stream"),
            (["models", "A", "init_stream"], "student_init", "models.A.init_stream"),
            (["models", "hidden_activation"], "tanh", "models.hidden_activation"),
            (["models", "output"], "softmax", "models.output"),
            (["models", "initialization"], "custom", "models.initialization"),
            (["models", "E", "in_scope"], True, "models.E.in_scope"),
            (["models", "A", "layer_sizes"], [784, 0, 256, 10], "layer_sizes"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)

    def test_students_must_share_one_architecture(self):
        def mutate(raw):
            support.set_path(raw, ["models", "C", "layer_sizes"], [784, 32, 32, 10])
            support.set_path(raw, ["models", "C", "trainable_parameters"], 784 * 32 + 32 + 32 * 32 + 32 + 32 * 10 + 10)
        self.assert_rejected(mutate, "identical layer_sizes")

    def test_missing_model_and_distillation_values_are_rejected(self):
        for path in (["models", "A"], ["models", "B", "layer_sizes"], ["models", "D", "name"], ["models", "E"],
                     ["training", "distillation"], ["training", "distillation", "temperature"], ["training", "distillation", "alpha"]):
            with self.subTest(path=".".join(path)):
                self.assert_rejected(lambda raw, p=path: support.del_path(raw, p), ".".join(path))

    def test_invalid_distillation_hyperparameters_are_rejected(self):
        cases = [
            (["training", "distillation", "temperature"], 0.0, "temperature"),
            (["training", "distillation", "temperature"], -2.0, "temperature"),
            (["training", "distillation", "temperature"], float("nan"), "temperature"),
            (["training", "distillation", "temperature"], float("inf"), "temperature"),
            (["training", "distillation", "temperature"], "2.0", "temperature"),
            (["training", "distillation", "alpha"], -0.01, "alpha"),
            (["training", "distillation", "alpha"], 1.01, "alpha"),
            (["training", "distillation", "alpha"], float("nan"), "alpha"),
            (["training", "distillation", "alpha"], True, "alpha"),
            (["training", "distillation", "applies_to"], ["B", "C"], "applies_to"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)

    def test_closed_interval_endpoints_are_accepted(self):
        for alpha in (0.0, 1.0):
            cfg = support.make_config(lambda raw, a=alpha: support.set_path(raw, ["training", "distillation", "alpha"], a))
            self.assertEqual(cfg.distillation.alpha, alpha)


class OptimizerScheduleAndBudgetConfigTests(unittest.TestCase):
    def assert_rejected(self, mutate, expected):
        with self.assertRaises(ConfigError) as context:
            support.make_config(mutate)
        self.assertIn(expected, str(context.exception))

    def test_frozen_optimizer_execution_and_schedule(self):
        cfg = support.make_config()
        optimizer = cfg.optimizer
        self.assertEqual((optimizer.name, optimizer.lr, optimizer.betas, optimizer.eps, optimizer.weight_decay),
                         ("Adam", 0.001, (0.9, 0.999), 1e-08, 0.0))
        self.assertEqual([optimizer.amsgrad, optimizer.maximize, optimizer.capturable, optimizer.differentiable, optimizer.decoupled_weight_decay],
                         [False] * 5)
        self.assertEqual((optimizer.foreach, optimizer.fused, optimizer.gradient_clipping, optimizer.learning_rate_schedule),
                         ("library_default", "library_default", "none", "none"))
        self.assertEqual((cfg.execution.intra_op_threads, cfg.execution.inter_op_threads, cfg.execution.dataloader_workers,
                          cfg.execution.deterministic_algorithms), (2, 1, 0, True))
        self.assertEqual(cfg.curve_updates, (0, 10, 25, 50, 75, 100))

    def test_unsupported_or_invalid_optimizer_settings_are_rejected(self):
        base = ["training", "optimizer"]
        cases = [
            (base + ["name"], "SGD", "training.optimizer.name"),
            (base + ["lr"], 0.0, "training.optimizer.lr"),
            (base + ["lr"], 2.0, "training.optimizer.lr"),
            (base + ["lr"], "0.001", "training.optimizer.lr"),
            (base + ["betas"], [0.9], "betas"),
            (base + ["betas"], [0.9, 1.0], "betas"),
            (base + ["betas"], [-0.1, 0.9], "betas"),
            (base + ["betas"], "0.9,0.999", "betas"),
            (base + ["eps"], 0.0, "training.optimizer.eps"),
            (base + ["eps"], -1e-8, "training.optimizer.eps"),
            (base + ["weight_decay"], 0.01, "weight_decay"),
            (base + ["amsgrad"], True, "amsgrad"),
            (base + ["maximize"], True, "maximize"),
            (base + ["capturable"], True, "capturable"),
            (base + ["differentiable"], True, "differentiable"),
            (base + ["decoupled_weight_decay"], True, "decoupled_weight_decay"),
            (base + ["foreach"], "true", "foreach"),
            (base + ["fused"], "true", "fused"),
            (base + ["gradient_clipping"], "norm", "gradient_clipping"),
            (base + ["learning_rate_schedule"], "cosine", "learning_rate_schedule"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)

    def test_missing_optimizer_values_are_rejected_without_defaults(self):
        for key in ("name", "lr", "betas", "eps", "weight_decay", "amsgrad", "maximize", "capturable", "differentiable",
                    "decoupled_weight_decay", "foreach", "fused", "gradient_clipping", "learning_rate_schedule"):
            with self.subTest(key=key):
                self.assert_rejected(lambda raw, k=key: support.del_path(raw, ["training", "optimizer", k]), f"training.optimizer.{key}")
        self.assert_rejected(lambda raw: support.del_path(raw, ["training", "optimizer"]), "training.optimizer")

    def test_execution_and_schedule_rules(self):
        cases = [
            (["execution", "deterministic_algorithms"], False, "deterministic_algorithms"),
            (["evaluation", "adaptation_curve_updates"], [5, 10, 25, 50, 75, 100], "start at update 0"),
            (["evaluation", "adaptation_curve_updates"], [0, 10, 10, 50, 75, 100], "strictly increasing"),
            (["evaluation", "adaptation_curve_updates"], [0, 10, 25, 50, 75, 90], "must end at"),
            (["evaluation", "adaptation_curve_updates"], [0, 10, 25, 50, 75, 120], "must end at"),
            (["evaluation", "pre_adaptation", "models"], ["A", "B", "C"], "A, B, C, D"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)
        self.assert_rejected(lambda raw: support.del_path(raw, ["evaluation", "adaptation_curve_updates"]), "adaptation_curve_updates")
        self.assert_rejected(lambda raw: support.del_path(raw, ["execution", "deterministic_algorithms"]), "deterministic_algorithms")

    def test_update_budgets_must_agree_with_task_counts(self):
        cases = [
            (["training", "source_phase", "A", "total_updates"], 299, "total_updates"),
            (["training", "source_phase", "B_and_C", "total_updates"], 301, "total_updates"),
            (["training", "source_phase", "A", "order"], "round_robin_by_task", "order"),
            (["training", "source_phase", "B_and_C", "order"], "sequential_by_task", "order"),
            (["training", "source_phase", "teacher_frozen_after_source_phase"], False, "teacher_frozen"),
            (["training", "adaptation_phase", "total_updates_per_model"], 499, "total_updates_per_model"),
            (["training", "adaptation_phase", "models"], ["B", "C", "D"], "A, B, C, D"),
            (["training", "adaptation_phase", "teacher_supervision"], True, "teacher_supervision"),
            (["training", "adaptation_phase", "earlier_task_data_access"], "replay", "earlier_task_data_access"),
        ]
        for path, value, expected in cases:
            with self.subTest(path=".".join(path), value=value):
                self.assert_rejected(lambda raw, p=path, v=value: support.set_path(raw, p, v), expected)


if __name__ == "__main__":
    unittest.main()
