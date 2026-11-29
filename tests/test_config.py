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


if __name__ == "__main__":
    unittest.main()
