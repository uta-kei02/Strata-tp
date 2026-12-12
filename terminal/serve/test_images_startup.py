"""The image line the server prints when it starts (serve/images.py startup_label).

serve/server.py used to print the upstream sd-cli defaults straight from the config - "<default model> <quant> on
<backend>" - even for a config whose "runner" is sdxl_python or comfy_api, so a machine drawing with a completely
different checkpoint announced a model it never used.  startup_label now asks the runner that will actually draw: an
explicit "model_name", then a named "model" (profile id, "browse:<folder>/<file>", or a {...} section), then that
runner's own file key, and the runner name itself in place of "backend".  The sd-cli section keeps the line it always
printed - its "diffusion_model" path was never named there - and no branch may print a machine path.

    python -m unittest serve.test_images_startup -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import images as images_api                     # noqa: E402
from serve.test_images import image_cfg                    # noqa: E402

ALPHA = "/models/one/alpha.safetensors"


class StartupLabel(unittest.TestCase):
    """One line: what this server draws with, and the program that draws it."""

    def test_the_sd_cli_section_says_what_it_always_said(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = image_cfg(tmp)
            self.assertEqual(images_api.startup_label(cfg),
                             f"{images_api.MODEL_NAME} {cfg['quant']} on {cfg['backend']}")

    def test_a_missing_section_falls_back_to_the_default_name(self):
        self.assertEqual(images_api.startup_label({}), f"{images_api.MODEL_NAME}  on ?")
        self.assertEqual(images_api.startup_label(None), f"{images_api.MODEL_NAME}  on ?")

    def test_a_python_runner_names_its_checkpoint_not_the_sd_cli_default(self):
        label = images_api.startup_label({"runner": "sdxl_python", "checkpoint": ALPHA})
        self.assertEqual(label, "alpha.safetensors  on sdxl_python")
        self.assertNotIn(images_api.MODEL_NAME, label)
        self.assertNotIn("/models", label)

    def test_a_comfy_workflow_names_itself(self):
        self.assertEqual(images_api.startup_label({"runner": "comfy_api", "workflow": "/w/flow.json"}),
                         "flow.json  on comfy_api")

    def test_the_synthesis_worker_names_its_checkpoint(self):
        self.assertEqual(images_api.startup_label({"runner": images_api.JIT_RUNNER, "checkpoint": ALPHA}),
                         "alpha.safetensors  on xmoe_rw_jit")

    def test_a_named_profile_is_resolved_to_its_file(self):
        for profiles in ({"omega": ALPHA}, [{"id": "omega", "path": ALPHA}],
                         {"omega": {"path": ALPHA}}):
            label = images_api.startup_label({"runner": "sdxl_python", "model": "omega", "profiles": profiles})
            self.assertEqual(label, "alpha.safetensors  on sdxl_python")

    def test_a_browse_reference_and_a_picked_section_are_read_too(self):
        self.assertEqual(images_api.startup_label({"runner": "sdxl_python", "model": "browse:two/beta.safetensors"}),
                         "beta.safetensors  on sdxl_python")
        self.assertEqual(images_api.startup_label({"runner": "sdxl_python",
                                                   "model": {"rel_path": "sub/gamma.safetensors"}}),
                         "gamma.safetensors  on sdxl_python")

    def test_an_explicit_label_outranks_every_file_key(self):
        label = images_api.startup_label({"runner": "sdxl_python", "model_name": "delta",
                                          "checkpoint": ALPHA, "diffusion_model": "/m/diffusion_model.bin"})
        self.assertEqual(label, "delta  on sdxl_python")

    def test_an_unknown_runner_is_treated_as_sd_cli(self):
        self.assertEqual(images_api.startup_label({"runner": "not-a-runner", "model_name": "delta",
                                                   "checkpoint": ALPHA}), "delta  on ?")

    def test_no_label_carries_a_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = image_cfg(tmp)
        for cfg in ({"runner": "sdxl_python", "checkpoint": ALPHA},
                    {"runner": "comfy_api", "workflow": "/deep/nested/dir/flow.json"},
                    {"runner": "sdxl_python", "model": "browse:two/beta.safetensors"},
                    written):
            label = images_api.startup_label(cfg)
            self.assertNotIn("/", label.split(" on ")[0], label)
            self.assertTrue(label.endswith(" on ?") or label.endswith(" on sdxl_python")
                            or label.endswith(" on comfy_api")
                            or label.endswith(f" on {cfg.get('backend')}"), label)


if __name__ == "__main__":
    unittest.main()
