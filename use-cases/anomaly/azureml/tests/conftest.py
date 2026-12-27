import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
for path in (HERE.parent, HERE.parent / "train", HERE.parent / "scoring", REPO / "use-cases" / "common",
             REPO / "azureml" / "model-convert"):
    sys.path.insert(0, str(path))

# The scoring script imports the Azure ML inference server helpers, which are only in the endpoint image
try:
    import azureml.contrib.services.aml_request  # noqa: F401
except ImportError:
    class AMLResponse:
        def __init__(self, body, status):
            self.body, self.status = body, status

    stubs = {name: types.ModuleType(name) for name in
             ("azureml", "azureml.contrib", "azureml.contrib.services",
              "azureml.contrib.services.aml_request", "azureml.contrib.services.aml_response")}
    stubs["azureml.contrib.services.aml_request"].rawhttp = lambda f: f
    stubs["azureml.contrib.services.aml_response"].AMLResponse = AMLResponse
    sys.modules.update(stubs)
