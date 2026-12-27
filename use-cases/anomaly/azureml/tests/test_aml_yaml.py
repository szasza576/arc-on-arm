from pathlib import Path

import yaml

AZUREML = Path(__file__).resolve().parents[1]
REPO = AZUREML.parents[2]


def load(path):
    return yaml.safe_load(Path(path).read_text())


def test_training_job_is_the_cheap_serverless_trial():
    job = load(AZUREML / "train" / "job.yaml")
    assert "compute" not in job
    assert job["resources"]["instance_type"] == "Standard_NC4as_T4_v3"
    assert (job["inputs"]["max_steps"], job["inputs"]["max_minutes"], job["limits"]["timeout"]) == (3000, 20, 2700)
    assert job["inputs"]["model"] == "EfficientAd"


def test_quantization_jobs_run_on_cpu():
    generic, anomaly = load(REPO / "azureml" / "model-convert" / "job.yaml"), load(AZUREML / "quantize" / "job.yaml")
    for job in (generic, anomaly):
        assert "compute" not in job and job["resources"]["instance_type"] == "Standard_E4s_v3"
        assert job["command"] == generic["command"]
    assert (AZUREML / "quantize" / anomaly["code"]).resolve() == REPO / "azureml" / "model-convert"
    assert anomaly["inputs"]["preset"] == "anomaly"


def test_deployment_uses_the_npu_with_4_instances():
    deployment = load(AZUREML / "deployment" / "deployment.yaml")
    assert deployment["instance_type"] == "gpuinstancetype"
    assert (deployment["scale_settings"]["min_instances"], deployment["scale_settings"]["max_instances"]) == (4, 4)
    assert (AZUREML / "deployment" / deployment["code_configuration"]["code"] /
            deployment["code_configuration"]["scoring_script"]).exists()
    assert load(AZUREML / "deployment" / "endpoint.yaml")["name"] == deployment["endpoint_name"] == "lego-anomaly"


def test_data_asset_points_to_the_pictures():
    data = load(AZUREML / "data.yaml")
    assert data["name"] == "lego-anomaly-good" and len(list((AZUREML / data["path"]).glob("*.jpg"))) == 101
