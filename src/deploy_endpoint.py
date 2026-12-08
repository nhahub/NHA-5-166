import argparse
import json
import os
import tarfile

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel
from sagemaker.serverless import ServerlessInferenceConfig

REGION = "us-east-1"
BUCKET = "doc-entity-extraction-382597877869"
MODEL_DIR = os.path.join("outputs", "distilbert-aug-v2", "model")
CODE_DIR = "code"
TAR_PATH = "model.tar.gz"
S3_KEY = "models/distilbert-aug-v2/model.tar.gz"
ENDPOINT_NAME = "doc-entity-serverless"
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]


def find_role(session):
    iam = session.client("iam")
    roles = iam.list_roles(MaxItems=200)["Roles"]
    for r in roles:
        if "sagemaker" in r["RoleName"].lower():
            return r["Arn"]
    raise RuntimeError("مفيش Role فيها sagemaker في الاسم")


def build_tar():
    with tarfile.open(TAR_PATH, "w:gz") as tar:
        for f in MODEL_FILES:
            tar.add(os.path.join(MODEL_DIR, f), arcname=f)
        tar.add(os.path.join(CODE_DIR, "inference.py"), arcname="code/inference.py")
    print("tar size MB:", round(os.path.getsize(TAR_PATH) / 1024 / 1024, 1))


def deploy():
    session = boto3.Session(region_name=REGION)
    role = find_role(session)
    print("role:", role)

    build_tar()
    s3 = session.client("s3")
    s3.upload_file(TAR_PATH, BUCKET, S3_KEY)
    model_data = f"s3://{BUCKET}/{S3_KEY}"
    print("uploaded:", model_data)

    sm_session = sagemaker.Session(boto_session=session, default_bucket=BUCKET)
    model = HuggingFaceModel(
        model_data=model_data,
        role=role,
        transformers_version="4.37",
        pytorch_version="2.1",
        py_version="py310",
        sagemaker_session=sm_session,
    )
    predictor = model.deploy(
        endpoint_name=ENDPOINT_NAME,
        serverless_inference_config=ServerlessInferenceConfig(memory_size_in_mb=3072, max_concurrency=2),
    )
    print("endpoint ready:", ENDPOINT_NAME)
    return predictor


def invoke(words):
    rt = boto3.client("sagemaker-runtime", region_name=REGION)
    resp = rt.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Body=json.dumps({"words": words}),
    )
    return json.loads(resp["Body"].read())["tags"]


def delete():
    sm = boto3.client("sagemaker", region_name=REGION)
    for fn, kw in [
        (sm.delete_endpoint, {"EndpointName": ENDPOINT_NAME}),
        (sm.delete_endpoint_config, {"EndpointConfigName": ENDPOINT_NAME}),
    ]:
        try:
            fn(**kw)
            print("deleted:", list(kw.values())[0])
        except Exception as e:
            print("skip:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.delete:
        delete()
    elif a.test:
        w = "Invoice INV-2026-0045 Supplier: Nile Delta Packaging LLC , Cairo".split()
        print(list(zip(w, invoke(w))))
    else:
        deploy()
        w = "Invoice INV-2026-0045 Supplier: Nile Delta Packaging LLC , Cairo".split()
        print(list(zip(w, invoke(w))))