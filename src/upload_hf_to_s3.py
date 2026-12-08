import argparse
import os
import boto3


def upload_directory(local_dir: str, bucket: str, prefix: str) -> int:
    s3 = boto3.client("s3")
    uploaded = 0
    for root, _, files in os.walk(local_dir):
        for fname in files:
            local_path = os.path.join(root, fname)
            rel_path = os.path.relpath(local_path, local_dir).replace("\\", "/")
            s3_key = f"{prefix.strip('/')}/{rel_path}" if prefix.strip("/") else rel_path
            s3.upload_file(local_path, bucket, s3_key)
            uploaded += 1
    return uploaded


def main():
    parser = argparse.ArgumentParser(description="Upload prepared HF dataset to S3")
    parser.add_argument("--local-dir", default="data/hf_dataset")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--prefix", default="doc-entity-extraction/week5/hf_dataset")
    args = parser.parse_args()

    if not os.path.isdir(args.local_dir):
        raise FileNotFoundError(f"Local dataset not found: {args.local_dir}")

    count = upload_directory(args.local_dir, args.bucket, args.prefix)
    print(f"Uploaded {count} files to s3://{args.bucket}/{args.prefix.strip('/')}")


if __name__ == "__main__":
    main()