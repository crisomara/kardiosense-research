# Docker and Kubernetes

One image holds the `kardiosense` command line. It runs the smoke run, the full pipeline or any
single step. Data and outputs live on mounted volumes, never in the image.

## Build

```bash
# CPU (default)
docker build -t kardiosense-research:4.0.0 .

# CUDA 12.1, for training on an NVIDIA GPU
docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
    -t kardiosense-research:4.0.0-cu121 .
```

Both builds start from `python:3.11.10-slim-bookworm` and install torch 2.3.0 from the chosen
PyTorch index, then the package with its exact pins. The CUDA runtime ships inside the cu121
wheel, so the host only needs an NVIDIA driver and the NVIDIA container toolkit. The image runs as
an unprivileged user (uid 10001) and has `wget` for the PhysioNet folders.

## Run

```bash
# Smoke run: synthetic data, CPU, no download
docker run --rm --shm-size=1g kardiosense-research:4.0.0 smoke

# Full run on a GPU
mkdir -p data outputs
docker run --rm --gpus all --shm-size=4g \
    -v "$(pwd)/data:/data" -v "$(pwd)/outputs:/outputs" \
    kardiosense-research:4.0.0-cu121 pipeline --data /data --out /outputs --device cuda

# One ECG record (the folder with the record and the checkpoint is mounted read-only)
docker run --rm -v "$(pwd)/work:/work:ro" kardiosense-research:4.0.0 \
    predict /work/record.hea --weights /work/v31_backbone_r4_seed42.pt
```

- `/data` holds downloads, caches, NHANES files and scratch (plan for 160 GB). `/outputs` holds
  checkpoints, scores, tables and the structured contract.
- `--shm-size`: DataLoader workers pass batches through shared memory, and the Docker default of
  64 MB is too small for 8 workers.
- The container user is uid 10001. A bind-mounted host folder must be writable by it, for example
  `chmod 777 data outputs`, or run with `--user "$(id -u):$(id -g)"`.

**Windows and Git Bash:** Git Bash rewrites paths that look like Unix paths, which can silently
break the container side of a `-v` mount. If a mounted folder stays empty, prefix the command with
`MSYS_NO_PATHCONV=1`. PowerShell, cmd.exe, macOS and Linux shells are not affected.

## Kubernetes

The manifests are a kustomize base and two overlays:

| Path | What it does |
|---|---|
| `k8s/base` | namespace `kardiosense-research`; volume claims `kardiosense-data` (160 Gi) and `kardiosense-outputs` (10 Gi); ConfigMap `kardiosense-recipe` with `run4.json` and `lead_configurations_run4.json`; Job `kardiosense-pipeline` running `kardiosense pipeline` with that recipe |
| `k8s/overlays/smoke` | the same Job runs `kardiosense smoke`; requests 1 CPU and 1 Gi of memory, limit 2 Gi; 1 Gi volumes |
| `k8s/overlays/gpu` | the CUDA image, `nvidia.com/gpu: 1`, 8 CPUs and 24 Gi of memory (limit 32 Gi), a 250 Gi data volume, and a toleration for GPU node taints |

```bash
kubectl kustomize k8s/overlays/smoke          # print what would be applied
kubectl apply -k k8s/overlays/smoke
kubectl -n kardiosense-research logs -f job/kardiosense-pipeline
kubectl delete -k k8s/overlays/smoke          # before the full run: the Job and claims differ
kubectl apply -k k8s/overlays/gpu
```

Notes:

- The image name in the manifests is `kardiosense-research`. Push the image to a registry your
  cluster can pull from and point the overlay at it:
  `cd k8s/overlays/gpu && kustomize edit set image kardiosense-research=<registry>/kardiosense-research:4.0.0-cu121`.
  For a local kind cluster, `kind load docker-image kardiosense-research:4.0.0` works instead.
- The volume claims use the cluster's default storage class.
- The GPU node needs the NVIDIA device plugin.
- The Job resumes: a retried pod continues from what is on the volumes. Results stay on the
  `kardiosense-outputs` claim; copy them out with `kubectl cp` from a pod that mounts it.
- The base on its own runs the full pipeline on CPU, which is far too slow to train. Use it as the
  starting point for your own overlay.
