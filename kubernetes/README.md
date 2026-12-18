# Kubernetes deployment notes

Install KServe and its selected networking/serverless prerequisites separately. Update the model artifact ConfigMap value in `serving/kustomization.yaml` to the immutable approved S3 path, and replace the model-reader role ARN in `model-reader-serviceaccount.yaml`, then apply the Kustomize directory. The example uses one GPU and a pinned vLLM image; validate the KServe Runtime schema and GPU compatibility against the chosen cluster release before rollout.

The vLLM runtime needs AWS S3 access via workload identity/IRSA and model files in a format vLLM can load. Do not use a public bucket. Configure serving authentication at ingress; the example service is internal only.
