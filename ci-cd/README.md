# CI/CD

GitHub Actions runs Ruff and focused unit tests for pushes to `main` and pull requests. A tag build publishes the training/orchestration image from the root `Dockerfile` and a smaller gateway-only image from `serving/Dockerfile` to GHCR. Configure package visibility and replace example image references in Kubernetes assets with the matching published image tag. Production promotion and Argo CD sync are intentionally separate approval steps; CI does not fabricate metrics or deploy an unapproved model.
