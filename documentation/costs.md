# Resource and cost considerations

- **Local CPU**: suitable for tests and small preprocessing; Qwen2.5-1.5B training and generation can require substantial RAM and may be impractically slow.
- **GPU training/serving**: budget for GPU instance hours, attached storage, image pulls, and model artifact transfer. QLoRA reduces training memory but merged deployment still requires the full model footprint plus runtime/KV cache.
- **AWS baseline**: EKS control plane, EC2 workers, NAT gateway/data processing, EBS, S3 requests/storage, CloudWatch, load balancers, and inter-AZ transfer all incur charges. The example uses one NAT gateway for development simplicity.
- **Operational sizing**: measure model load time, peak concurrent tokens, context length, and KV cache on the selected GPU. Start with one replica and conservative request limits; tune autoscaling only after load tests.
- **Cost controls**: keep GPU node groups disabled when idle, add budgets/alerts, set S3 lifecycle policies for non-production artifacts, and stop local Compose services when unused.

No cost estimate is included because pricing depends on region, instance availability, utilization, and storage lifecycle.
