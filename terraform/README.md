# Terraform

Run Terraform from this directory after configuring AWS credentials with a dedicated role/profile. Review `terraform plan` before every apply. The configuration creates a VPC with NAT, EKS, one CPU node group, separate private versioned/encrypted S3 buckets for DVC and models, a read-only model-reader IRSA role, and a DVC writer role restricted to the DVC bucket. NAT gateways and EKS workers incur ongoing cost. GPU groups are disabled by default; explicitly configure `gpu_node_groups` when ready and confirm regional GPU quota and availability.

The cluster endpoint is publicly reachable by default but remains IAM-authenticated; restrict it further for your environment. Use remote encrypted Terraform state with locking before team use. Attach narrowly scoped S3 access to workload IAM roles via IRSA. Do not put AWS credentials in Terraform variables or state.
