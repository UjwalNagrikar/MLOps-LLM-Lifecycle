output "cluster_name" {
  value       = module.eks.cluster_name
  description = "EKS cluster name."
}

output "cluster_endpoint" {
  value       = module.eks.cluster_endpoint
  description = "EKS API endpoint."
}

output "dvc_bucket_name" {
  value       = module.dvc_storage.bucket_name
  description = "Private S3 bucket for DVC objects."
}

output "model_bucket_name" {
  value       = module.model_storage.bucket_name
  description = "Private S3 bucket for immutable model packages."
}

output "model_reader_role_arn" {
  value       = module.model_reader_role.role_arn
  description = "IRSA role ARN for the KServe model-reader ServiceAccount."
}

output "dvc_writer_role_arn" {
  value       = module.dvc_writer_role.role_arn
  description = "IRSA role ARN for the Kubeflow pipeline-runner ServiceAccount."
}
