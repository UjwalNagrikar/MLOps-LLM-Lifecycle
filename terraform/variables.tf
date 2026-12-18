variable "aws_region" {
  description = "AWS region for EKS and storage."
  type        = string
  default     = "us-west-2"
}

variable "name" {
  description = "Short lowercase environment identifier used in resource names."
  type        = string
  default     = "mlops-dev"
}

variable "kubernetes_version" {
  description = "EKS Kubernetes version."
  type        = string
  default     = "1.34"
}

variable "cpu_instance_types" {
  description = "CPU worker types; adjust for expected development workload."
  type        = list(string)
  default     = ["m7i.large"]
}

variable "gpu_node_groups" {
  description = "Optional GPU node group settings; empty by default to avoid GPU charges."
  type = map(object({
    instance_types = list(string)
    min_size       = number
    max_size       = number
    desired_size   = number
    ami_type       = optional(string, "AL2023_x86_64_NVIDIA")
    labels         = optional(map(string), { accelerator = "nvidia" })
  }))
  default = {}
}

variable "tags" {
  description = "Tags applied to created AWS resources."
  type        = map(string)
  default     = { Project = "enterprise-mlops", ManagedBy = "terraform" }
}
