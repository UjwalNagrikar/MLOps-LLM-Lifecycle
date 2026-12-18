variable "role_name" {
  type        = string
  description = "IAM role name for the KServe model-reader workload."
}

variable "oidc_provider_arn" {
  type        = string
  description = "EKS IAM OIDC provider ARN."
}

variable "oidc_provider_url" {
  type        = string
  description = "EKS IAM OIDC provider URL without the https:// prefix."
}

variable "model_bucket_arn" {
  type        = string
  description = "S3 bucket ARN containing immutable approved model artifacts."
}

variable "namespace" {
  type        = string
  description = "Kubernetes namespace bound to this role."
}

variable "service_account" {
  type        = string
  description = "Kubernetes service account bound to this role."
}

variable "tags" {
  type        = map(string)
  description = "Resource tags."
  default     = {}
}

resource "aws_iam_role" "this" {
  name = var.role_name
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Principal = {
        Federated = var.oidc_provider_arn
      }
      Action = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "${var.oidc_provider_url}:aud" = "sts.amazonaws.com"
          "${var.oidc_provider_url}:sub" = "system:serviceaccount:${var.namespace}:${var.service_account}"
        }
      }
    }]
  })
  tags = var.tags
}

resource "aws_iam_policy" "this" {
  name = "${var.role_name}-s3-read"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:ListBucket"]
        Resource = var.model_bucket_arn
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject"]
        Resource = "${var.model_bucket_arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["kms:Decrypt"]
        Resource = "*"
        Condition = {
          StringEquals = {
            "kms:EncryptionContext:aws:s3:arn" = var.model_bucket_arn
          }
        }
      }
    ]
  })
  tags = var.tags
}

resource "aws_iam_role_policy_attachment" "this" {
  role       = aws_iam_role.this.name
  policy_arn = aws_iam_policy.this.arn
}

output "role_arn" {
  value = aws_iam_role.this.arn
}
