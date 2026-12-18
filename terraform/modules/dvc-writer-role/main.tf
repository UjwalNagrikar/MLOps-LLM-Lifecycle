variable "role_name" {
  type        = string
  description = "IAM role name for the Kubeflow DVC workload."
}

variable "oidc_provider_arn" {
  type        = string
  description = "EKS IAM OIDC provider ARN."
}

variable "oidc_provider_url" {
  type        = string
  description = "EKS IAM OIDC provider URL without the https:// prefix."
}

variable "bucket_arn" {
  type        = string
  description = "DVC S3 bucket ARN."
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
  name = "${var.role_name}-dvc-s3-access"
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:ListBucket"]
        Resource = var.bucket_arn
      },
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:AbortMultipartUpload"
        ]
        Resource = "${var.bucket_arn}/*"
      },
      {
        Effect = "Allow"
        Action = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey"]
        Resource = "*"
        Condition = {
          StringEquals = {
            "kms:EncryptionContext:aws:s3:arn" = var.bucket_arn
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
