module "network" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "5.21.0"

  name = var.name
  cidr = "10.40.0.0/16"
  azs  = slice(data.aws_availability_zones.available.names, 0, 3)
  private_subnets = ["10.40.1.0/24", "10.40.2.0/24", "10.40.3.0/24"]
  public_subnets  = ["10.40.101.0/24", "10.40.102.0/24", "10.40.103.0/24"]

  enable_nat_gateway   = true
  single_nat_gateway   = true
  enable_dns_hostnames = true
  enable_dns_support   = true
  public_subnet_tags   = { "kubernetes.io/role/elb" = "1" }
  private_subnet_tags  = { "kubernetes.io/role/internal-elb" = "1" }
  tags                 = var.tags
}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "20.37.1"

  cluster_name                   = var.name
  cluster_version                = var.kubernetes_version
  cluster_endpoint_public_access = true
  cluster_endpoint_private_access = true
  enable_irsa                    = true

  vpc_id     = module.network.vpc_id
  subnet_ids = module.network.private_subnets

  eks_managed_node_groups = merge(
    {
      cpu = {
        name           = "cpu"
        instance_types = var.cpu_instance_types
        min_size       = 1
        max_size       = 3
        desired_size   = 1
        ami_type       = "AL2023_x86_64_STANDARD"
        labels         = {}
      }
    },
    var.gpu_node_groups
  )

  tags = var.tags
}

module "dvc_storage" {
  source      = "./modules/storage"
  bucket_name = "${var.name}-dvc-${data.aws_caller_identity.current.account_id}"
  tags        = var.tags
}

module "model_storage" {
  source      = "./modules/storage"
  bucket_name = "${var.name}-models-${data.aws_caller_identity.current.account_id}"
  tags        = var.tags
}

module "model_reader_role" {
  source            = "./modules/model-reader-role"
  role_name         = "${var.name}-model-reader"
  oidc_provider_arn = module.eks.oidc_provider_arn
  oidc_provider_url = module.eks.oidc_provider
  model_bucket_arn  = module.model_storage.bucket_arn
  namespace         = "ml-serving"
  service_account   = "qwen-model-reader"
  tags              = var.tags
}

module "dvc_writer_role" {
  source            = "./modules/dvc-writer-role"
  role_name         = "${var.name}-dvc-writer"
  oidc_provider_arn = module.eks.oidc_provider_arn
  oidc_provider_url = module.eks.oidc_provider
  bucket_arn        = module.dvc_storage.bucket_arn
  namespace         = "kubeflow"
  service_account   = "pipeline-runner"
  tags              = var.tags
}

data "aws_caller_identity" "current" {}
