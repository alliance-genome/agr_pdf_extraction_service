packer {
  required_plugins {
    amazon = {
      version = ">= 1.3.0"
      source  = "github.com/hashicorp/amazon"
    }
  }
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "instance_type" {
  type    = string
  default = "g4dn.xlarge"
}

variable "subnet_id" {
  type        = string
  default     = ""
  description = "Optional subnet ID for the Packer builder instance."
}

variable "git_sha" {
  type    = string
  default = "dev"
}

variable "pdfium_release_tag" {
  type        = string
  default     = "chromium/6462"
  description = "Pinned bblanchon/pdfium-binaries release tag matching pdfium_6406 bindings."
}

variable "llama_cpp_tag" {
  type        = string
  default     = "b13101"
  description = "Pinned ggml-org/llama.cpp release tag for local Ministral-3-3B front-matter server."
}

variable "llama_bin_sha256" {
  type    = string
  default = "1825a63a286205a20daf900ee1024354d8df1e1dc1222454c352c68aacc196d9"
}

variable "llama_cudart_sha256" {
  type    = string
  default = "36907740ab07dc7826e72620d984c30b1b06a41f8d09ba53ce45b42332862d14"
}

variable "frontmatter_model_url" {
  type        = string
  default     = "https://huggingface.co/unsloth/Ministral-3-3B-Instruct-2512-GGUF/resolve/7564922f37fa5bbb62b87f09a55c12f1f91d7a6a/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf"
  description = "Immutable commit-pinned Apache-2.0 Ministral-3-3B-Instruct-2512 Q4_K_M GGUF download URL."
}

variable "frontmatter_model_sha256" {
  type    = string
  default = "fd46fc371ff0509bfa8657ac956b7de8534d7d9baaa4947975c0648c3aa397f4"
}

data "amazon-ami" "dlami_ubuntu_gpu" {
  filters = {
    name                = "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04) *"
    architecture        = "x86_64"
    root-device-type    = "ebs"
    virtualization-type = "hvm"
  }
  most_recent = true
  owners      = ["amazon"]
  region      = var.aws_region
}

source "amazon-ebs" "pdfx_v2" {
  ami_name                    = "pdfx-v2-docling-${var.git_sha}-{{timestamp}}"
  region                      = var.aws_region
  instance_type               = var.instance_type
  source_ami                  = data.amazon-ami.dlami_ubuntu_gpu.id
  subnet_id                   = var.subnet_id != "" ? var.subnet_id : null
  associate_public_ip_address = true
  ssh_username                = "ubuntu"
  imds_support                = "v2.0"

  aws_polling {
    delay_seconds = 30
    max_attempts  = 180
  }

  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = 80
    volume_type           = "gp3"
    iops                  = 3000
    throughput            = 250
    encrypted             = true
    delete_on_termination = true
  }

  run_tags = {
    Name        = "pdfx-v2-ami-builder-${var.git_sha}"
    Team        = "specialists"
    Project     = "pdfx"
    Environment = "dev"
    Owner       = "ctabone"
    Ticket      = "KANBAN-2286"
  }

  tags = {
    Name        = "pdfx-v2-docling-${var.git_sha}"
    Team        = "specialists"
    Project     = "pdfx"
    Environment = "prod"
    Owner       = "ctabone"
    Ticket      = "KANBAN-2286"
    GitSha      = var.git_sha
    Engine      = "docling-2.156+rust-v2"
  }
}

build {
  name    = "pdfx-v2"
  sources = ["source.amazon-ebs.pdfx_v2"]

  provisioner "shell" {
    inline = ["mkdir -p /tmp/pdfx-src/pdfx-rs"]
  }

  provisioner "file" {
    sources = [
      "${path.root}/../../../../pdfx-rs/Cargo.toml",
      "${path.root}/../../../../pdfx-rs/Cargo.lock",
      "${path.root}/../../../../pdfx-rs/rust-toolchain.toml",
      "${path.root}/../../../../pdfx-rs/crates",
    ]
    destination = "/tmp/pdfx-src/pdfx-rs/"
  }

  provisioner "file" {
    sources = [
      "${path.root}/../../../../worker-v2",
      "${path.root}/../../../../pdfx_observability.py",
      "${path.root}/../../../../app/services/abc_markdown_policy.py",
      "${path.root}/../../../../app/services/page_provenance.py",
      "${path.root}/../../ami/test-sample.pdf",
      "${path.root}/../../ami/test-scan.pdf",
      "${path.root}/../scripts",
      "${path.root}/../systemd",
    ]
    destination = "/tmp/pdfx-src/"
  }

  provisioner "shell" {
    environment_vars = [
      "PDFIUM_RELEASE_TAG=${var.pdfium_release_tag}",
      "LLAMA_CPP_TAG=${var.llama_cpp_tag}",
      "LLAMA_BIN_SHA256=${var.llama_bin_sha256}",
      "LLAMA_CUDART_SHA256=${var.llama_cudart_sha256}",
      "FRONTMATTER_MODEL_URL=${var.frontmatter_model_url}",
      "FRONTMATTER_MODEL_SHA256=${var.frontmatter_model_sha256}",
      "GIT_SHA=${var.git_sha}",
    ]
    script = "${path.root}/provision_v2.sh"
  }

  post-processor "manifest" {
    output     = "manifest.json"
    strip_path = true
  }
}
