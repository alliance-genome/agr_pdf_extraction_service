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
      "GIT_SHA=${var.git_sha}",
    ]
    script = "${path.root}/provision_v2.sh"
  }
}
