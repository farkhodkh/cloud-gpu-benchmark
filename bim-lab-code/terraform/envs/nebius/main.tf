# GPU-ВМ NormaBIM в Nebius AI Cloud (НЕ ПРИМЕНЯЛОСЬ). Схема ресурса — по документации провайдера nebius/nebius
# (resource nebius_compute_v1_instance): resources, boot_disk.managed_disk, network_interfaces, cloud_init_user_data.
module "vm" {
  source         = "../../modules/gpu_vm"
  name           = "normabim-gpu-lab"
  ssh_public_key = var.ssh_public_key
  idle_provider  = "nebius"
  labels         = { owner = "student" }
}

resource "nebius_compute_v1_instance" "gpu" {
  parent_id = var.parent_id
  name      = "normabim-gpu-lab"
  labels    = module.vm.labels

  resources = {
    platform = var.platform
    preset   = var.preset
  }

  boot_disk = {
    attach_mode = "READ_WRITE"
    managed_disk = {
      name = "normabim-gpu-lab-boot"
      spec = {
        type           = "NETWORK_SSD"
        size_gibibytes = var.boot_disk_gb
        source_image_family = {
          image_family = var.image_family
        }
      }
    }
  }

  network_interfaces = [
    {
      name              = "eth0"
      subnet_id         = var.subnet_id
      ip_address        = {}
      public_ip_address = {} # нужен для SSH с Mac; порты сервисов наружу не открываем — только ssh -L
    }
  ]

  preemptible = var.preemptible ? { on_preemption = "STOP" } : null

  cloud_init_user_data = module.vm.cloud_init
}

output "instance_id" {
  value = nebius_compute_v1_instance.gpu.id
}
