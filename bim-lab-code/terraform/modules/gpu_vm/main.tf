# Провайдер-независимая часть GPU-инстанса: всё, что одинаково у Nebius, Lambda, Runpod, Vast.ai.
# Модуль не создаёт облачных ресурсов — он готовит cloud-init и метки для корня конкретного провайдера.
locals {
  labels = merge({ project = "normabim", course_chapter = "22", managed_by = "terraform" }, var.labels)
  cloud_init = templatefile("${path.module}/cloud-init.yaml.tftpl", {
    hostname              = var.name
    ssh_user              = var.ssh_user
    ssh_public_key        = var.ssh_public_key
    images                = var.images
    idle_shutdown_minutes = var.idle_shutdown_minutes
    idle_provider         = var.idle_provider
    idle_dry_run          = var.idle_dry_run
    # скрипт и юнит — те же файлы, что в cloud/ (одна правда); в cloud-init — base64, чтобы не ломать YAML
    idle_script_b64 = filebase64("${path.module}/../../../cloud/idle_shutdown.sh")
    idle_unit_b64   = filebase64("${path.module}/../../../cloud/idle-shutdown.service")
  })
}

# terraform_data — встроенный ресурс без провайдера: фиксирует хеш cloud-init в состоянии,
# чтобы `terraform plan` показал, что настройка ВМ изменилась.
resource "terraform_data" "cloud_init_hash" {
  input = sha256(local.cloud_init)
}
