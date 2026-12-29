output "cloud_init" {
  description = "user-data для ВМ (cloud-init)"
  value       = local.cloud_init
  sensitive   = true # содержит ключ пользователя и настройки; не печатать в логах CI
}

output "labels" {
  value = local.labels
}

output "cloud_init_sha256" {
  value = terraform_data.cloud_init_hash.output
}
