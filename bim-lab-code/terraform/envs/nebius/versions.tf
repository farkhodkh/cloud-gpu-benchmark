terraform {
  required_version = ">= 1.9"
  required_providers {
    nebius = {
      source  = "nebius/nebius" # провайдер от Nebius (registry.terraform.io/providers/nebius/nebius)
      version = "~> 0.6"        # закрепить мажор/минор; точные хеши — в .terraform.lock.hcl (коммитится в git)
    }
  }
}

# Аутентификация — сервисный аккаунт через переменные окружения (так в документации провайдера).
# В CI — секреты окружения GitHub; ключи никогда не в *.tf / *.tfvars.
provider "nebius" {
  service_account = {
    account_id_env       = "SA_ID"
    public_key_id_env    = "AUTHKEY_PUBLIC_ID"
    private_key_file_env = "AUTHKEY_PRIVATE_PATH"
  }
}
