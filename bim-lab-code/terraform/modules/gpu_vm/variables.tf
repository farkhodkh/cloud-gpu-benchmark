variable "name" {
  description = "Имя инстанса (метки и hostname)"
  type        = string
}

variable "ssh_user" {
  description = "Пользователь, которого создаёт cloud-init"
  type        = string
  default     = "lab"
}

variable "ssh_public_key" {
  description = "Публичный SSH-ключ (содержимое ~/.ssh/id_ed25519_gpu.pub). Приватный ключ никогда не передаётся"
  type        = string
  validation {
    condition     = can(regex("^ssh-(ed25519|rsa) ", var.ssh_public_key))
    error_message = "Ожидается публичный ключ OpenSSH (ssh-ed25519 …)."
  }
}

variable "images" {
  description = "Docker-образы, которые скачать заранее (закреплённые теги)"
  type        = list(string)
  default = [
    "nvcr.io/nvidia/tritonserver:26.11-py3",
    "vllm/vllm-openai:v0.35.0",
    "nvcr.io/nvidia/k8s/dcgm-exporter:4.5.2-4.8.1-ubuntu22.04",
  ]
}

variable "idle_shutdown_minutes" {
  description = "Выключить инстанс, если GPU простаивает столько минут (защита бюджета, гл. 00)"
  type        = number
  default     = 30
}

variable "labels" {
  description = "Метки ресурса: проект, владелец, лаба — для учёта затрат"
  type        = map(string)
  default     = {}
}

variable "idle_provider" {
  description = "Действие idle_shutdown.sh: nebius | runpod | vastai | lambda | command | none"
  type        = string
  default     = "none"
  validation {
    condition     = contains(["nebius", "runpod", "vastai", "lambda", "command", "none"], var.idle_provider)
    error_message = "Неизвестный провайдер для idle_shutdown.sh."
  }
}

variable "idle_dry_run" {
  description = "true — скрипт только пишет в журнал, что остановил бы инстанс"
  type        = bool
  default     = true
}
