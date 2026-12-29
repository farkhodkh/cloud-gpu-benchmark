variable "parent_id" {
  description = "ID проекта Nebius"
  type        = string
}

variable "subnet_id" {
  description = "ID подсети VPC"
  type        = string
}

variable "platform" {
  description = "GPU-платформа (resources.platform). Список и пресеты — docs.nebius.com/compute/virtual-machines/types"
  type        = string
}

variable "preset" {
  description = "Пресет платформы: число GPU, vCPU, RAM (resources.preset)"
  type        = string
}

variable "image_family" {
  description = "Семейство образа загрузочного диска с драйвером NVIDIA (из документации Nebius)"
  type        = string
}

variable "boot_disk_gb" {
  type    = number
  default = 200 # Triton (~30 ГБ на диске) + vLLM + веса Qwen3-8B
}

variable "ssh_public_key" {
  type = string
}

variable "preemptible" {
  description = "Прерываемая ВМ дешевле; для учебных лаб — да"
  type        = bool
  default     = true
}
