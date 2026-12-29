# Terraform для облачного GPU-стенда NormaBIM (гл. 22, лаба 22.7)

НЕ ПРИМЕНЯЛОСЬ в курсе: `terraform apply` создаёт платные ресурсы. В лабе выполняются только
`terraform fmt -check`, `terraform init -backend=false` и `terraform validate`.

    modules/gpu_vm/   провайдер-независимая часть: cloud-init (пользователь, SSH, Docker-образы, idle-shutdown), метки
    envs/nebius/      пример корня для Nebius AI Cloud (официальный провайдер nebius/nebius)

Секреты (ключ сервисного аккаунта, токены) — только через переменные окружения провайдера, не в *.tfvars в git.
