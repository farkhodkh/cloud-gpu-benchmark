# ch22/lab22_7_iac_check.py
"""Лаба 22.7 (часть на Mac). Инфраструктура как код без облака: Helm-чарт NormaBIM (lint, template для CPU и GPU,
канарейка через values), Terraform (fmt, validate, plan модуля без провайдера, рендер cloud-init),
compose-надстройка для GPU. Ничего не создаётся в облаке: `terraform apply` и `helm install` НЕ выполняются.

  python ch22/lab22_7_iac_check.py      # ~1 мин; нужны helm и terraform (brew install helm hashicorp/tap/terraform)
"""
import os
import shutil
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BL, RUNS, sh

CHART = "helm/normabim"


def step(t: str) -> None:
    print(f"\n== {t} ==")


def render(*args: str) -> list[dict]:
    out = sh(f"helm template nb {CHART} " + " ".join(args), cwd=BL, show=False).stdout
    return [d for d in yaml.safe_load_all(out) if d]


def main() -> None:
    os.chdir(BL)
    for tool in ("helm", "terraform"):
        if not shutil.which(tool):
            sys.exit(f"нужен {tool}: brew install helm hashicorp/tap/terraform")

    step("1. Helm: версии и lint")
    sh("helm version --short; terraform version | head -1", cwd=BL)
    sh(f"helm lint {CHART} -f {CHART}/values-cpu.yaml && helm lint {CHART} -f {CHART}/values-gpu.yaml", cwd=BL, tail=8)

    step("2. helm template: что получится в кластере без GPU и с GPU")
    for name in ("values-cpu.yaml", "values-gpu.yaml"):
        docs = render(f"-f {CHART}/{name}")
        print(f"{name}: {len(docs)} объектов")
        for d in docs:
            extra = ""
            if d["kind"] == "Deployment":
                c = d["spec"]["template"]["spec"]["containers"][0]
                lim = c.get("resources", {}).get("limits", {})
                extra = f"replicas={d['spec']['replicas']} image={c['image']} gpu={lim.get('nvidia.com/gpu', 0)}"
            elif d["kind"] == "Job":
                extra = "hook=" + d["metadata"]["annotations"]["helm.sh/hook"]
            print(f"   {d['kind']:22} {d['metadata']['name']:28} {extra}")

    step("3. Канарейка и откат модели = изменение values (helm upgrade), а не пересборка")
    docs = render(f"-f {CHART}/values-gpu.yaml", "--set model.canaryVersion=2", "--set model.canaryWeight=0.1")
    cm = next(d for d in docs if d["kind"] == "ConfigMap")
    job = next(d for d in docs if d["kind"] == "Job")
    dep = next(d for d in docs if d["kind"] == "Deployment" and d["metadata"]["name"] == "nb-intent")
    print("  routing.json:", cm["data"]["routing.json"])
    print("  model-sync:", " ".join(job["spec"]["template"]["spec"]["containers"][0]["command"]))
    base = next(d for d in render(f"-f {CHART}/values-gpu.yaml") if d["kind"] == "Deployment" and d["metadata"]["name"] == "nb-intent")
    a1 = base["spec"]["template"]["metadata"]["annotations"]["checksum/routing"][:12]
    a2 = dep["spec"]["template"]["metadata"]["annotations"]["checksum/routing"][:12]
    print(f"  checksum/routing: {a1}… → {a2}… (другая сумма → поды сервиса перекатятся)")
    print("  в CI: helm upgrade --install … --set model.canaryVersion=2 --set model.canaryWeight=0.1 --atomic")
    print("  откат: helm rollback nb <ревизия>  или  --set model.stableVersion=1 --set model.canaryVersion=")

    step("4. Схема: kubeconform/kubectl недоступны без кластера — проверяем ключевые поля сами")
    gpu = render(f"-f {CHART}/values-gpu.yaml")
    tri = next(d for d in gpu if d["kind"] == "Deployment" and d["metadata"]["name"] == "nb-triton")["spec"]["template"]["spec"]
    print("  Triton GPU: nodeSelector", tri.get("nodeSelector"), "| tolerations", [t["key"] for t in tri["tolerations"]])
    print("  Triton args:", tri["containers"][0]["args"][:3])
    vl = next(d for d in gpu if d["kind"] == "Deployment" and d["metadata"]["name"] == "nb-vllm")["spec"]
    print("  vLLM: strategy", vl["strategy"]["type"], "| args", vl["template"]["spec"]["containers"][0]["args"][:3])
    rules = next(d for d in gpu if d["kind"] == "PrometheusRule")["spec"]["groups"]
    print("  PrometheusRule:", sum(len(g["rules"]) for g in rules), "правил из mlops/stack/prometheus/rules.yml")

    step("5. Terraform: формат, init без бэкенда, validate (провайдер скачивается, ресурсы НЕ создаются)")
    sh("terraform fmt -check -recursive && echo 'fmt: OK'", cwd=BL / "terraform")
    for d in ("modules/gpu_vm", "envs/nebius"):
        sh("terraform init -backend=false -input=false -no-color > /dev/null && terraform validate -no-color",
           cwd=BL / "terraform" / d, tail=3)
    sh("grep -A2 'provider \"registry' .terraform.lock.hcl | head -3; du -sh .terraform | cut -f1", cwd=BL / "terraform/envs/nebius")
    sh("rm -rf .terraform", cwd=BL / "terraform/envs/nebius", show=False)   # бинарник провайдера не нужен; lock-файл — в git

    step("6. Модуль без провайдера: terraform plan (только terraform_data) и рендер cloud-init")
    m = BL / "terraform/modules/gpu_vm"
    sh("terraform plan -no-color -input=false -var name=normabim-gpu-lab "
       "-var 'ssh_public_key=ssh-ed25519 AAAAC3NzaEXAMPLE student@mac' | grep -E 'will be created|Plan:'", cwd=m, tail=4)
    ci = sh("echo 'nonsensitive(local.cloud_init)' | terraform console -var name=normabim-gpu-lab "
            "-var 'ssh_public_key=ssh-ed25519 AAAAC3NzaEXAMPLE student@mac' -var idle_provider=nebius",
            cwd=m, show=False).stdout
    body = ci.split("<<EOT\n", 1)[1].rsplit("EOT", 1)[0]
    (RUNS / "cloud-init.rendered.yaml").write_text(body, encoding="utf-8")
    cfg = yaml.safe_load(body)
    print(f"  cloud-init: валидный YAML ({len(body.splitlines())} строк); пользователи {[u['name'] for u in cfg['users']]}; "
          f"файлов {len(cfg['write_files'])}; команд {len(cfg['runcmd'])}")
    print("  " + "\n  ".join(c for c in cfg["runcmd"] if "docker pull" in c))
    env = next(f for f in cfg["write_files"] if f["path"] == "/etc/idle-shutdown.env")["content"]
    print("  /etc/idle-shutdown.env:", env.strip().replace("\n", "; "))
    sh("rm -rf .terraform .terraform.lock.hcl", cwd=m, show=False)

    step("7. Compose для GPU-VM: синтаксис надстройки (запуск — на облачной VM, ch22/cloud/run_gpu_stack.sh)")
    sh("GRAFANA_ADMIN_PASSWORD=check-only docker compose -f mlops/stack/compose.yaml -f mlops/stack/compose.gpu.yaml "
       "--profile llm config --services | sort | tr '\\n' ' '; echo", cwd=BL)
    sh("bash -n ch22/cloud/run_gpu_stack.sh && echo 'run_gpu_stack.sh: синтаксис OK'", cwd=BL)
    sh("python cloud/cost_calc.py --lab 22.7 2>&1 | head -20", cwd=BL, check=False, tail=20)


if __name__ == "__main__":
    main()
