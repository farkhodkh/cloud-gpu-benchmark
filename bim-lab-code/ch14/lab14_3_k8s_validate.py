# ch14/lab14_3_k8s_validate.py
"""Лаба 14.3. Проверка манифестов Kubernetes без кластера: kustomize-сборка + структурные проверки.

`kubectl apply --dry-run=client` всё равно обращается к API-серверу за схемами, поэтому без кластера
не работает. Здесь — то, что можно проверить офлайн: сборка `kubectl kustomize`, обязательные поля,
связи между объектами (селекторы, порты, ConfigMap/Secret/PVC, цели HPA), правила GPU и проб.

  python ch14/lab14_3_k8s_validate.py
"""
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"
OUT = ROOT / "runs/ch14"
OUT.mkdir(parents=True, exist_ok=True)


def build() -> list[dict]:
    kubectl = shutil.which("kubectl")
    if kubectl:
        r = subprocess.run([kubectl, "kustomize", str(K8S)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"kustomize: {r.stderr}")
        (OUT / "k8s_rendered.yaml").write_text(r.stdout, encoding="utf-8")
        print(f"kubectl kustomize k8s/ → {len(r.stdout.splitlines())} строк (runs/ch14/k8s_rendered.yaml)")
        return [d for d in yaml.safe_load_all(r.stdout) if d]
    print("kubectl не найден — читаем файлы из kustomization.yaml без преобразований")
    kz = yaml.safe_load((K8S / "kustomization.yaml").read_text())
    return [d for f in kz["resources"] for d in yaml.safe_load_all((K8S / f).read_text()) if d]


def pod_spec(d: dict) -> dict:
    return d["spec"]["template"]["spec"]


def check(docs: list[dict]) -> list[str]:
    errs: list[str] = []
    by = {(d["kind"], d["metadata"]["name"]): d for d in docs}
    names = Counter((d["kind"], d["metadata"]["name"]) for d in docs)
    errs += [f"дубликат {k}" for k, n in names.items() if n > 1]
    for d in docs:
        if not {"apiVersion", "kind", "metadata"} <= d.keys() or "name" not in d["metadata"]:
            errs.append(f"нет обязательных полей: {d.get('kind')}")
        if d["kind"] != "Namespace" and d["metadata"].get("namespace") != "normabim":
            errs.append(f"{d['kind']}/{d['metadata']['name']}: namespace не normabim")
    deps = [d for d in docs if d["kind"] == "Deployment"]
    for d in deps:
        n = d["metadata"]["name"]
        sel = d["spec"]["selector"]["matchLabels"]
        labels = d["spec"]["template"]["metadata"]["labels"]
        if any(labels.get(k) != v for k, v in sel.items()):
            errs.append(f"Deployment/{n}: selector {sel} не совпадает с метками пода")
        ps = pod_spec(d)
        vols = {v["name"]: v for v in ps.get("volumes", [])}
        for c in ps["containers"]:
            res = c.get("resources", {})
            if "requests" not in res or "memory" not in res.get("limits", {}):
                errs.append(f"{n}/{c['name']}: нет requests или limits.memory")
            if "readinessProbe" not in c or "livenessProbe" not in c:
                errs.append(f"{n}/{c['name']}: нет readiness/liveness пробы")
            gpu_l = res.get("limits", {}).get("nvidia.com/gpu")
            gpu_r = res.get("requests", {}).get("nvidia.com/gpu")
            if gpu_r is not None and gpu_r != gpu_l:
                errs.append(f"{n}: для nvidia.com/gpu requests должен равняться limits")
            if gpu_l and not ps.get("tolerations"):
                errs.append(f"{n}: GPU-под без tolerations на taint GPU-узлов")
            if gpu_l and d["spec"].get("strategy", {}).get("type") != "Recreate":
                errs.append(f"{n}: GPU-деплой с RollingUpdate может зависнуть без свободной карты")
            if gpu_l and "startupProbe" not in c:
                errs.append(f"{n}: долгий старт LLM без startupProbe — liveness убьёт под при загрузке весов")
            for m in c.get("volumeMounts", []):
                if m["name"] not in vols:
                    errs.append(f"{n}: volumeMount {m['name']} без volume")
            for ef in c.get("envFrom", []):
                for kind, key in (("ConfigMap", "configMapRef"), ("Secret", "secretRef")):
                    if key in ef and (kind, ef[key]["name"]) not in by and not ef[key].get("optional"):
                        errs.append(f"{n}: {kind} {ef[key]['name']} не найден")
            for e in c.get("env", []):
                ref = e.get("valueFrom", {})
                for kind, key in (("ConfigMap", "configMapKeyRef"), ("Secret", "secretKeyRef")):
                    if key in ref:
                        obj = by.get((kind, ref[key]["name"]))
                        data = (obj or {}).get("data", {}) | (obj or {}).get("stringData", {})
                        if ref[key]["key"] not in data:
                            errs.append(f"{n}: {kind} {ref[key]['name']} без ключа {ref[key]['key']}")
            for p in [c.get(x, {}).get("httpGet", {}) for x in ("readinessProbe", "livenessProbe", "startupProbe")]:
                if p and p.get("port") not in [pp.get("name") for pp in c.get("ports", [])] + \
                        [pp["containerPort"] for pp in c.get("ports", [])]:
                    errs.append(f"{n}: проба на неизвестный порт {p.get('port')}")
        for v in vols.values():
            if "persistentVolumeClaim" in v and ("PersistentVolumeClaim", v["persistentVolumeClaim"]["claimName"]) not in by:
                errs.append(f"{n}: PVC {v['persistentVolumeClaim']['claimName']} не найден")
    for s in (d for d in docs if d["kind"] == "Service"):
        targets = [d for d in deps if all(d["spec"]["template"]["metadata"]["labels"].get(k) == v
                                          for k, v in s["spec"]["selector"].items())]
        if not targets:
            errs.append(f"Service/{s['metadata']['name']}: селектор не выбирает ни одного Deployment")
        for p in s["spec"]["ports"]:
            ports = [pp.get("name") for t in targets for c in pod_spec(t)["containers"] for pp in c.get("ports", [])]
            if targets and p["targetPort"] not in ports:
                errs.append(f"Service/{s['metadata']['name']}: targetPort {p['targetPort']} не найден в подах")
    for h in (d for d in docs if d["kind"] == "HorizontalPodAutoscaler"):
        t = h["spec"]["scaleTargetRef"]
        if (t["kind"], t["name"]) not in by:
            errs.append(f"HPA/{h['metadata']['name']}: цель {t['kind']}/{t['name']} не найдена")
    for cm in (d for d in docs if d["kind"] == "ConfigMap"):
        bad = [k for k in cm.get("data", {}) if any(w in k.upper() for w in ("TOKEN", "KEY", "PASSWORD", "SECRET"))]
        if bad:
            errs.append(f"ConfigMap/{cm['metadata']['name']}: похоже на секреты в ConfigMap: {bad}")
    return errs


def main() -> None:
    docs = build()
    print("объекты:", dict(Counter(d["kind"] for d in docs)))
    gpu = [(d["metadata"]["name"], c["resources"]["limits"]["nvidia.com/gpu"]) for d in docs if d["kind"] == "Deployment"
           for c in pod_spec(d)["containers"] if "nvidia.com/gpu" in c.get("resources", {}).get("limits", {})]
    print("GPU-контейнеры:", gpu)
    imgs = sorted({c["image"] for d in docs if d["kind"] == "Deployment" for c in pod_spec(d)["containers"]})
    print("образы после kustomize:", imgs)
    errs = check(docs)
    print(f"\nструктурных проверок: ошибок {len(errs)}")
    for e in errs:
        print("  -", e)

    # тот же валидатор ловит типичные ошибки: портим копию манифестов
    import copy
    broken = copy.deepcopy(docs)
    for d in broken:
        if d["kind"] == "Deployment" and d["metadata"]["name"] == "vllm":
            d["spec"]["strategy"] = {"type": "RollingUpdate"}
            c = pod_spec(d)["containers"][0]
            c["resources"]["requests"]["nvidia.com/gpu"] = "2"
            del c["startupProbe"]
        if d["kind"] == "Service" and d["metadata"]["name"] == "design":
            d["spec"]["selector"] = {"app": "desing"}
        if d["kind"] == "HorizontalPodAutoscaler" and d["metadata"]["name"] == "design":
            d["spec"]["scaleTargetRef"]["name"] = "designer"
        if d["kind"] == "ConfigMap":
            d["data"]["OPENAI_API_KEY"] = "sk-..."
    print("\nиспорченные манифесты:")
    for e in check(broken):
        print("  -", e)

    for f in sorted((K8S / "optional").glob("*.yaml")):
        kinds = [d.get("kind", "значения Helm") for d in yaml.safe_load_all(f.read_text()) if d]
        print(f"optional/{f.name}: YAML разобран, {kinds}")
    kubectl = shutil.which("kubectl")
    if kubectl:
        # -s на заведомо пустой порт: без контекста kubectl иначе стучится в localhost:8080 (там может быть что угодно)
        r = subprocess.run([kubectl, "apply", "--dry-run=client", "-s", "http://127.0.0.1:9", "-f",
                            str(OUT / "k8s_rendered.yaml")],
                           capture_output=True, text=True, timeout=60)
        text = r.stdout + r.stderr
        why = "нужен API-сервер кластера (connection refused): офлайн не проверяется" if "refused" in text else text[-150:]
        print(f"\nkubectl apply --dry-run=client: код {r.returncode}; {why}")


if __name__ == "__main__":
    main()
