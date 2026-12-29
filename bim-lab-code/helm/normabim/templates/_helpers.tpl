{{- define "normabim.fullname" -}}{{ .Release.Name }}{{- end -}}
{{- define "normabim.labels" -}}
app.kubernetes.io/part-of: normabim
app.kubernetes.io/managed-by: {{ .Release.Service }}
app.kubernetes.io/instance: {{ .Release.Name }}
helm.sh/chart: {{ .Chart.Name }}-{{ .Chart.Version }}
{{- end -}}
{{- define "normabim.image" -}}{{ .Values.image.repository }}:{{ .Values.image.tag | default .Chart.AppVersion }}{{- end -}}
{{- define "normabim.routing" -}}
{"stable": {{ .Values.model.stableVersion | quote }}, "canary": {{ if .Values.model.canaryVersion }}{{ .Values.model.canaryVersion | quote }}{{ else }}null{{ end }}, "canary_weight": {{ .Values.model.canaryWeight }}}
{{- end -}}
