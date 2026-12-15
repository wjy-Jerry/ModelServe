#!/usr/bin/env bash
# Disposable Redis/PostgreSQL for the kind experiments. Secrets stay in the cluster.
set -euo pipefail
namespace=${NAMESPACE:-modelserve-gpu}
postgres=${POSTGRES_IMAGE:-postgres:16.11-alpine}
redis=${REDIS_IMAGE:-public.ecr.aws/docker/library/redis:7.4.5-alpine}
[[ $(kubectl config current-context) == kind-* ]]
kubectl create namespace "$namespace" --dry-run=client -o yaml | kubectl apply -f - >/dev/null
if ! kubectl -n "$namespace" get secret modelserve-state >/dev/null 2>&1; then
  password=$(python3 -c 'import secrets; print(secrets.token_hex(20))')
  kubectl -n "$namespace" create secret generic modelserve-db-password --from-literal=password="$password" >/dev/null
  kubectl -n "$namespace" create secret generic modelserve-state \
      --from-literal=MODELSERVE_POSTGRES_URL="postgresql://modelserve:$password@modelserve-postgres:5432/modelserve" \
      --from-literal=MODELSERVE_REDIS_URL="redis://modelserve-redis:6379/0" \
      --from-literal=MODELSERVE_NAMESPACE="$namespace" >/dev/null
fi
kubectl -n "$namespace" apply -f - <<EOF
apiVersion: v1
kind: Service
metadata:
  name: modelserve-postgres
spec:
  selector:
    app: modelserve-postgres
  ports:
  - port: 5432
---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: modelserve-postgres
spec:
  serviceName: modelserve-postgres
  replicas: 1
  selector:
    matchLabels:
      app: modelserve-postgres
  template:
    metadata:
      labels:
        app: modelserve-postgres
    spec:
      automountServiceAccountToken: false
      containers:
      - name: postgres
        image: $postgres
        ports:
        - containerPort: 5432
        env:
        - name: POSTGRES_USER
          value: modelserve
        - name: POSTGRES_DB
          value: modelserve
        - name: POSTGRES_PASSWORD
          valueFrom:
            secretKeyRef:
              name: modelserve-db-password
              key: password
        - name: PGDATA
          value: /pgdata/pgdata
        readinessProbe:
          exec:
            command: ["pg_isready", "-U", "modelserve", "-d", "modelserve"]
        volumeMounts:
        - name: data
          mountPath: /pgdata
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      resources:
        requests:
          storage: 1Gi
---
apiVersion: v1
kind: Service
metadata:
  name: modelserve-redis
spec:
  selector:
    app: modelserve-redis
  ports:
  - port: 6379
---
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: modelserve-redis
spec:
  serviceName: modelserve-redis
  replicas: 1
  selector:
    matchLabels:
      app: modelserve-redis
  template:
    metadata:
      labels:
        app: modelserve-redis
    spec:
      automountServiceAccountToken: false
      containers:
      - name: redis
        image: $redis
        args: ["redis-server","--appendonly","yes"]
        ports:
        - containerPort: 6379
        readinessProbe:
          exec:
            command: ["redis-cli", "ping"]
        volumeMounts:
        - name: data
          mountPath: /data
  volumeClaimTemplates:
  - metadata:
      name: data
    spec:
      accessModes: ["ReadWriteOnce"]
      resources:
        requests:
          storage: 128Mi
EOF
kubectl -n "$namespace" rollout status sts/modelserve-redis --timeout=180s
kubectl -n "$namespace" rollout status sts/modelserve-postgres --timeout=180s
