#!/usr/bin/env bash
# Build and deploy DocChat Cloud from your own machine (no GitHub Actions).
# Use this if your Azure tenant does not let you create app registrations,
# or for quick manual deployments.
#
# Prerequisites: Azure CLI (az login done), Docker running, bash, openssl.
# Usage:
#   ./infra/deploy-local.sh
#   Optional: RESOURCE_GROUP=rg-docchat LOCATION=uksouth API_KEY=... ANTHROPIC_API_KEY=...
#             INSTALL_LOCAL_EMBEDDINGS=true (if you deploy without Azure OpenAI)

set -euo pipefail

RESOURCE_GROUP="${RESOURCE_GROUP:-rg-docchat}"
LOCATION="${LOCATION:-uksouth}"
API_KEY="${API_KEY:-$(openssl rand -hex 24)}"
ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-}"
INSTALL_LOCAL_EMBEDDINGS="${INSTALL_LOCAL_EMBEDDINGS:-false}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
TAG="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || date +%s)"

deploy() {  # $1 = image, $2 = port
  az deployment group create \
    --resource-group "$RESOURCE_GROUP" \
    --name "docchat-local-$(date +%s)" \
    --template-file "$SCRIPT_DIR/main.bicep" \
    --parameters "@$SCRIPT_DIR/main.parameters.json" \
    --parameters location="$LOCATION" containerImage="$1" targetPort="$2" \
                 apiKey="$API_KEY" anthropicApiKey="$ANTHROPIC_API_KEY" \
    --query properties.outputs -o json
}

for ns in Microsoft.App Microsoft.ContainerRegistry Microsoft.OperationalInsights \
          Microsoft.Storage Microsoft.CognitiveServices Microsoft.ManagedIdentity; do
  az provider register --namespace "$ns" --wait >/dev/null
done
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" >/dev/null

ACR_NAME="$(az acr list -g "$RESOURCE_GROUP" --query '[0].name' -o tsv)"
if [ -z "$ACR_NAME" ]; then
  echo "==> First run: creating infrastructure with a placeholder image"
  ACR_NAME="$(deploy mcr.microsoft.com/k8se/quickstart:latest 80 \
    | python3 -c 'import json,sys;print(json.load(sys.stdin)["acrName"]["value"])')"
fi

IMAGE="${ACR_NAME}.azurecr.io/docchat-api:${TAG}"
echo "==> Building $IMAGE"
az acr login --name "$ACR_NAME"
docker build --platform linux/amd64 \
  --build-arg INSTALL_LOCAL_EMBEDDINGS="$INSTALL_LOCAL_EMBEDDINGS" -t "$IMAGE" "$REPO_DIR"
docker push "$IMAGE"

echo "==> Deploying"
URL="$(deploy "$IMAGE" 8000 | python3 -c 'import json,sys;print(json.load(sys.stdin)["appUrl"]["value"])')"

cat <<EOF

Deployed: $URL
API docs: $URL/docs
API key:  $API_KEY   (send as the X-API-Key header; keep it private)
EOF
