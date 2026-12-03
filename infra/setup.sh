#!/usr/bin/env bash
# One-time bootstrap for DocChat Cloud on Azure.
#
#   1. Creates the resource group
#   2. Deploys the infrastructure with a placeholder image (creates ACR etc.)
#   3. Creates an Entra ID app with a GitHub OIDC federated credential, so
#      GitHub Actions can deploy WITHOUT any stored Azure password
#   4. Grants it Contributor on the resource group and AcrPush on the registry
#   5. Prints the GitHub secrets and variables to add
#
# Prerequisites: Azure CLI (az login done), a GitHub repo, bash, openssl.
# Usage:
#   GITHUB_REPO=gbuabeng/rag-doc-assistant ./infra/setup.sh
#   Optional: RESOURCE_GROUP=rg-docchat LOCATION=uksouth BRANCH=main

set -euo pipefail

: "${GITHUB_REPO:?Set GITHUB_REPO, e.g. gbuabeng/rag-doc-assistant}"
RESOURCE_GROUP="${RESOURCE_GROUP:-rg-docchat}"
LOCATION="${LOCATION:-uksouth}"
BRANCH="${BRANCH:-main}"
APP_NAME="${APP_NAME:-docchat-github-deployer}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
TENANT_ID="$(az account show --query tenantId -o tsv)"
echo "Subscription: $SUBSCRIPTION_ID"

echo "==> Registering resource providers (first run can take a few minutes)"
for ns in Microsoft.App Microsoft.ContainerRegistry Microsoft.OperationalInsights \
          Microsoft.Storage Microsoft.CognitiveServices Microsoft.ManagedIdentity; do
  az provider register --namespace "$ns" --wait >/dev/null
done

echo "==> Creating resource group $RESOURCE_GROUP in $LOCATION"
az group create --name "$RESOURCE_GROUP" --location "$LOCATION" >/dev/null

API_KEY="$(openssl rand -hex 24)"

echo "==> Deploying infrastructure (placeholder image)"
OUTPUTS="$(az deployment group create \
  --resource-group "$RESOURCE_GROUP" \
  --name docchat-bootstrap \
  --template-file "$SCRIPT_DIR/main.bicep" \
  --parameters "@$SCRIPT_DIR/main.parameters.json" \
  --parameters location="$LOCATION" apiKey="$API_KEY" \
  --query properties.outputs -o json)"

ACR_NAME="$(echo "$OUTPUTS" | python3 -c 'import json,sys;print(json.load(sys.stdin)["acrName"]["value"])')"
APP_URL="$(echo "$OUTPUTS" | python3 -c 'import json,sys;print(json.load(sys.stdin)["appUrl"]["value"])')"

echo "==> Creating Entra ID app + federated credential for GitHub Actions"
CLIENT_ID="$(az ad app create --display-name "$APP_NAME" --query appId -o tsv)"
az ad sp create --id "$CLIENT_ID" >/dev/null 2>&1 || true
az ad app federated-credential create --id "$CLIENT_ID" --parameters "{
  \"name\": \"github-${BRANCH}\",
  \"issuer\": \"https://token.actions.githubusercontent.com\",
  \"subject\": \"repo:${GITHUB_REPO}:ref:refs/heads/${BRANCH}\",
  \"audiences\": [\"api://AzureADTokenExchange\"]
}" >/dev/null

RG_ID="$(az group show --name "$RESOURCE_GROUP" --query id -o tsv)"
ACR_ID="$(az acr show --name "$ACR_NAME" --query id -o tsv)"
# Contributor to deploy resources; User Access Administrator lets the Bicep
# template create its role assignments; AcrPush to push images.
az role assignment create --assignee "$CLIENT_ID" --role Contributor --scope "$RG_ID" >/dev/null
az role assignment create --assignee "$CLIENT_ID" --role "User Access Administrator" --scope "$RG_ID" >/dev/null
az role assignment create --assignee "$CLIENT_ID" --role AcrPush --scope "$ACR_ID" >/dev/null

cat <<EOF

==================================================================
 Bootstrap complete. Placeholder app: $APP_URL

 Add these in GitHub → Settings → Secrets and variables → Actions

 Secrets:
   AZURE_CLIENT_ID        $CLIENT_ID
   AZURE_TENANT_ID        $TENANT_ID
   AZURE_SUBSCRIPTION_ID  $SUBSCRIPTION_ID
   DOCCHAT_API_KEY        $API_KEY
   (optional) ANTHROPIC_API_KEY

 Variables:
   AZURE_RESOURCE_GROUP   $RESOURCE_GROUP
   AZURE_LOCATION         $LOCATION
   ACR_NAME               $ACR_NAME

 Then push to $BRANCH (or run the workflow manually) to build and deploy.
 Keep DOCCHAT_API_KEY private: clients send it in the X-API-Key header.
==================================================================
EOF
