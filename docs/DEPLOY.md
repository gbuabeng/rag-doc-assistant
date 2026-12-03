# Deploying DocChat Cloud to Azure

This guide takes you from zero to a live, HTTPS-secured DocChat API on Azure
Container Apps, with GitHub Actions deploying every push to `main`.

**Cost:** designed for an [Azure for Students](https://azure.microsoft.com/free/students/)
subscription. The app scales to zero when idle, and the registry, storage and
logs are on their cheapest tiers. Check *Cost Management* in the portal after
the first week.

---

## 0. Prerequisites

| Tool | Check |
|---|---|
| Azure subscription (Azure for Students works) | `az account show` |
| Azure CLI 2.60+ | `az version` |
| Git + a GitHub account | — |
| Docker (only for `deploy-local.sh`) | `docker info` |

```bash
az login
az account set --subscription "<your subscription name or id>"
```

## 1. Choose your AI options

Edit `infra/main.parameters.json`.

| Scenario | Settings |
|---|---|
| **Default:** Azure OpenAI for answers and embeddings | `deployAzureOpenAI: true`, `llmProvider: azure_openai`, `embeddingProvider: azure_openai` |
| No Azure OpenAI quota, but you have a Claude key | `deployAzureOpenAI: false`, `llmProvider: anthropic`, `embeddingProvider: local`, `cpu: "1.0"`, `memory: "2Gi"`, plus the `ANTHROPIC_API_KEY` secret and the `INSTALL_LOCAL_EMBEDDINGS=true` variable |
| Fully free, no LLM | `deployAzureOpenAI: false`, `llmProvider: extractive`, `embeddingProvider: local`, `cpu: "1.0"`, `memory: "2Gi"`, plus `INSTALL_LOCAL_EMBEDDINGS=true` |

Model availability differs by region. If a deployment fails with a quota or
SKU error, change `openAiLocation` (e.g. `swedencentral`, `eastus`) or the
`chatSkuName` / `embeddingSkuName` values (`GlobalStandard` ↔ `Standard`).

## 2a. Recommended: GitHub Actions with OIDC (no stored passwords)

```bash
GITHUB_REPO=gbuabeng/rag-doc-assistant ./infra/setup.sh
```

The script creates the resource group and infrastructure, then sets up a
federated identity so GitHub can deploy without any Azure password. At the end
it prints the values to add under **GitHub → Settings → Secrets and variables → Actions**:

- **Secrets:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, `DOCCHAT_API_KEY` (optional: `ANTHROPIC_API_KEY`)
- **Variables:** `AZURE_RESOURCE_GROUP`, `AZURE_LOCATION`, `ACR_NAME` (optional: `INSTALL_LOCAL_EMBEDDINGS=true`)

Then push to `main`. The pipeline runs the tests, validates the Bicep, builds
and pushes the image, deploys, and smoke-tests `/health`.

## 2b. Alternative: deploy from your laptop

If your tenant blocks app registrations (common on university-managed
accounts), deploy directly:

```bash
./infra/deploy-local.sh
```

It prints the app URL and your API key.

## 3. Use the API

```bash
URL=https://<your-app>.azurecontainerapps.io
KEY=<your API key>

# Upload documents
curl -X POST "$URL/documents" -H "X-API-Key: $KEY" \
  -F "files=@sample_docs/rag_notes.txt" -F "files=@sample_docs/ml_ops_notes.txt"

# Ask a question
curl -X POST "$URL/ask" -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Why do we use overlapping chunks in RAG?", "k": 3}'
```

Interactive docs are at `$URL/docs`.

## 4. Troubleshooting

| Symptom | Fix |
|---|---|
| `RequestDisallowedByAzure` / location not allowed | Student subscriptions restrict regions. Try `LOCATION=swedencentral` or another allowed region |
| `InsufficientQuota` on a model deployment | Lower `modelCapacity`, change region/SKU, or use the no-Azure-OpenAI scenario |
| `AuthorizationFailed` creating role assignments | The deploying identity needs *User Access Administrator* (setup.sh grants it) |
| First request is slow | Scale-to-zero cold start (~10–20 s). Set `minReplicas: 1` if you need it warm, which uses more credit |
| `409 No documents indexed yet` | Upload documents first |
| Logs | Portal → Container App → *Log stream*, or `az containerapp logs show -n docchat-api -g rg-docchat --follow` |

## 5. Tear down

```bash
az group delete --name rg-docchat --yes --no-wait
```
