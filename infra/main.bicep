// DocChat Cloud — Azure infrastructure
//
// Deploys into an existing resource group:
//   • Log Analytics workspace           (logs + metrics)
//   • Azure Container Registry          (private image registry)
//   • Storage account + blob container  (uploaded documents + FAISS index)
//   • User-assigned managed identity    (keyless access to ACR, Storage, OpenAI)
//   • Azure OpenAI + 2 deployments      (chat + embeddings; optional)
//   • Container Apps environment + app  (the API, scale-to-zero)
//
// No storage keys or OpenAI keys are created or stored: the app authenticates
// with its managed identity through Microsoft Entra ID.

targetScope = 'resourceGroup'

@description('Azure region for all resources except Azure OpenAI.')
param location string = resourceGroup().location

@description('Short lowercase letters/digits prefix used in resource names (no hyphens: ACR and Storage names must be alphanumeric).')
@minLength(3)
@maxLength(12)
param namePrefix string = 'docchat'

@description('Container image to run. The default placeholder lets the first deployment succeed before your own image exists in ACR.')
param containerImage string = 'mcr.microsoft.com/k8se/quickstart:latest'

@description('Port the container listens on (8000 for DocChat, 80 for the placeholder image).')
param targetPort int = 80

@secure()
@description('Clients must send this value in the X-API-Key header.')
param apiKey string

@secure()
@description('Optional Anthropic API key, used when llmProvider = anthropic.')
param anthropicApiKey string = ''

@allowed(['azure_openai', 'anthropic', 'extractive'])
param llmProvider string = 'azure_openai'

@allowed(['azure_openai', 'local'])
param embeddingProvider string = 'azure_openai'

@description('Deploy an Azure OpenAI resource. Set false if your subscription has no Azure OpenAI quota.')
param deployAzureOpenAI bool = true

@description('Region for Azure OpenAI (model availability differs by region).')
param openAiLocation string = 'swedencentral'

param chatModelName string = 'gpt-4o-mini'
param chatModelVersion string = '2024-07-18'
param embeddingModelName string = 'text-embedding-3-small'
param embeddingModelVersion string = '1'

@description('Deployment SKU for the chat model: GlobalStandard or Standard.')
param chatSkuName string = 'GlobalStandard'

@description('Deployment SKU for the embedding model: GlobalStandard or Standard.')
param embeddingSkuName string = 'Standard'

@description('Capacity per model deployment, in thousands of tokens per minute.')
param modelCapacity int = 10

@description('CPU cores for the container (use 1.0 with local embeddings).')
param cpu string = '0.5'

@description('Memory for the container (use 2Gi with local embeddings).')
param memory string = '1Gi'

var suffix = uniqueString(resourceGroup().id)
var tags = { app: 'docchat', managedBy: 'bicep' }
var blobContainerName = 'docchat'

// Built-in role definition IDs
var roleAcrPull = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var roleBlobDataContributor = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var roleOpenAIUser = '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd'

// ------------------------------------------------------------------ logging
resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${namePrefix}-logs-${suffix}'
  location: location
  tags: tags
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
  }
}

// ----------------------------------------------------------------- identity
resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${namePrefix}-id-${suffix}'
  location: location
  tags: tags
}

// ----------------------------------------------------------------- registry
resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: take('${namePrefix}acr${suffix}', 50)
  location: location
  tags: tags
  sku: { name: 'Basic' }
  properties: {
    adminUserEnabled: false
  }
}

resource acrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, identity.id, roleAcrPull)
  scope: acr
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleAcrPull)
  }
}

// ------------------------------------------------------------------ storage
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: take('${namePrefix}st${suffix}', 24)
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false // Entra ID only — no account keys in use
    supportsHttpsTrafficOnly: true
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource blobContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: blobContainerName
  properties: { publicAccess: 'None' }
}

resource blobAccess 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, identity.id, roleBlobDataContributor)
  scope: storage
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleBlobDataContributor)
  }
}

// ------------------------------------------------------------- azure openai
resource openai 'Microsoft.CognitiveServices/accounts@2024-10-01' = if (deployAzureOpenAI) {
  name: '${namePrefix}-aoai-${suffix}'
  location: openAiLocation
  tags: tags
  kind: 'OpenAI'
  sku: { name: 'S0' }
  properties: {
    customSubDomainName: '${namePrefix}-aoai-${suffix}'
    publicNetworkAccess: 'Enabled'
    disableLocalAuth: true // Entra ID only — no API keys
  }
}

resource chatDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = if (deployAzureOpenAI) {
  parent: openai
  name: chatModelName
  sku: {
    name: chatSkuName
    capacity: modelCapacity
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: chatModelName
      version: chatModelVersion
    }
  }
}

resource embeddingDeployment 'Microsoft.CognitiveServices/accounts/deployments@2024-10-01' = if (deployAzureOpenAI) {
  parent: openai
  name: embeddingModelName
  dependsOn: [chatDeployment] // deployments on one account must be created one at a time
  sku: {
    name: embeddingSkuName
    capacity: modelCapacity
  }
  properties: {
    model: {
      format: 'OpenAI'
      name: embeddingModelName
      version: embeddingModelVersion
    }
  }
}

resource openaiAccess 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (deployAzureOpenAI) {
  name: guid(resourceGroup().id, identity.id, roleOpenAIUser)
  scope: openai
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roleOpenAIUser)
  }
}

// ----------------------------------------------------------- container apps
resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${namePrefix}-env-${suffix}'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

var openAiEndpoint = deployAzureOpenAI ? openai.properties.endpoint : ''

var baseSecrets = [
  { name: 'api-key', value: apiKey }
]
var anthropicSecrets = empty(anthropicApiKey) ? [] : [
  { name: 'anthropic-api-key', value: anthropicApiKey }
]
var anthropicEnv = empty(anthropicApiKey) ? [] : [
  { name: 'ANTHROPIC_API_KEY', secretRef: 'anthropic-api-key' }
]

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${namePrefix}-api'
  location: location
  tags: tags
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: { '${identity.id}': {} }
  }
  dependsOn: [acrPull, blobAccess, openaiAccess]
  properties: {
    managedEnvironmentId: environment.id
    configuration: {
      ingress: {
        external: true
        targetPort: targetPort
        transport: 'auto'
        allowInsecure: false
      }
      registries: [
        {
          server: acr.properties.loginServer
          identity: identity.id
        }
      ]
      secrets: concat(baseSecrets, anthropicSecrets)
    }
    template: {
      containers: [
        {
          name: 'api'
          image: containerImage
          resources: {
            cpu: json(cpu)
            memory: memory
          }
          env: concat([
            { name: 'API_KEY', secretRef: 'api-key' }
            { name: 'AZURE_CLIENT_ID', value: identity.properties.clientId }
            { name: 'STORAGE_BACKEND', value: 'azure_blob' }
            { name: 'AZURE_STORAGE_ACCOUNT_URL', value: storage.properties.primaryEndpoints.blob }
            { name: 'AZURE_STORAGE_CONTAINER', value: blobContainerName }
            { name: 'EMBEDDING_PROVIDER', value: embeddingProvider }
            { name: 'LLM_PROVIDER', value: llmProvider }
            { name: 'AZURE_OPENAI_ENDPOINT', value: openAiEndpoint }
            { name: 'AZURE_OPENAI_CHAT_DEPLOYMENT', value: chatModelName }
            { name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT', value: embeddingModelName }
          ], anthropicEnv)
          probes: [
            {
              type: 'Liveness'
              httpGet: { path: targetPort == 8000 ? '/health' : '/', port: targetPort }
              initialDelaySeconds: 10
              periodSeconds: 30
            }
          ]
        }
      ]
      scale: {
        minReplicas: 0 // scale to zero when idle to save credit
        maxReplicas: 1 // single writer: the FAISS index is rebuilt in-process
      }
    }
  }
}

// ------------------------------------------------------------------ outputs
output appUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
output containerAppName string = app.name
output acrName string = acr.name
output acrLoginServer string = acr.properties.loginServer
output storageAccountName string = storage.name
output identityClientId string = identity.properties.clientId
output openAiEndpoint string = openAiEndpoint
