#!/usr/bin/env bash
# Azure Container Apps deployment. NOT executed by the author (no Azure credentials/CLI session).
# Prereqs: az login, a subscription, and quota for Container Apps + Cosmos DB + Storage.
set -euo pipefail
RG=${RG:-hgrag-rg}; LOC=${LOC:-eastus}; ACR=${ACR:?set ACR to a globally unique registry name}
ENVN=${ENVN:-hgrag-env}; APP=${APP:-hgrag-api}; COSMOS=${COSMOS:?set COSMOS account name}; SA=${SA:?set storage account name}

az group create -n "$RG" -l "$LOC"
az acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled true
az acr build -g "$RG" -r "$ACR" -t hgrag:latest .
az storage account create -g "$RG" -n "$SA" --sku Standard_LRS
az cosmosdb create -g "$RG" -n "$COSMOS" --kind GlobalDocumentDB
az cosmosdb sql database create -g "$RG" -a "$COSMOS" -n hgrag
az cosmosdb sql container create -g "$RG" -a "$COSMOS" -d hgrag -n graph --partition-key-path /hospital_tenant_id --max-throughput 4000
az containerapp env create -g "$RG" -n "$ENVN" -l "$LOC"
CONN=$(az storage account show-connection-string -g "$RG" -n "$SA" -o tsv)
CKEY=$(az cosmosdb keys list -g "$RG" -n "$COSMOS" --query primaryMasterKey -o tsv)
CEP=$(az cosmosdb show -g "$RG" -n "$COSMOS" --query documentEndpoint -o tsv)
az containerapp create -g "$RG" -n "$APP" --environment "$ENVN" --image "$ACR.azurecr.io/hgrag:latest" \
  --registry-server "$ACR.azurecr.io" --target-port 8000 --ingress external \
  --cpu 2 --memory 4Gi --min-replicas 2 --max-replicas 20 \
  --scale-rule-name http --scale-rule-type http --scale-rule-http-concurrency 20 \
  --secrets storage-conn="$CONN" cosmos-key="$CKEY" \
  --env-vars HGR_STORAGE=azure AZURE_STORAGE_CONNECTION_STRING=secretref:storage-conn COSMOS_ENDPOINT="$CEP" COSMOS_KEY=secretref:cosmos-key
echo "Endpoint: https://$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"
