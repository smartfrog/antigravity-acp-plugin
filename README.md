# opencode-antigravity-acp

Plugin **OpenCode v2** pour utiliser **Google Antigravity** via son serveur officiel **ACP** (`agy acp`), avec **synchronisation complète du contexte** lors des changements de modèle en cours de session.

## Fonctionnalités clés

- **Continuité totale du contexte (Context Sync Engine)** :
  - **Switch en cours de session** (Modèle X → Antigravity) : injecte automatiquement un handoff structuré de l'historique OpenCode via `systemPrompt.append` sur `session/new` (sans la limite ~191 Ko d'un tour `session/prompt`), dans la limite du budget configuré (**400 000 tokens par défaut**, plafonné automatiquement à 60 % de la fenêtre du modèle cible).
  - **Aller-retour** (Antigravity → Modèle X → Antigravity) : reprend la session `agy` existante (`session/resume`) et n'injecte **que le delta** des tours intermédiaires (ou bascule automatiquement en `handoff-new` via `systemPrompt.append` si le delta dépasse la limite inline).
  - **Tours consécutifs sur Antigravity** : zéro surcoût, seul le nouveau message est envoyé.
  - **Revert / Édition / Compaction** : détection automatique de divergence et reconstruction propre.
- **Tous les modèles `agy` exposés par défaut** (`models: "all"`, configurable en `"gemini"`) sous le provider `antigravity/*` avec les niveaux de *thinking* (`low`, `medium`, `high`, `xhigh`) en variants OpenCode.
- **Bridge MCP HTTP local** (`127.0.0.1` + token bearer éphémère) exposant tes outils/plugins/MCP OpenCode non redondants à `agy`, sans sous-processus Node.js supplémentaire (compatible Node 22+ / 24+ / Bun).
- **Permissions natives OpenCode** : les demandes `session/request_permission` d'`agy` sont routées vers `context.permission.assert`.

## Installation locale dans OpenCode v2.5+

1. Compiler le plugin :
```bash
npm install
npm run build
```

2. L'ajouter dans `~/.config/opencode/opencode.json` :
```json
{
  "plugins": [
    {
      "package": "/home/fred/projects/antigravity-acp-plugin",
      "options": {
        "models": "all",
        "handoffMaxTokens": 150000,
        "idleTimeout": "15m",
        "tools": true
      }
    }
  ]
}
```

## Options

| Option | Défaut | Description |
| --- | --- | --- |
| `command` | `"agy"` | Binaire Antigravity CLI |
| `args` | `[]` | Arguments supplémentaires pour `agy acp` |
| `models` | `"all"` | `"all"` (Gemini + Claude) ou `"gemini"` |
| `idleTimeout` | `"15m"` | Fermeture du processus `agy` après inactivité (`0` pour désactiver) |
| `handoffMaxTokens` | `400000` | Budget estimé en tokens pour le handoff de contexte (plafonné à 60 % de la fenêtre du modèle cible) |
| `handoffMaxChars` | `handoffMaxTokens * 4` | Plafond explicite en caractères |
| `tools` | `true` | Expose les outils OpenCode non natifs à `agy` via MCP HTTP |
| `excludeTools` | `[]` | Motifs glob d'outils à exclure du bridge MCP |
| `systemPromptAppend` | `true` | Note ajoutée au system prompt `agy` (`string` ou `false`) |
| `disableTelemetry` | `true` | Passe `--disable-telemetry` à `agy acp` |

## Développement & Tests

```bash
npm run typecheck   # Vérification TypeScript stricte
npm test            # Tests unitaires + intégration (fake-agy stdio)
npm run build       # Bundle dist/index.js
npm run smoke       # Smoke test sur le vrai `agy acp` (0 quota consommé)
```
