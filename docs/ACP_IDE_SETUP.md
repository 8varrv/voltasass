# VoltaSASS ACP — IDE Setup Guide / IDE セットアップガイド

VoltaSASS exposes a local coding agent over the [Agent Client Protocol](https://agentclientprotocol.com/) (ACP v1, stdio / NDJSON).
Any ACP-compatible IDE can launch it through the bundled wrappers, which keep **stdout reserved exclusively for JSON-RPC** (all diagnostics go to stderr):

| Platform | Launcher |
|---|---|
| Windows | `D:\SASS\scripts\voltasass-acp.cmd` |
| macOS / Linux | `~/SASS/scripts/voltasass-acp.sh` (`chmod +x` once) |

VoltaSASS は ACP v1（stdio / NDJSON）対応のローカルコーディングエージェントです。
同梱ラッパー経由で起動します。**stdout は JSON-RPC 専用**で、診断メッセージはすべて stderr に出ます。

Prerequisites / 前提: Python 3.12 (`python`, `py -3`, or `python3`), and a reachable VoltaSASS
OpenAI-compatible server (`voltasass-server`, default `http://127.0.0.1:8080`) unless
`VOLTASASS_SKIP_AUTOSTART=1` is set for tests. The wrappers honour `VOLTASASS_PYTHON`
(absolute path to a Python executable) before falling back to `PATH` lookup.

## Zed

Zed settings (`~/.config/zed/settings.json` on Linux, `~/Library/Application Support/Zed/settings.json` on macOS,
`%APPDATA%\Zed\settings.json` on Windows):

```json
{
  "agent_servers": {
    "VoltaSASS": {
      "type": "custom",
      "command": "D:\\SASS\\scripts\\voltasass-acp.cmd",
      "args": [],
      "env": {
        "VOLTASASS_URL": "http://127.0.0.1:8080",
        "VOLTASASS_AUTO_APPROVE": "0"
      }
    }
  }
}
```

On macOS/Linux use `"command": "/absolute/path/to/SASS/scripts/voltasass-acp.sh"`.
Then select **VoltaSASS** in the agent panel / エージェントパネルで VoltaSASS を選択します。

## JetBrains IDEs (IntelliJ IDEA, PyCharm, WebStorm, …)

JetBrains IDEs with ACP agent support let you register an external agent by command:

1. Open **Settings | Tools | AI Assistant | External Agents (ACP)** (wording varies by version) and click **New / +**.
2. Fill in exactly:

   | Field | Value |
   |---|---|
   | Name | `VoltaSASS` |
   | Command | `D:\SASS\scripts\voltasass-acp.cmd` (Windows) or `/path/to/SASS/scripts/voltasass-acp.sh` (macOS/Linux) |
   | Arguments | *(empty)* |
   | Environment variables | `VOLTASASS_URL=http://127.0.0.1:8080` |

3. Start a new AI chat and pick **VoltaSASS** as the agent.

Equivalent values as JSON (for reference — enter them in the dialog above):

```json
{
  "name": "VoltaSASS",
  "command": "D:\\SASS\\scripts\\voltasass-acp.cmd",
  "args": [],
  "env": { "VOLTASASS_URL": "http://127.0.0.1:8080" }
}
```

日本語: 設定 | ツール | AI Assistant | 外部エージェント (ACP) で新規作成し、上表の名前・コマンド・環境変数を入力します。

## Neovim

### CodeCompanion

```lua
require("codecompanion").setup({
  adapters = {
    acp = {
      voltasass = {
        name = "VoltaSASS",
        type = "acp",
        command = "D:\\SASS\\scripts\\voltasass-acp.cmd", -- Windows; use …/voltasass-acp.sh on macOS/Linux
        args = {},
        env = {
          VOLTASASS_URL = "http://127.0.0.1:8080",
          VOLTASASS_AUTO_APPROVE = "0",
        },
        opts = {},
      },
    },
  },
  interactions = {
    chat = { adapter = "voltasass" },
  },
})
```

### Avante

```lua
require("avante").setup({
  provider = "voltasass",
  acp_providers = {
    ["voltasass"] = {
      command = "D:\\SASS\\scripts\\voltasass-acp.cmd", -- Windows; use …/voltasass-acp.sh on macOS/Linux
      args = {},
      env = {
        VOLTASASS_URL = "http://127.0.0.1:8080",
        VOLTASASS_AUTO_APPROVE = "0",
      },
      use_in_continue = false,
      use_in_editor = false,
      history_max = 100,
    },
  },
})
```

## VS Code

Point any ACP-capable VS Code agent client/extension at the same command
(`D:\SASS\scripts\voltasass-acp.cmd` on Windows, `…/scripts/voltasass-acp.sh` elsewhere)
with `VOLTASASS_URL` in its environment, exactly as in the Zed snippet above.
VS Code の ACP クライアントにも同じコマンドと環境変数を設定します。

## FunnelADE

Register the provider with `ade_acp_provider_register`, or equivalently add it to
`providers` in FunnelADE's `config.json` (`G:\FunnelADE\.ade\config.json` in the reference install):

```json
{
  "providers": {
    "voltasass": {
      "enabled": true,
      "transport": "acp",
      "display_name": "VoltaSASS",
      "custom": true,
      "command": ["cmd.exe", "/c", "D:\\SASS\\scripts\\voltasass-acp.cmd"],
      "extra_args": [],
      "env": {
        "VOLTASASS_ROOT": "D:\\SASS",
        "VOLTASASS_URL": "http://127.0.0.1:8080",
        "VOLTASASS_AUTO_APPROVE": "0"
      }
    }
  }
}
```

On macOS/Linux use `"command": ["/absolute/path/to/SASS/scripts/voltasass-acp.sh"]` instead of the
`cmd.exe /c` form. Registering through `ade_acp_provider_register` with the same
`command` / `env` values produces the same provider entry.

## Environment variables / 環境変数

| Variable | Default | Description / 説明 |
|---|---|---|
| `VOLTASASS_ROOT` | `D:\SASS` (repo root) | VoltaSASS install root (models dir, server binary). / インストールルート |
| `VOLTASASS_URL` | `http://127.0.0.1:8080` | Base URL of the local OpenAI-compatible server. / サーバー基底URL |
| `VOLTASASS_MODELS_DIR` | `<VOLTASASS_ROOT>/models` | Directory scanned for local models. / モデル探索ディレクトリ |
| `VOLTASASS_MODEL` | first discovered / preferred model | Default model id for new sessions. / デフォルトモデルID |
| `VOLTASASS_STATE_DIR` | `<VOLTASASS_ROOT>/.voltasass-acp/sessions` | Where ACP sessions are persisted. / セッション保存先 |
| `VOLTASASS_API_KEY` | *(unset)* | Bearer token sent to `VOLTASASS_URL` when set. / APIキー |
| `VOLTASASS_MAX_TURNS` | `16` | Max model↔tool round trips per prompt. / 1プロンプトあたり最大ターン数 |
| `VOLTASASS_MAX_TOKENS` | `2048` | Max completion tokens per model call. / 1回の最大出力トークン数 |
| `VOLTASASS_AUTO_APPROVE` | `0` | `1` auto-approves tool permissions; `0` asks the client each time. / ツール権限の自動承認 |
| `VOLTASASS_SKIP_AUTOSTART` | `0` | `1` never spawns `voltasass-server` (tests / externally managed server). / サーバー自動起動を抑止 |

Launcher-only variables: `VOLTASASS_PYTHON` (Python executable override, checked first by both
wrappers) and `PYTHONUTF8` (forced to `1` by the wrappers). The current implementation additionally
honours `VOLTASASS_START_TIMEOUT` and `VOLTASASS_CMD_TIMEOUT` (seconds).

## Troubleshooting / トラブルシューティング

- **Client says "invalid JSON" / protocol error:** something wrote to stdout. Use the wrappers
  (never `echo` before launching), and check no shell profile/banner prints to stdout.
  stdout に何か出力されるとプロトコルが壊れます。必ずラッパー経由で起動してください。
- **Python not found:** set `VOLTASASS_PYTHON` to an absolute `python.exe` / `python3` path.
- **`voltasass-acp.sh: Permission denied`:** run `chmod +x scripts/voltasass-acp.sh` once.
- **No models / connection refused:** check `curl http://127.0.0.1:8080/health` and `/v1/models`,
  or set `VOLTASASS_URL` to your server's address.
- **Verify without an IDE:** `python -m unittest scripts.test_voltasass_acp` (or run
  `scripts/test_voltasass_acp.py` directly) exercises the full ACP lifecycle against a mock server.
