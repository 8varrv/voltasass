param(
    [string]$BaseUrl = "http://127.0.0.1:8080",
    [string]$Model = "Qwen3.8-27B-Uncensored-IQ4_XS",
    [string]$WorkDir = "D:\SASS\target\coding-poc-sandbox",
    [string]$Task = "Fix all bugs and missing functionality in this Rust crate so that `cargo test` compiles with zero warnings and passes all tests. Use the tools to inspect the files, edit src/lib.rs, and run `cargo test` to verify before giving your final summary.",
    [int]$MaxTurns = 10,
    [int]$MaxTokens = 1024
)

$ErrorActionPreference = "Stop"
$WorkDirFull = (Resolve-Path $WorkDir).Path

function Resolve-SandboxedPath([string]$RelPath) {
    if ([string]::IsNullOrWhiteSpace($RelPath) -or $RelPath -eq ".") {
        return $WorkDirFull
    }
    $combined = if ([System.IO.Path]::IsPathRooted($RelPath)) { $RelPath } else { Join-Path $WorkDirFull $RelPath }
    $full = [System.IO.Path]::GetFullPath($combined)
    if (-not $full.StartsWith($WorkDirFull, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Path escapes sandbox: $RelPath"
    }
    return $full
}

function Invoke-Tool([string]$Name, $ArgsObj) {
    try {
        switch ($Name) {
            "list_dir" {
                $p = if ($ArgsObj.PSObject.Properties["path"]) { [string]$ArgsObj.path } else { "." }
                $target = Resolve-SandboxedPath $p
                $items = Get-ChildItem -Path $target | ForEach-Object {
                    if ($_.PSIsContainer) { "$($_.Name)/" } else { $_.Name }
                }
                return ($items -join "`n")
            }
            "read_file" {
                $target = Resolve-SandboxedPath ([string]$ArgsObj.path)
                if (-not (Test-Path $target)) { return "ERROR: file not found: $($ArgsObj.path)" }
                return [System.IO.File]::ReadAllText($target, [System.Text.Encoding]::UTF8)
            }
            "write_file" {
                $target = Resolve-SandboxedPath ([string]$ArgsObj.path)
                $parent = Split-Path -Parent $target
                if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
                $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
                [System.IO.File]::WriteAllText($target, [string]$ArgsObj.content, $utf8NoBom)
                return "OK: wrote $($ArgsObj.path) ($(([string]$ArgsObj.content).Length) chars)"
            }
            "run_command" {
                $cmd = [string]$ArgsObj.command
                $psi = New-Object System.Diagnostics.ProcessStartInfo
                $psi.FileName = "cmd.exe"
                $psi.Arguments = "/c $cmd"
                $psi.WorkingDirectory = $WorkDirFull
                $psi.RedirectStandardOutput = $true
                $psi.RedirectStandardError = $true
                $psi.UseShellExecute = $false
                $psi.CreateNoWindow = $true
                $proc = [System.Diagnostics.Process]::Start($psi)
                $stdout = $proc.StandardOutput.ReadToEnd()
                $stderr = $proc.StandardError.ReadToEnd()
                $proc.WaitForExit()
                $combined = "exit_code=$($proc.ExitCode)`n"
                if ($stdout) { $combined += "--- stdout ---`n$stdout`n" }
                if ($stderr) { $combined += "--- stderr ---`n$stderr`n" }
                if ($combined.Length -gt 4000) { $combined = $combined.Substring(0, 4000) + "`n...(truncated)" }
                return $combined
            }
            default {
                return "ERROR: unknown tool '$Name'"
            }
        }
    } catch {
        return "ERROR: $($_.Exception.Message)"
    }
}

$tools = @(
    @{
        type = "function"
        function = @{
            name = "list_dir"
            description = "List files and directories at a path relative to the workspace root."
            parameters = @{
                type = "object"
                properties = @{
                    path = @{ type = "string"; description = "Relative directory path (use '.' for root)" }
                }
                required = @("path")
            }
        }
    },
    @{
        type = "function"
        function = @{
            name = "read_file"
            description = "Read the full UTF-8 text contents of a file relative to the workspace root."
            parameters = @{
                type = "object"
                properties = @{
                    path = @{ type = "string"; description = "Relative file path" }
                }
                required = @("path")
            }
        }
    },
    @{
        type = "function"
        function = @{
            name = "write_file"
            description = "Overwrite a file with the given UTF-8 content."
            parameters = @{
                type = "object"
                properties = @{
                    path = @{ type = "string"; description = "Relative file path" }
                    content = @{ type = "string"; description = "Complete file contents" }
                }
                required = @("path", "content")
            }
        }
    },
    @{
        type = "function"
        function = @{
            name = "run_command"
            description = "Run a shell command in the workspace root (e.g. 'cargo test') and return exit_code, stdout, stderr."
            parameters = @{
                type = "object"
                properties = @{
                    command = @{ type = "string"; description = "Shell command to execute" }
                }
                required = @("command")
            }
        }
    }
)

$messages = New-Object System.Collections.ArrayList
[void]$messages.Add(@{
    role = "system"
    content = "You are an autonomous Rust coding agent. Use the provided tools to inspect the codebase, edit files, and run `cargo test` until all tests pass with zero warnings. Do not stop until `cargo test` exits with exit_code=0."
})
[void]$messages.Add(@{
    role = "user"
    content = $Task
})

Write-Host "=== VoltaSASS Autonomous Coding PoC ==="
Write-Host "Server: $BaseUrl | Model: $Model | WorkDir: $WorkDirFull"

for ($turn = 1; $turn -le $MaxTurns; $turn++) {
    Write-Host "`n--- Turn $turn ---"
    $payloadObj = @{
        model = $Model
        messages = $messages
        tools = $tools
        temperature = 0.0
        max_tokens = $MaxTokens
        stream = $false
    }
    $bodyJson = $payloadObj | ConvertTo-Json -Depth 12 -Compress
    $bodyBytes = [System.Text.Encoding]::UTF8.GetBytes($bodyJson)
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $resp = Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Method Post -ContentType "application/json; charset=utf-8" -Body $bodyBytes -TimeoutSec 300
    $sw.Stop()

    $choice = $resp.choices[0]
    $msg = $choice.message
    $t = $resp.timings
    $specInfo = if ($t.PSObject.Properties["spec_acceptance_rate"]) {
        " spec_acc=$([math]::Round($t.spec_acceptance_rate * 100, 1))% avg_tok/step=$([math]::Round($t.avg_tokens_per_step, 2))"
    } else { "" }
    Write-Host ("finish={0} wall={1:F2}s prompt={2} comp={3} ttft={4:F0}ms decode={5:F1}tok/s{6}" -f $choice.finish_reason, $sw.Elapsed.TotalSeconds, $resp.usage.prompt_tokens, $resp.usage.completion_tokens, $t.ttft_ms, $t.decode_tok_s, $specInfo)

    if ($msg.content) {
        Write-Host "[assistant] $($msg.content)"
    }

    $hasToolCalls = $msg.PSObject.Properties["tool_calls"] -and $msg.tool_calls -and ($msg.tool_calls.Count -gt 0)
    if (-not $hasToolCalls) {
        Write-Host "`n=== Completed in $turn turns ==="
        break
    }

    $assistantEntry = @{
        role = "assistant"
        content = if ($msg.content) { [string]$msg.content } else { $null }
        tool_calls = @($msg.tool_calls | ForEach-Object {
            @{
                id = [string]$_.id
                type = "function"
                function = @{
                    name = [string]$_.function.name
                    arguments = [string]$_.function.arguments
                }
            }
        })
    }
    [void]$messages.Add($assistantEntry)

    foreach ($tc in $msg.tool_calls) {
        $fnName = [string]$tc.function.name
        $fnArgsRaw = [string]$tc.function.arguments
        Write-Host "[tool_call] $fnName($fnArgsRaw)"
        $argsObj = $fnArgsRaw | ConvertFrom-Json
        $toolOut = Invoke-Tool $fnName $argsObj
        $preview = if ($toolOut.Length -gt 300) { $toolOut.Substring(0, 300) + "..." } else { $toolOut }
        Write-Host "[tool_result] $preview"
        [void]$messages.Add(@{
            role = "tool"
            tool_call_id = [string]$tc.id
            content = $toolOut
        })
    }
}
