# Security Policy

## Supported Versions

Security fixes are maintained on the default branch (`main`) and the latest release of the `0.1.x` series.

| Version | Supported |
| :--- | :---: |
| `main` (`0.1.x`) | Yes |
| Older snapshots | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues or pull requests.

Instead, report suspected vulnerabilities privately using the repository's **Security Advisories** feature ("Report a vulnerability" under the **Security** tab), and include:

1. A clear description of the vulnerability and affected package (`bitloom-core`, `bitloom-packer`, `bitloom-kernels`, or `bitloom-vllm`).
2. Steps to reproduce or a minimal proof-of-concept (for example, a crafted checkpoint metadata payload or malformed tensor shape).
3. Potential impact (such as out-of-bounds memory access in CUDA kernels, arbitrary file read/write during checkpoint packing, or code execution during model loading).

We aim to acknowledge reports within 3 business days and coordinate a fix and disclosure timeline with the reporter.

## Security Boundaries & Best Practices

- **Checkpoint loading**: BitLoom uses `safetensors` and strict JSON schemas (`bitloom_core.schema`) rather than `pickle` for compressed weight metadata. Only load model checkpoints from trusted sources.
- **CUDA JIT cache**: Compiled kernel extensions are cached under `BITLOOM_JIT_CACHE_DIR` (default `~/.cache/bitloom/jit`). Ensure this directory is writable only by the executing user on multi-tenant machines.
- **No secrets in repository**: `scripts/check_sanitization.py` runs in CI and local verification (`./scripts/check.sh`) to prevent accidental leakage of API keys, private keys, or internal host details.
