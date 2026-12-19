# RCRE Security Policy

Thank you for helping keep RCRE and its users safe. This document describes
how to report a vulnerability, what to expect from the security response
process, and which versions are currently supported.

---

## Supported Versions

Security fixes are provided only for the latest minor release of the active
major version. Older releases receive **no** backported patches, so upgrading
is the only supported remediation path.

| Version range | Supported | Notes |
| :--- | :--- | :--- |
| **Latest `2.x` minor** | ✅ Active | Security fixes land here first |
| Older `2.x` minors | ⚠️ Best-effort | Upgrade to the latest minor first |
| `1.x` and earlier | ❌ End-of-life | No longer maintained |

The authoritative version list is the [`changelog.md`](changelog.md) and the
`RCRE_VERSION_*` macros in [`include/rcre.h`](include/rcre.h).

---

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues.**

Report via GitHub's private vulnerability reporting (Security Advisory) or
open a draft advisory at:

> <https://github.com/erolrecep/rcre/security/advisories/new>

If that is unavailable, reach out to the copyright holder via the contact
link in [`LICENSE`](LICENSE).

Please include, where possible:

- A description of the vulnerability and its impact.
- A minimal reproducer (input, build flags, target platform).
- The affected version(s) / commit SHA.
- Any known workaround or mitigation.

---

## Response Timeline

| Stage | Target |
| :--- | :--- |
| Initial acknowledgment | Within 72 hours |
| Triage & severity assessment | Within 7 days |
| Interim mitigation / guidance | Within 14 days |
| Public disclosure | Coordinated with the reporter, after a fix is available |

These are targets, not guarantees. Complex issues may take longer; you will be
kept informed of progress.

---

## Security Scope & Design Guarantees

RCRE is a zero-dependency C23 engine that operates directly on raw memory
buffers, linear arenas, and hardware SIMD registers. The following design
properties are **security-relevant invariants** verified by the test suite:

1. **Zero heap allocations in hot paths** — all buffers are carved from
   64-byte aligned `RCRE_Arena` scratchpads; `malloc` is forbidden in
   inference loops. This bounds the impact of allocator-level attacks.
2. **Sanitizer-clean** — every unit test compiles and runs under AddressSanitizer
   and UndefinedBehaviorSanitizer with **0 leaks, 0 use-after-free, and 0
   undefined behavior** (see `make test-sanitizers`).
3. **Boundary protection** — undersized destination buffers, malformed/ragged
   CSV, and arena exhaustion fail safely with explicit `nullptr`/`false`
   rather than crashing or corrupting cross-arena memory.
4. **Deterministic reproducibility** — bit-identical results across pool sizes
   and machines, which rules out a class of non-deterministic memory bugs.

> **Out of scope**: the optional third-party delegates (`libpng`, `libjpeg`,
> `libtiff`, `libwebp`, `libzstd`) and the Python/NumPy parity tooling are
> **not** part of the RCRE security surface — report those upstream.

---

## Coordinated Disclosure

We request that you:

- Give us a reasonable window to patch before any public disclosure.
- Keep vulnerability details confidential until a fix is available.
- Comply with any applicable laws during your research.

We will credit reporters in the advisory (unless you prefer anonymity) and
note the fix in the [`changelog.md`](changelog.md).

---

## Questions

For commercial licensing, OEM agreements, or tailored security engineering
(SIMD micro-kernel work, hardened builds), contact the copyright holder via
the channel listed in [`LICENSE`](LICENSE).