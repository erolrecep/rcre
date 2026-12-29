# Contributing to RCRE

Thanks for your interest in improving RCRE! This document explains how the
codebase is organized, how to build and verify changes, and the conventions
every contribution is held to.

By contributing, you agree that your contributions are licensed under the
project's [dual licensing model](LICENSE) (AGPL-3.0 **or** a commercial
license), and that you have the right to license them as such.

---

## The Non-Negotiables

RCRE is a zero-dependency, ISO C23 engine. Every contribution must preserve
these invariants — they are enforced by the verification gates below:

1. **Zero external dependencies** in the core. New public headers live under
   `include/` (OS-independent) or `include/extras/` (platform backends).
2. **Zero heap allocations in hot paths.** All buffers come from 64-byte
   aligned `RCRE_Arena` scratchpads. `malloc` is forbidden in inference loops.
3. **Deterministic, bit-identical results** across pool sizes and machines.
   `-ffp-contract=off` is set library-wide for this reason — do not remove it.
4. **Sanitizer-clean.** Every test must compile and run under ASan + UBSan
   with 0 leaks and 0 undefined behavior.

If a change would violate any of these, it will not be merged as-is.

---

## Getting Started

```sh
# 1. Fork & clone
git clone https://github.com/<you>/rcre.git && cd rcre

# 2. Detect your platform & prepare the build environment
make prep

# 3. Build the library, the amalgamated header, and all binaries
make -j"$(nproc 2>/dev/null || sysctl -n hw.ncpu)" all
```

`make help` lists every available goal; `make` with no argument prints the
same command center.

---

## Build & Verification Gates

The verification matrix has four layers. **Run all of them before opening a
pull request** — CI runs the same gates.

| Gate | Command | What it proves |
| :--- | :--- | :--- |
| **Wiring audit** | `make audit-tests` | Every `tests/test_*.c` is built & run; no stale wiring |
| **Unit tests** | `make test` | Functional correctness across all platforms |
| **Sanitizers** | `make test-sanitizers` | 0 leaks, 0 use-after-free, 0 undefined behavior |
| **Parity** | `make test-conformance` | Numerical parity vs mathematical specs & golden vectors (strict tolerances; 0-ULP bit-exact for binary I/O) |

`make test-all` runs the wiring audit and the three test layers in order.

### Adding a new test

1. Create `tests/test_<name>.c` and include `tests/test_framework.h`.
2. No Makefile edits needed — test files are auto-discovered. The `TESTS`
   list is derived from the filesystem, so a new `.c` file is automatically
   built and run. (The `make audit-tests` gate enforces this.)
3. If your test needs a non-standard build (extra sources, an external
   toolchain, or a Python fixture), add it to `TESTS_SPECIAL` in the
   `Makefile` **and** give it a dedicated target — then note why in the PR.

---

## Code Style & Conventions

- **ISO C23 first.** Use the modern attributes the codebase already relies on
  (`[[nodiscard]]`, `[[deprecated]]`, `constexpr`, `<stdatomic.h>`).
- **Namespaces via prefixes.** Public symbols use the `rcre_` / `RCRE_`
  prefixes. Keep internal helpers `static` unless they cross a translation unit.
- **Headers.** One public header per module under `include/` (or
  `include/extras/` for platform backends). Keep `include/rcre.h` 100%
  OS-independent and freestanding-compatible.
- **Ownership.** Modules follow the layout in [`docs/STABILITY.md`](docs/STABILITY.md).
  New code should land in the matching directory; new public APIs require a
  version bump in `include/rcre.h`.
- **Documentation.** Update `docs/` and `README.md` for any public API change.
  Do not hand-edit `web/docs/` (it is regenerated from headers via `make docs`).

---

## License Header Policy

New source files (`.c`, `.h`, `.m`) should carry the SPDX licensing header:

```c
/*
 * RCRE — Recep's Code Run Everywhere
 * Copyright (c) 2026 Recep Erol
 * SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-RCRE-Commercial
 */
```

The dual-license model lets users comply with either AGPL-3.0 (open source)
or a commercial license. The [`LICENSE`](LICENSE) file describes the full
dual-licensing terms.

---

## Commit & Pull Request Convention

- **One logical change per PR.** Do not mix a fix with unrelated refactoring.
- **Conventional commits**: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`,
  `ci:`, `chore:`.
- **Describe the *why*** in the PR description — so future maintainers
  understand the decision, not just the change.
- **Reference issues** with `Fixes #`, `Closes #`, or `Related #`.
- **Run all four gates** above before pushing. CI runs them too.

---

## License

By submitting a pull request, you agree that your contributions are licensed
under the same dual licensing model as the rest of the project. See the
[`LICENSE`](LICENSE) file for the full terms.