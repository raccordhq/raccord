# Security Policy

## Reporting a vulnerability

Please report security issues privately via GitHub's
[private vulnerability reporting](https://github.com/raccordhq/raccord/security/advisories/new)
rather than opening a public issue.

We aim to acknowledge reports within 72 hours and to ship a fix or mitigation
before any public disclosure. Please give us a reasonable window to do so.

## Scope

Raccord runs locally and, by design, sends nothing about your renders anywhere.
Areas of particular interest for reports:

- The optional daemon (`raccord serve`), especially `--lan` mode.
- Marketplace pack installation (`.raccordpack` extraction and namespacing).
- Any path where library code could write outside the project directory, or
  overwrite an immutable take or blob (invariant I3).

## Supported versions

Security fixes target the latest released `0.x` version.
