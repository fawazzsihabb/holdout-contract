# Releasing

Both registries publish from a pushed `v*` tag using **Trusted Publishing (OIDC)**. There is no `PYPI_TOKEN` and no `NPM_TOKEN` in this repository, and no secret to rotate. GitHub mints a short-lived identity token, the registry checks it against a publisher registered for this exact repo *and workflow filename*, and issues a credential that lives for minutes.

The one-time setup below has to be done by a human in each registry's web UI. It is fiddly in exactly two places, both called out.

> **The workflow filenames are load-bearing.** `publish-pypi.yml` and `publish-npm.yml` are registered as identifiers on the registries. Renaming either file breaks releases with an authentication error that does not mention filenames.

---

## Cutting a release

```bash
# 1. Bump all three in the same commit — a test enforces that they agree.
#    pyproject.toml  [project] version
#    package.json    version
#    src/holdout_contract/__init__.py  __version__

pytest -q && npm test          # both suites
git commit -am "Release 0.2.0"
git push

# 2. Tag. Both publish workflows trigger on v*, and each re-checks that the
#    tag matches the declared version before publishing anything.
git tag v0.2.0
git push origin v0.2.0
```

`tests/test_release.py` pins the three declared versions to each other; the workflows pin all of them to the git tag. The tag is the one thing a test inside the repo cannot see, which is why that check lives in CI.

---

## One-time setup: PyPI

PyPI supports **pending publishers**, so you can register before the project exists. No manual first upload is needed.

1. **Create the GitHub environment.** Repo → Settings → Environments → **New environment** → name it `pypi`.

   Under **Deployment branches and tags**, change the dropdown from **No restriction** to **Selected branches and tags**, then **Add deployment branch or tag rule** → ref type **Tag** → pattern `v*`.

   *(The environment is not strictly required — GitHub auto-creates one referenced by a workflow. Create it anyway, because this is the only place you can restrict publishing to tags and add required reviewers.)*

2. **Register the pending publisher.** [pypi.org](https://pypi.org) → avatar → **Your projects** → **Publishing** → **Add a new pending publisher** → **GitHub** tab:

   | Field | Value |
   |---|---|
   | PyPI Project Name | `holdout-contract` |
   | Owner | `fawazzsihabb` |
   | Repository name | `holdout-contract` |
   | Workflow name | `publish-pypi.yml` |
   | Environment name | `pypi` |

   Every value is case-sensitive. **Workflow name** is the filename only — not a path — and must include `.yml`.

3. **Push a tag.** On success the pending publisher converts to a normal one.

### If a publish fails

Neither registry lets you re-upload a version, so a failed first publish must not force a version bump. Both workflows accept a manual run: **Actions → Publish to PyPI / Publish to npm → Run workflow**, and give it the existing tag (`v0.1.0`). It checks that tag out and republishes from it.

Fix the cause first — the two below are the usual ones.

**If it fails with `invalid-pending-publisher`:** the cause is almost always that the `environment:` string in `publish-pypi.yml` and the *Environment name* on PyPI disagree. It is not an ordering problem — the GitHub environment does not need to pre-exist.

**Rehearsing on TestPyPI** (optional): register a separate pending publisher at test.pypi.org — the first field is labelled *TestPyPI Project Name* there — use a different environment name, and add `repository-url: https://test.pypi.org/legacy/` to the publish step.

PEP 740 **attestations** are produced automatically. They are signed with the same OIDC identity, so `id-token: write` is the only permission needed; this is not `actions/attest-build-provenance` and needs no `attestations:` permission.

---

## One-time setup: npm

Unlike PyPI, **npm has no pending-publisher concept**: the package must already exist before you can attach a trusted publisher. So the first version is published by hand, once.

1. **Bootstrap the package manually.** Classic tokens were revoked in December 2025, so interactive login is the path:

   ```bash
   npm login          # browser + 2FA
   npm publish        # unscoped, so public by default
   ```

2. **Register the trusted publisher.** [npmjs.com](https://npmjs.com) → avatar → **Packages** → **holdout-contract** → **Settings** → **Trusted Publisher** → **GitHub Actions**:

   | Field | Value |
   |---|---|
   | Organization or user | `fawazzsihabb` |
   | Repository | `holdout-contract` |
   | Workflow filename | `publish-npm.yml` |
   | Environment name | *(leave empty)* |

   Repository is the name only, no owner prefix. Leave Environment empty — `publish-npm.yml` declares no `environment:`, and a mismatch here fails the publish.

3. **Tick "Allow npm publish" under Allowed actions.** ← *this is the step people miss.* npm has shipped more than one version of this UI; in some of them the default grants only `npm stage publish`, and a plain `npm publish` then fails with a confusing authorization error. Whichever UI you see, make sure **Allow npm publish** is explicitly ticked.

4. **Push a `v*` tag within 2 days.** A brand-new trusted-publisher config must complete its first successful publish within that window or it expires permanently and has to be recreated.

5. *(Optional hardening, once a publish has worked.)* Package **Settings → Publishing access → Require two-factor authentication and disallow tokens.** This does not affect trusted publishing — OIDC is not a "token" for that setting — and it closes the manual-publish path you used to bootstrap.

**CLI alternative** to steps 2–3, if you prefer (npm ≥ 11.15.0, account 2FA required, package must already exist):

```bash
npm trust github holdout-contract \
  --repo fawazzsihabb/holdout-contract \
  --file publish-npm.yml \
  --allow-publish
npm trust list holdout-contract
```

**Provenance** is enabled automatically for a public package published from a public repo under OIDC — no `--provenance` flag needed. It appears as a verified badge on the package page.

---

## Why it is built this way

| Choice | Reason |
|---|---|
| Build and publish are **separate jobs** | `id-token: write` is granted only to the publish job. The build job runs third-party code — dependencies, test suites — and must not be able to reach the OIDC token. |
| `permissions: {}` at workflow level | Default `GITHUB_TOKEN` permissions vary by repo and org setting. Deny everything, then grant per job. |
| Actions pinned to **immutable version tags** | `pypa/gh-action-pypi-publish` has **no moving `v1` tag** — the `release/v1` that most documentation shows is a mutable *branch*. Dependabot keeps the pins current. For stricter hygiene, swap the tags for full commit SHAs. |
| `package-manager-cache: false` in the npm job | A poisoned cache entry should never be restored into a job holding a live credential. |
| Both suites run **before** publishing | A pushed tag is not evidence that CI was green on that commit. |
| The tag-vs-version check | `tests/test_release.py` pins the three declared versions to each other; only CI can see the tag. |

## Known constraints

- PyPI forbids Trusted Publishing from `pull_request_target` and `issue_comment` triggers.
- PyPI Trusted Publishing does not work from reusable workflows ([warehouse#11096](https://github.com/pypi/warehouse/issues/11096)).
- PyPI rate-limits publisher registration to 100 per user or IP per 24h.
- npm trusted publishing requires a **GitHub-hosted** runner; self-hosted is unsupported.
- npm OIDC requires npm ≥ 11.5.1. The workflow prints `npm --version` so a future floor change is one glance to diagnose.
