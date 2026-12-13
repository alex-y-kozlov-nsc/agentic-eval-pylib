# Managed prompts: the machinery is in the library, the prompts belong to the applications

`agentic_eval_pylib.prompts` is the machinery that every application uses to manage its prompts in Langfuse: fetch by label, pin a
version, check that a prompt fits the code, fall back to a packaged copy, and publish, check and export. **It holds no prompt
and no list of prompts.** An application knows its own prompts: their names, their texts and the version of each that a run used.
How a person edits a prompt: `agentic-eval/docs/prompt-editing-guide.md`.

**Status (2026-12-02).** The ownership below was decided on 2026-12-02. **Step 1 of section 8 is done**: the machinery
(`resolve_prompts`, `packaged_set`, `resolve_for_job`, `publish_all`, `check_drift`, `export_managed` and the command line) takes the
application's catalog, built with `catalog_of` from `PromptDef`s that have their own `loader` for the packaged text, an optional
`output_model` (none for free text) and a list of `variables`. `agentic-eval-agent` is the first application with a catalog of its
own and no inherited prompt. What is **not** done: the library still holds the nine evaluation prompts and their files as a **shim**
(`prompts.catalog.CATALOG`, the default of every `catalog` argument), and the judge, the tester and the CLI without `--catalog` use it;
steps 2 to 5 are the story "Prompt inventory moves from the library to the applications" in `agentic-eval`, not yet created.

<!-- toc -->

## Contents

- [1. Who owns what](#1-who-owns-what)
- [2. What the library provides](#2-what-the-library-provides)
- [3. What an application provides](#3-what-an-application-provides)
- [4. The contracts that stay in the library](#4-the-contracts-that-stay-in-the-library)
- [5. The profile section](#5-the-profile-section)
- [6. Resolution](#6-resolution)
- [7. The hashes](#7-the-hashes)
- [8. As built today, and the move](#8-as-built-today-and-the-move)
- [9. Publish, check, export](#9-publish-check-export)
- [10. Checked against the real Langfuse](#10-checked-against-the-real-langfuse)
- [11. Decided: judge prompts in two places](#11-decided-judge-prompts-in-two-places)

<!-- /toc -->

## 1. Who owns what

| | Owner | Examples |
|---|---|---|
| The machinery: resolution, pinning, compatibility check, fallback, drift check, publish, export, the `prompts` profile section, the hashes | the library | `resolve_prompts`, `check_compatibility`, `pin`, `publish_all`, `check_drift`, `export_managed` |
| The inventory: which prompts exist, their Langfuse names, the packaged copies and where they live, the labels in use, the pins of a run | **each application** | the Judge: the seven `hr.judge.*` prompts; the Test User: `hr.answerer`; the data-preparation notebooks of `agentic-eval`: `hr.facts`; the agent: `agent.system` and the rest |
| The contract of code that consumes a prompt: which roles it needs, the output model it validates, the variables it fills | the library, **next to that code** | the judges of `agentic_eval_pylib.judge` need a role per judgement with an output model such as `CoverageOut` |

The rule: a prompt appears in the repository of the application that runs it, never in a shared list. A new application starts its
own catalog and does not change the library. The library may name a *role* (section 4) because its code has an expectation about the
prompt it gets; it does not name the prompt that fills the role.

## 2. What the library provides

- **`PromptDef`**: one prompt as an application declares it: Langfuse name, packaged file, `output_model` (the name of the model the
  code validates, or none for free text), the `variables` that the code fills, and the hash group (section 7).
- **`Catalog`**: the application's list of `PromptDef`, built by the application and passed in; the library never imports one.
- **`resolve_prompts(spec, fetcher, catalog, names)`**, **`check_compatibility(definition, text, config)`**, **`pin(profile, used)`**: as
  today, but they take the catalog instead of reading a global one.
- **`publish_all`**, **`check_drift`**, **`export_managed`** take the catalog and a directory for the packaged copies.
- **`resolve_for_job(profile, environ, catalog, names, stored=...)`**: what a job calls at the start.
- **The command line:** `agentic-eval prompts publish|check|export --catalog <module>:<attribute>`, where the module and the attribute
  are the application's own (for example `agentic_eval_judge.prompts:CATALOG`). There is no default catalog.
- **`PromptsSpec`** (the `prompts` section of a profile), the hash rules, `PromptsRefused`, `PromptSet`.

## 3. What an application provides

- A module `<app>/prompts.py` with its `CATALOG` and a `packaged(name)` that reads the copies it ships (a folder `prompts/` inside
  the application's package; the copies are the fallback and what offline runs use).
- The Langfuse names. The examples of this repository family use `hr.` for the evaluation prompts and `agent.` for the agent; the
  library does not care.
- Its own editing notes if they differ from `agentic-eval/docs/prompt-editing-guide.md`.

The nine prompts that exist today, and the application that owns each:

| Langfuse name | Owner (target) | Used by | `config.output_model` |
|---|---|---|---|
| `hr.judge.fact_support`, `hr.judge.claims`, `hr.judge.claim_support`, `hr.judge.coverage`, `hr.judge.contradiction`, `hr.judge.correctness`, `hr.judge.contact` | `agentic-eval-judge` | the seven LLM judges | `SupportOut`, `ClaimsOut`, `ClaimSupportOut`, `CoverageOut`, `ContradictionOut`, `CorrectnessOut`, `ContactOut` |
| `hr.answerer` | `agentic-eval-tester` | the simulated user | `ReplySchema` |
| `hr.facts` | `agentic-eval` (the notebooks of data preparation) | fact extraction | `ExtractionSchema` |

All are text prompts, the system message of a call; the code builds the user message. None has `{{variables}}`. In Langfuse each has
the labels `production` and `staging` and a `config` such as `{"output_model": "CoverageOut", "kind": "judge", "role": "system"}`.
The Langfuse judge's evaluator definitions (`agentic_eval_pylib.langfuse_judge`) name judge prompts too, so they follow the judge
prompts to the Judge application (section 8).

## 4. The contracts that stay in the library

Code in the library that consumes a prompt states what it needs, as a **role** with an expectation, and an application maps its
prompts onto the roles:

| Library code | Roles it needs | Expectation per role |
|---|---|---|
| `judge.LlmJudges` and `decision.CascadeJudges` | `fact_support`, `claims`, `claim_support`, `coverage`, `contradiction`, `correctness`, `contact` | a system prompt without variables; the output model named in section 3 |
| `extraction` | `facts` | a system prompt without variables; `ExtractionSchema` |
| `collect` (the simulated user) | `answerer` | a system prompt without variables; `ReplySchema` |

The injection point already exists for the judges: `LlmJudges(model, prompts)` takes a `Prompts` object (role to text and `PromptRef`).
In the target state the argument is required, so the library no longer ships a default. The library's own tests use short synthetic
prompts from `agentic_eval_pylib.testing`, not the real ones.

## 5. The profile section

```yaml
prompts:
  source: langfuse      # packaged (the default: the copies in the image) or langfuse
  label: production     # which version to fetch; staging to try an edit
  fallback: true        # use the image copy when Langfuse cannot serve a prompt
  pins: {}              # name -> version; filled by the plan step, and an exact version beats the label
  hashes: {}            # name -> hash of the text used; filled by the plan step
```

`pins` and `hashes` are written by the job from what it used (`resolve.pin`), so a stored profile says which text judged. You can
write a pin by hand to reproduce an old run (`pins: {hr.judge.coverage: 3}`); a `hashes` entry that the fetched text does not
match refuses the run. The section is the same for every application; only the names in `pins` and `hashes` differ.

## 6. Resolution

`resolve_prompts(spec, fetcher, catalog, names)` returns a `PromptSet`: the text and a `PromptRef` (name, version, hash, source) of
each prompt. A job calls `resolve_for_job` at the start, before any model call.

| Case | Result |
|---|---|
| `source: packaged` | the application's copies; refs say `fallback`, no version; no Langfuse, no keys |
| `source: langfuse`, served | text, version and hash from Langfuse; the compatibility check runs |
| `source: langfuse`, Langfuse down or prompt missing, `fallback: true` | the packaged copy; a warning per prompt; refs say `fallback` |
| the same with `fallback: false` | `PromptsRefused` (the job exits 2) |
| a pinned prompt served by a copy, or a text with another hash than `hashes` | `PromptsRefused`: a copy cannot take the place of a pinned version silently |
| a fetched prompt that does not fit | `PromptsRefused` with every problem of every prompt, never the text |

**Compatibility** (`check_compatibility`): `config.output_model` must be present and equal to the model that the definition names, the
text must not be empty, and it must not have a `{{variable}}` that the definition does not list. So an edit made for another output, a
prompt created by hand without a `config`, or a template with a placeholder is caught before the first model call. Copies are trusted.

A resumed Judge run reads the stored judging profile and asks for the versions it started with, so a `production` label that moved in
between does not change the text of a half-judged run.

## 7. The hashes

The `pins` and `hashes` of the profile are part of the two hashes that decide what may be compared (`profile/hashes.py`). Today the
library decides which prompt belongs to which hash by name (`hr.answerer` to `collect_hash`, the judge prompts to `judge_hash`,
`hr.facts` to neither). In the target state **the catalog decides**: each `PromptDef` says `collect`, `judge` or `none`, `pin` copies
that into the profile, and the library has no prompt name in it. The label, the source and the fallback switch are not in a hash: a run
says which text it used, not where it looked. So:

- a reworded prompt gives another `judge_hash` (rewording one sentence of a judge prompt changed verdicts once: 9 of 10 instead of
  10 on the recorded examples), and a baseline judged with other text does not compare;
- a judge run id cannot be reused after a prompt changed ("the judge run id exists with a different profile");
- the manifest lists the `PromptRef` of every prompt used, with version and hash.

## 8. As built today, and the move

| Part | Today | Target |
|---|---|---|
| `prompts/catalog.py` (`CATALOG`, `JUDGE_PROMPTS`, `ANSWERER`, `FACTS`) | in the library | gone; each application has its own `prompts.py` |
| The nine `prompts/*.md` files | in the library | in the applications (section 3) |
| `resolve_prompts`, `pin`, `manage`, `job` | **take a `catalog` argument** (done, default: the shim) | take a `catalog` argument, no default |
| `judge.packaged_prompts()` and the default of `LlmJudges` | read the library's files | removed; `prompts` is required; tests use synthetic prompts |
| `agentic-eval prompts ...` | **takes `--catalog <module>:<attribute>`** (done); without it the shim's nine prompts; `export` needs `--dir` with it | `--catalog` required |
| `profile/hashes.py` | knows `hr.answerer` and `hr.facts` | reads the group from the profile (section 7) |
| `langfuse_judge` (evaluators from `hr.judge.*`) | in the library | with the judge prompts, in the Judge application |

The steps, in order, each with the tests of the repositories that it touches: (1) **done 2026-12-02** (`tests/test_prompts_catalog.py`):
add the catalog argument to the machinery and keep a compatibility shim that builds the old nine-prompt catalog; (2) give each application its catalog and files, and switch its code to
them; (3) make `LlmJudges(prompts)` required and change the library's tests to synthetic prompts; (4) remove the shim, the global catalog
and the files; (5) move `langfuse_judge`. The profile, the manifests and the hashes of runs already made do not change: names, versions
and hashes stay the same strings.

## 9. Publish, check, export

```bash
set -a; . ~/.hr-eval-test.env; set +a          # LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY
agentic-eval prompts publish                   # create what is missing or differs; labels production and staging
agentic-eval prompts check [--label staging]   # same / differs / missing per prompt; exit 1 on any drift
agentic-eval prompts export [--dir DIR]        # overwrite the packaged copies with the managed version of the label
```

Today these work on the nine prompts without more arguments; in the target state each needs `--catalog` (section 2). `publish` creates a
new version only when the managed `production` text or config differs from the copy, so running it twice changes nothing. `check` is the
drift check between the copies and the `production` versions. After people edit a prompt in Langfuse, run `check`, then `export`, review
the diff in git, and release: the next image carries the edit as its fallback. Output lists names, states and versions, never text.

## 10. Checked against the real Langfuse

2026-12-01, project `poc` of the shared instance (`scripts/prompts_smoke.py`): the nine prompts were published (version 1, labels
`production` and `staging`, configs as above); each was fetched by label and by version, passed the compatibility check, and had the
hash of the packaged copy; a second `publish` created nothing; `check` said `same` for all nine. An edit, a wrong `config`, a copy used
while Langfuse is down, and a pin are tested against the fake Langfuse and in the two job apps.

## 11. Decided: judge prompts in two places

Open since 2026-11-30: a Langfuse evaluator (story 21) keeps its own copy of the judge prompt, so a judge prompt could live in two
places. **Decision (to confirm with the owner of the prompts):** the managed prompt `hr.judge.<name>` is the one source, owned by the
Judge application. The Langfuse evaluator's prompt is made from it by the setup command (`agentic-eval langfuse-judge setup`), which
records the managed version and hash in the evaluator's description, and `agentic-eval langfuse-judge check` compares them. A person
edits the managed prompt, never the evaluator.
