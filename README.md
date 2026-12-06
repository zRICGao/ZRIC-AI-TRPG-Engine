# Apertus Mundus

The application starts from `main.py` in the repository root.

The root runtime now includes model-assisted state interpretation, state queries,
three-valued logical conditions, versioned rules and evidence-backed Wiki records.
See [State reasoning architecture and API](docs/STATE_REASONING.md) for configuration,
commit semantics, operating limits and offline tests.

A persistent narrative roleplaying workbench built with Apertus. A game master can
explore candidate outcomes, expand a selected branch, and commit changes to a shared
world with teams, maps, character identities, scoped knowledge and versioned saves.

Team: Apertus Mundus.

## WHY APERTUS MUNDUS

Inspired by the Apertus open model, Apertus Mundus aims to make AI-driven
roleplaying a persistent world that a game master can run and shape. Player
choices have consequences beyond the next paragraph: characters remember events,
teams occupy real locations, and rules connect narrative decisions to world state.

The workbench brings scene authoring, branching simulation and session management
together. The GM explores possible outcomes and chooses what becomes part of the
story; confirmed changes carry forward through entities, maps, knowledge and saves.

The UI design draws inspiration from the
[official Hack Apertus website](https://hackapertus.ch/). Navy navigation, ivory
reading surfaces and red action accents bring technical clarity to a workbench
with the character of a narrative atlas.

## 💡 What It Can Do

- **Branching AI simulation:** Turn a player action into 2–4 candidate outcomes.
  Stream the selected branch's full narrative, then commit its HP/SAN, inventory,
  entity and map changes after preparation and expansion succeed.
- **Apertus generation and configurable decisions:** Use Apertus for narrative
  generation and NPC dialogue. Configure a separate decision provider and its
  fallback path in Model Settings, including smaller Apertus or local Kev decisions
  backed by the main Apertus service.
- **Three-level memory:** Combine a short-term workspace of up to 10 recent records
  within a context budget, entity profiles and memories, and retrievable long-term
  memory. Older working records are archived with summaries and their source text.
- **RAG and Encyclopedia:** Import worldbuilding and rule material, retrieve
  relevant passages during simulation, and maintain Encyclopedia entries with
  source revisions. Knowledge can be public, GM-only or scoped to a party.
- **NPC emotions and Persona:** Track trust, fear and irritation, configure
  breakpoint reactions, and give NPCs personality types, quirks and memories that
  inform their responses and conversations.
- **Spatial maps:** Connect rooms and passages to scenes, track party and entity
  locations, and use spatial context during simulation. Selected branches can
  discover or create locations and apply validated movement.
- **Triggers:** Combine `scene`, `item`, `stat` and `ai` conditions with `hard`
  navigation, `soft` prompts or `passive` effects to orchestrate story events.
- **Multiple team timelines:** Run parties in one shared world with separate
  scenes, locations and scoped memories, then merge timelines when their stories
  reconnect.
- **Further investigation:** Stream additional detail about the current scene
  through Investigate Further and retain it in the scene history used for reports.
- **Live updates and device access:** Push scene, investigation and BGM state over
  WebSocket, pair devices through the connection page, and synchronize saved world
  changes. The separate `phone.html` interface presents NPC contacts and dialogue
  as phone conversations.
- **Versioned saves and session reports:** Save world snapshots with characters,
  timelines, maps, memories, knowledge and existing embeddings. Generate incremental
  narrative reports from recorded scenes and download them as Markdown.

## Core Architecture

The application code lives in the repository root. The frontend and Python modules below
form one narrative workbench: `main.py` assembles the FastAPI application, AI modules
prepare possible outcomes, and the world engine commits the chosen outcome. These
are logical responsibilities within the application, not separate backend services.

```mermaid
flowchart TD
    UI["index.html, phone.html, connect.html and frontend modules"]
    MAIN["main.py: application entry point and router wiring"]
    AI["agent.py + agent_operations.py: context and generation"]
    PREP["selected_branches.py + npc_review.py: candidate preparation"]
    COMMIT["scene_service.py + engine.py: validated scene commits"]
    WORLD["world.py: stable identities, typed state and events"]
    DOMAIN["entity_service.py, teams.py, map.py, spatial.py and trigger.py"]
    MEMORY["memory_service.py: working and long-term memory"]
    KNOWLEDGE["knowledge.py, rag.py and reranking.py: scoped retrieval"]
    WIKI["wiki_compiler.py + wiki_jobs.py: derived Encyclopedia pages"]
    PROVIDERS["providers.py: model calls and typed decision fallback"]
    DB["database.py: shared SQLite connections and transactions"]

    UI -->|"Commands and streamed responses"| MAIN
    MAIN --> AI
    MAIN --> COMMIT
    MAIN --> DOMAIN
    AI -->|"Prepare selected candidate"| PREP
    AI -->|"Build context"| MEMORY
    AI -->|"Retrieve permitted knowledge"| KNOWLEDGE
    AI --> PROVIDERS
    PREP --> PROVIDERS
    COMMIT --> WORLD
    COMMIT --> DOMAIN
    COMMIT --> MEMORY
    COMMIT -->|"Enqueue knowledge work"| WIKI
    WIKI --> KNOWLEDGE
    WIKI --> PROVIDERS
    WORLD --> DB
    DOMAIN --> DB
    MEMORY --> DB
    KNOWLEDGE --> DB
```

### Module Responsibilities

| Area | Main source modules | Responsibility |
| --- | --- | --- |
| Browser and API boundary | `index.html`, `phone.html`, `connect.html`, `frontend_api.js`, `frontend_sync.js` | GM interaction, NPC conversations, device access, HTTP requests, SSE consumption and revision-based refresh. |
| Application assembly | `main.py`, `config_api.py`, `device_link.py` | Initialize the world database, configure modules, mount routers, expose settings and handle device pairing and live player updates. |
| AI orchestration | `agent.py`, `agent_operations.py`, `inference_contracts.py`, `model_output.py` | Gather authoritative context, route actions, constrain candidate summaries and stream rendered prose. |
| Candidate preparation | `selected_branches.py`, `npc_review.py`, `map_review.py` | Prepare only the selected draft, resolve NPC identities and additions, and review proposed map changes before expansion. |
| Operation coordination | `summary_operations.py`, `expansion_operations.py` | Track request keys, cache completed results and lease in-flight work to avoid concurrent duplicate generation. |
| World commits | `scene_service.py`, `engine.py`, `world.py`, `database.py` | Validate branch effects and world versions, apply changes transactionally, maintain stable entity IDs and record confirmed events. |
| Domain rules | `entity_service.py`, `teams.py`, `map.py`, `spatial.py`, `map_effects.py`, `trigger.py` | Manage entities, party timelines, room topology, movement and trigger conditions and effects. |
| Memory and retrieval | `memory_service.py`, `knowledge.py`, `rag.py`, `reranking.py` | Maintain working and archived memories, enforce knowledge visibility, and retrieve and rerank relevant context. |
| Encyclopedia | `encyclopedia_api.py`, `wiki_compiler.py`, `wiki_jobs.py`, `wiki_service.py` | Edit source material, track revisions and provenance, and compile derived pages through background jobs. |
| Providers and saves | `providers.py`, `decision_contracts.py`, `runtime_config.py`, `campaigns.py` | Configure model access, validate typed decision formats, apply provider fallback, and save or restore world snapshots. |

`entity.py`, `timeline.py` and `memory.py` are compatibility entry points that
re-export the implementations in `entity_service.py`, `teams.py` and
`memory_service.py` respectively.

### Main Simulation Path

1. **Generate candidates:** `/api/ai/dynamic-options/stream` enters through
   `agent.py`. `agent_operations.py` builds scene, party, entity, spatial and scoped
   knowledge context, calls the model and validates 2–4 summaries. Candidate nodes
   and pending effects are saved as drafts; their proposed world effects are not
   applied.
2. **Prepare the selection:** `/api/ai/prepare-branch` delegates to
   `selected_branches.py`. NPC and spatial review resolve the chosen draft against
   the current world, with GM input when required.
3. **Expand the narrative:** `/api/ai/expand-branch/stream` streams prose through
   `agent_operations.py` and `model_output.py`. `expansion_operations.py` coordinates
   the request. The result is saved on the draft without committing world events,
   memories or trigger effects.
4. **Commit the outcome:** `/api/game/commit-scene` enters `scene_service.py` and
   delegates generated branches to `engine.py`. A transaction applies validated
   effects through the world and domain modules, records the event and updates
   memories and scene history. Request keys and world-state checks prevent repeated
   or stale application; memory maintenance and Encyclopedia compilation follow
   confirmed changes.

## ✨ How to Use

### 1. Load a Campaign

Start the application using the [quick start instructions](#quick-start), then open
http://localhost:8000/index.html. Choose an entry under **Campaigns and Saves** and
click **Load Campaign and Start**. **Model Settings** lets you configure and test
the saved generation, decision and retrieval connections.

The included examples provide different starting points:

- **Mist Harbor Lighthouse - Public Demo:** A fictional lighthouse investigation.
- **Blank Campaign:** An opening scene for authoring your own world.
- **Limmat — The Forbidden River:** A hidden-world student adventure in Zurich
  with two teams, authored rules, maps and reference material.

Use these as demonstrations or starting points for your own campaigns.

### 2. Run a Simulation

Select a scene from **Scene Directory** or **Node Graph**. Under **Player Actions &
Dynamic Simulation**, describe the player's action and click **Run Simulation**.
The AI generates 2–4 candidate summaries whose proposed consequences can include
HP/SAN changes, items gained or lost, movement, and new characters or entities.

Choose a branch to continue. The workbench prepares that candidate, asks for NPC
review when needed, and streams its expanded narrative. After expansion succeeds,
it commits the selected scene and its world changes together. Generating candidate
summaries alone does not apply their proposed consequences. If a request needs
clarification, resolve it before continuing.

### 3. Manage World Resources

Use the workbench's task groups to keep the session and its reference material
connected:

- **Session Host:** Open **Timeline** to create parties, assign their scenes and
  members, run independent simulations, inspect their memories or merge timelines.
  Open **Map** to edit rooms and passages and inspect party and entity positions.
- **World Information:** Use **Entities** for the world entity registry,
  **Encyclopedia** for source material and compiled knowledge, **Memory Stream**
  for session history, and **World Settings** for the campaign's foundation.
- **Rule Orchestration:** Configure **Triggers**, or use **Edit Scenes and
  Branches** to author scenes and their choices.

Click **Investigate Further** on a scene to expand its details. Use **Connect
Device** to open the connection page and, when LAN access is enabled, pair a phone
using a QR link. Choose the responsive GM workbench or the separate NPC
communication interface. Connected workbenches share saved world changes; local
drafts remain on their device.

### 4. Save and Resume

Under **Session Host**, click **Save Game**. Choose **Overwrite Current Save**
when a save is active, or **Create New Save** and enter a name for a separate
snapshot. To resume, select that save under **Campaigns and Saves** on the launch
screen and load it.

Saves are stored as `campaigns/<save-name>/campaign.json` under the configured
campaigns directory. The versioned snapshot includes scenes, characters, entities,
timelines, maps, triggers, memories, knowledge records and existing embeddings.
Loading restores this state and refreshes the retrieval cache. Rebuild embeddings
if you change the embedding model.

### 5. Generate a Session Report

Under **Session Host**, open **Session Report** and click **Generate Epic Session
Report**. The engine turns recorded scene snapshots, player actions and further
investigation details into a Markdown narrative chapter. Review the result, then
click **Download Markdown Document**.

Reports normally cover new scene records since the previous successful generation.
When there are no new records, the interface offers regeneration. Each generated
report is also written to the server's configured reports directory (`battle_report/`
by default). These Markdown files are stored separately from game saves.

## Quick start

### Run Python directly

Install the dependencies and copy `.env.example` to `.env`. Set the Apertus
endpoint and any credentials needed by the model and retrieval services.

```sh
python -m pip install -r requirements.txt
python main.py
```

The launcher opens the workbench in your browser. On Windows, you can also run
`启动 Apertus Mundus.cmd`. To try the bundled lighthouse scenario, copy
`data/demo/` to `campaigns/demo/` and load it under **Campaigns and Saves**.

### Run Docker Compose

Use `make run-remote` to run the app and its three local helper services
against an external Apertus endpoint. Copy `.env.docker.example` to
`.env.docker` and set `LLM_NAME`, `LLM_BASE_URL` and, if required,
`LLM_API_KEY`.

Use `make run` for local Apertus v1.5 8B with an NVIDIA GPU and the NVIDIA
Container Toolkit. Request access to [Apertus v1.5 8B][apertus-8b] on Hugging
Face and export a read token as `HF_TOKEN` before running the target for the
first time. This target prepares the model cache and starts the local model and
the three CPU helper services. Initial setup requires network access and
sufficient disk, RAM, and VRAM for the models.

Docker serves the workbench at <http://localhost:8000/index.html> and seeds the
CC0 lighthouse scenario on a fresh volume. Use `make stop` to stop the
containers and keep the volume. See the [Docker guide](docs/DOCKER.md) for
configuration and validation commands.

## Documentation

- [Docker guide](docs/DOCKER.md)
- [State reasoning](docs/STATE_REASONING.md)
- [State reasoning benchmark](docs/STATE_REASONING_BENCHMARK.md)
- [Deployment and architecture report (October 2026)](technical_report.md)
- [Lighthouse demo licence](data/demo/LICENSE.md)

Source code: [Apache-2.0](LICENSE). Model weights retain their upstream licences.

[apertus-8b]: https://huggingface.co/swiss-ai/Apertus-v1.5-8B
