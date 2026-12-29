# DeskBuddy architecture

## Modern session path (#7/#8)

```mermaid
flowchart TD
    UI["Explicit chat/interactive CLI"] --> Compose["Settings-based composition"]
    Robot["Existing robot poll + ACK"] --> Adapter["TranscriptReplyAdapter"]
    Adapter --> Core["DeskBuddyOrchestrator"]
    Compose --> Core
    Core --> State["Bounded immutable per-session state"]
    Core --> Chat["ChatModel protocol"]
    Chat --> Local["Local OpenAI-compatible HTTP"]
    Chat --> Cloud["Explicit cloud OpenAI"]
    Core -. opt-in .-> Seams["Memory, vision, tool-data, embodiment protocols"]
    Core --> Adapter
    Adapter --> Reply["Existing reply speech command"]
```

The typed core owns generation, context assembly, committed user/assistant
pairs, cancellation and provider lifetime. It is independent of the legacy
GUI, Torch, hardware SDKs and model weights. Each explicit session creates
one lazy provider; no automatic fallback, global API key or model download.
The modern persona is configuration, not model-generation code. Both provider
streaming and nonstreaming paths publish only a complete successful turn.

Robot integration is deliberately limited to the existing authenticated
transcript poll/ACK and reply speech commands. The adapter maps that reply
to one speech command after commit; it does not enable extra embodiment,
tools, camera, memory or wire capabilities. The diagnostic and offline
bootstrap remain separate entry points.

The retained GUI tiers are routed through `legacy_adapter.legacy_reply`.
Legacy helpers bind explicit callback dependencies and no longer import
BotCortex. Their mutable model lifecycle and old model-specific logic remain
behind the legacy path; migration of individual classifier/vision models,
durable modern memory and real hardware qualification are separate work.
Legacy cloud requests use a lazily constructed instance-based SDK adapter on
the worker; the old classifier model IDs stay explicit, with no silent
replacement. See [setup](docs/setup.md) for commands and configuration.

## Retained legacy application (historical view)

```mermaid
graph TD
    User["User"] -- "Speaks to Picoh" --> Picoh_HW["Picoh Hardware (Physical Robot)"]
    Picoh_HW -- "Audio Stream" --> buddy1_py["buddy1.py (Picoh Interface & Local Server)"]
    Picoh_HW -- "Camera Stream (for VQA)" --> buddy1_py
    buddy1_py -- "Controls Motors & Speaker" --> Picoh_HW
    buddy1_py -- "Transcribed Text (via Whisper STT)" --> robot_client_py["robot_client.py (Client for buddy1.py)"]
    robot_client_py -- "Text & Commands" --> buddy1_py
    robot_client_py -- "Receives Text from/Sends Commands to buddy1.py" --> start_bot_py["start_bot.py (Main Application Entry & UI)"]
    start_bot_py -- "User Input/Mode Selection" --> User
    start_bot_py -- "Text for Processing" --> BotCortex_py["BotCortex.py (Core Logic & Model Management)"]
    BotCortex_py -- "Response Text" --> start_bot_py
    BotCortex_py -- "Uses Utility Functions" --> helpers_py["helpers.py (Utility Functions)"]
    BotCortex_py -- "Manages/Accesses" --> AI_Models["AI Models (Local/Cloud)"]
    AI_Models -- "Inference Results" --> BotCortex_py
    BotCortex_py -- "API Calls for Inference" --> External_Services["External Services (e.g., OpenAI API)"]
    External_Services -- "Inference Results" --> BotCortex_py
    BotCortex_py -- "Accesses Knowledge Base" --> question_file_json["question_file.json (Knowledge Base)"]
    BotCortex_py -- "Image Data (for VQA)" --> helpers_py
    helpers_py -- "Image Data for VQA" --> AI_Models
    BotCortex_py -- "Potential Interaction for Advanced Dialogue" --> dialogue_management_py["dialogue_management.py (Advanced Dialogue Research)"]
    helpers_py -- "Potential Interaction for Advanced Dialogue/Training" --> dialogue_management_py

    subgraph Picoh_HW ["Picoh Hardware (Physical Robot)"]
        direction LR
        Mic["Microphone"]
        Speaker["Speaker"]
        Camera["Camera"]
        Motors["Motors"]
    end

    subgraph buddy1_py ["buddy1.py (Picoh Interface & Local Server)"]
        direction TB
        TCP_Server["TCP Server"]
        Audio_IO["Audio I/O (Whisper STT)"]
        HW_Interface["Picoh Hardware Interface"]
    end

    subgraph BotCortex_py ["BotCortex.py (Core Logic & Model Management)"]
        direction TB
        ConversationManager["Conversation History Management"]
        ContextManager["Context Handling"]
        ResponseGenerator["Response Generation"]
        ModelOrchestrator["AI Model Orchestration"]
    end

    style User fill:#f9f,stroke:#333,stroke-width:2px
    style Picoh_HW fill:#lightgrey,stroke:#333,stroke-width:2px
    style buddy1_py fill:#lightblue,stroke:#333,stroke-width:2px
    style robot_client_py fill:#cyan,stroke:#333,stroke-width:2px
    style start_bot_py fill:#lightgreen,stroke:#333,stroke-width:2px
    style BotCortex_py fill:#orange,stroke:#333,stroke-width:2px
    style helpers_py fill:#yellow,stroke:#333,stroke-width:2px
    style AI_Models fill:#800080,stroke:#333,stroke-width:2px,color:white
    style External_Services fill:#red,stroke:#333,stroke-width:2px,color:white
    style question_file_json fill:#pink,stroke:#333,stroke-width:2px
    style dialogue_management_py fill:#beige,stroke:#333,stroke-width:2px
```
