# @logician/wire

Shared wire protocol types for logician sessions and collaboration.

## Overview

This package provides the canonical types for messages, events, sessions, and frames used across all logician packages. It draws inspiration from the [oh-my-pi wire protocol](https://github.com/can1357/oh-my-pi) to ensure consistency across the OMP ecosystem.

## Types

### Messages
- `UserMessage` — User-initiated conversation messages
- `DeveloperMessage` — System/developer messages
- `AssistantMessage` — Model responses (with content blocks)
- `ToolResultMessage` — Tool execution results
- `WireMessage` — Union of all message types

### Content Blocks
- `TextContent` — Plain text
- `ImageContent` — Images with data URL
- `ThinkingContent` — Model reasoning/thinking
- `RedactedThinkingContent` — Redacted thinking
- `ToolCallContent` — Tool call information

### Session Entries
- `MessageEntry` — Persisted messages
- `CustomMessageEntry` — Tool/hook-injected messages
- `CompactionEntry` — Context compaction records
- `BranchSummaryEntry` — Branch recovery records
- `ModelChangeEntry` — Model switch records
- `ThinkingLevelChangeEntry` — Thinking level changes

### Events
- `AgentEvent` — Live session events (lifecycle, turns, messages, tools, etc.)

### Frames
- `GuestFrame` — Guest-to-host communication
- `HostFrame` — Host-to-guest communication
- `WireFrame` — Union of all frames

## Usage

```typescript
import type { WireMessage, AgentEvent, SessionEntry } from "@logician/wire";

// Use types in your code
const message: WireMessage = { role: "user", content: "Hello" };
```

## Dependencies

None. This is a pure types package.
