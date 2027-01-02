//! Dyalith OpenAI-compatible HTTP/SSE server, DSML tool streaming, prompt guard, and WebUI.

pub mod prompt_guard;
#[cfg(all(feature = "nvidia-sm70", feature = "nvidia-sm5x-sm6x"))]
pub mod qwen35_pascal_server;
pub mod qwen35_server;
pub mod qwen35moe_server;
pub mod server;
#[cfg(all(feature = "nvidia-sm70", feature = "nvidia-sm120"))]
pub mod sm120_server;
pub(crate) mod telemetry;
pub mod tool_stream_parser;
pub mod webui;
