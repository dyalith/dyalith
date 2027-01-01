//! Dyalith configuration, JSON serialization, and resource budget planner.

pub mod maya_config;
pub mod profile;

pub use maya_config::{default_brain_dir, parse_focus_file_spec};
