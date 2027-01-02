//! Dyalith configuration, JSON serialization, and resource budget planner.

pub mod maya_config;
pub mod profile;
pub mod residency_planner;

pub use maya_config::{default_brain_dir, parse_focus_file_spec};
pub use residency_planner::{
    compute_ddr_cpu_thread_cap, plan_residency, plan_residency_from_config, ModelFootprint,
    ResidencyHardwareProfile, ResidencyPlan, ResidencyStrategy,
};
