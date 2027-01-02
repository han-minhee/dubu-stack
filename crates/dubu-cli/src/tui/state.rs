use std::collections::VecDeque;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use dubu_core::core::{ClusterStackConfig, DubuConfig, SsdOffloadMode};
use dubu_dist::dist::net::Usb4Interface;
use ratatui::layout::Rect;
use unicode_width::UnicodeWidthStr;

use crate::cmd::models_matrix::{ModelVariant, is_uncensored};
use crate::fit::{FitVerdict, HardwareSnapshot, ModelAssessment};
use crate::server_client::{ChatStreamEvent, ChatTurn, LiveServerStatus, format_turn_stats};
use crate::tui::palette::{PaletteAction, PaletteState};
use crate::tui::telemetry::HostTelemetry;

const LOG_CAP: usize = 500;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Tab {
    Overview,
    Models,
    Chat,
    Cluster,
    Logs,
}

impl Tab {
    pub(crate) const ALL: [Tab; 5] = [
        Tab::Overview,
        Tab::Models,
        Tab::Chat,
        Tab::Cluster,
        Tab::Logs,
    ];

    pub(crate) fn index(self) -> usize {
        match self {
            Tab::Overview => 0,
            Tab::Models => 1,
            Tab::Chat => 2,
            Tab::Cluster => 3,
            Tab::Logs => 4,
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Tab::Overview => "Overview",
            Tab::Models => "Models",
            Tab::Chat => "Chat",
            Tab::Cluster => "Cluster",
            Tab::Logs => "Logs",
        }
    }

    pub(crate) fn label(self) -> String {
        format!(" {} {} ", self.index() + 1, self.title())
    }

    pub(crate) fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    pub(crate) fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
    }

    pub(crate) fn hit_test(col: u16) -> Option<Self> {
        let mut x = 0u16;
        for tab in Self::ALL {
            let w = UnicodeWidthStr::width(tab.label().as_str()) as u16;
            if col >= x && col < x + w {
                return Some(tab);
            }
            x = x.saturating_add(w + 1);
        }
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum ModelFilter {
    All,
    Installed,
    Fits,
    Uncensored,
    Standard,
    Media,
}

impl ModelFilter {
    pub(crate) const ALL: [ModelFilter; 6] = [
        ModelFilter::All,
        ModelFilter::Installed,
        ModelFilter::Fits,
        ModelFilter::Uncensored,
        ModelFilter::Standard,
        ModelFilter::Media,
    ];

    pub(crate) fn cycle(self) -> Self {
        let idx = Self::ALL.iter().position(|f| *f == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            ModelFilter::All => "All",
            ModelFilter::Installed => "Installed",
            ModelFilter::Fits => "Fits",
            ModelFilter::Uncensored => "Uncensored",
            ModelFilter::Standard => "Standard",
            ModelFilter::Media => "Media",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum LogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Clone, Debug)]
pub(crate) struct LogEntry {
    pub tick: u64,
    pub level: LogLevel,
    pub message: String,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum LogFilter {
    All,
    Info,
    Issues,
}

impl LogFilter {
    pub(crate) fn cycle(self) -> Self {
        match self {
            LogFilter::All => LogFilter::Info,
            LogFilter::Info => LogFilter::Issues,
            LogFilter::Issues => LogFilter::All,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            LogFilter::All => "All",
            LogFilter::Info => "Info",
            LogFilter::Issues => "Warn/Err",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ClusterSnapshot {
    pub mode: String,
    pub transport: String,
    pub rank: usize,
    pub world_size: usize,
    pub profile: Option<String>,
    pub bootstrap: String,
    pub wire_dtype: String,
    pub layer_split: Option<Vec<usize>>,
    pub usb4_links: Vec<Usb4Interface>,
}

impl ClusterSnapshot {
    pub(crate) fn from_config(cfg: &ClusterStackConfig, usb4_links: Vec<Usb4Interface>) -> Self {
        Self {
            mode: cfg.mode.clone(),
            transport: cfg.transport.clone(),
            rank: cfg.rank,
            world_size: cfg.world_size,
            profile: cfg.profile.clone(),
            bootstrap: cfg.bootstrap.clone(),
            wire_dtype: cfg.wire_dtype.clone(),
            layer_split: cfg.layer_split.clone(),
            usb4_links,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum InputMode {
    Normal,
    Search,
    ChatInput,
    ConfirmDelete(String),
    PullCustom,
    Settings,
}

#[derive(Clone, Debug)]
pub(crate) struct Toast {
    pub message: String,
    pub is_error: bool,
    pub expires_at_tick: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct UiChatMessage {
    pub role: String,
    pub reasoning: String,
    pub content: String,
    pub meta: Option<String>,
    pub is_error: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct SettingItem {
    pub key: &'static str,
    pub label: &'static str,
    pub options: &'static [&'static str],
    pub value: String,
    pub summary: &'static str,
}

impl SettingItem {
    pub(crate) fn from_config(stack: &DubuConfig) -> Vec<Self> {
        vec![
            Self {
                key: "ssd.offload",
                label: "SSD offload",
                options: &["auto", "always", "off"],
                value: stack.ssd.mode.as_str().to_owned(),
                summary: "Controls lookup-table streaming (Engram / PLE).",
            },
            Self {
                key: "engine.kv_dtype",
                label: "KV cache dtype",
                options: &["auto", "f16", "q8", "q4", "k4v3", "k4v2"],
                value: stack.engine.kv_dtype.clone(),
                summary: "Precision of paged attention KV cache (auto picks q8 on UMA GPUs).",
            },
            Self {
                key: "engine.ctx",
                label: "Context window",
                options: &["4096", "8192", "16384", "32768", "65536", "131072"],
                value: stack.engine.ctx.to_string(),
                summary: "Maximum sequence length allocated per model.",
            },
            Self {
                key: "npu.mode",
                label: "NPU offload",
                options: &["auto", "off", "draft", "prefill", "hybrid", "eco"],
                value: stack.npu.mode.as_str().to_owned(),
                summary: "Strategy for routing prefill or drafting to an on-die NPU.",
            },
            Self {
                key: "memory.policy",
                label: "Memory policy",
                options: &["auto", "waterfall", "fast-zone-first", "volatile-only"],
                value: stack.memory.policy.as_str().to_owned(),
                summary: "How tensors spill across fast RAM, slow RAM, and NVMe tiers.",
            },
            Self {
                key: "server.reasoning",
                label: "Default thinking",
                options: &["false", "true"],
                value: stack.server.reasoning.to_string(),
                summary: "Enable native reasoning mode by default for chat requests.",
            },
            Self {
                key: "runtime.backend",
                label: "Compute backend",
                options: &[
                    "auto",
                    "hip",
                    "metal-native",
                    "wgpu",
                    "vulkan",
                    "dx12",
                    "cuda",
                    "cpu",
                ],
                value: stack.runtime.backend.clone(),
                summary: "Preferred GPU/CPU execution backend (takes effect on restart).",
            },
        ]
    }

    pub(crate) fn value_description(&self) -> &'static str {
        match (self.key, self.value.as_str()) {
            ("ssd.offload", "auto") => SsdOffloadMode::Auto.description(),
            ("ssd.offload", "always") => SsdOffloadMode::Always.description(),
            ("ssd.offload", "off") => SsdOffloadMode::Off.description(),
            ("engine.kv_dtype", "auto") => "Auto-select q8 where supported, else f16",
            ("engine.kv_dtype", "f16") => "Uncompressed FP16 KV cache (highest precision/RAM)",
            ("engine.kv_dtype", "q8") => "8-bit quantized KV cache (~2x smaller than f16)",
            ("engine.kv_dtype", "q4") => "4-bit rotated KV cache (~4x smaller than f16)",
            ("engine.kv_dtype", "k4v3") => "Asymmetric 4-bit K / 3-bit V rotated KV cache",
            ("engine.kv_dtype", "k4v2") => "Asymmetric 4-bit K / 2-bit V (max context)",
            ("npu.mode", "auto") => "Offload only when calibrated speedup >= 10%",
            ("npu.mode", "off") => "Disable NPU probing and offload completely",
            ("npu.mode", "draft") => "Run speculative drafting on NPU while GPU verifies",
            ("npu.mode", "prefill") => "Route large prefill GEMMs to NPU",
            ("npu.mode", "hybrid") => "Concurrent NPU drafting + prefill offload",
            ("npu.mode", "eco") => "Prefer NPU to reduce power and heat",
            ("memory.policy", "auto") => "Fast-zone-first on Flex Mode RAM, else waterfall",
            ("memory.policy", "waterfall") => "Fill tiers strictly fastest to slowest",
            ("memory.policy", "fast-zone-first") => "Reserve fast interleaved RAM for hot weights",
            ("memory.policy", "volatile-only") => "Never spill to non-volatile storage tiers",
            ("server.reasoning", "false") => "Reasoning off unless requested per chat turn",
            ("server.reasoning", "true") => "Reasoning enabled by default on supported models",
            _ => self.summary,
        }
    }

    pub(crate) fn step(&mut self, forward: bool) -> String {
        let len = self.options.len();
        let cur = self
            .options
            .iter()
            .position(|o| o.eq_ignore_ascii_case(&self.value))
            .unwrap_or(0);
        let next = if forward {
            (cur + 1) % len
        } else {
            (cur + len - 1) % len
        };
        self.value = self.options[next].to_owned();
        self.value.clone()
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Action {
    Refresh,
    PullModel(String),
    RemoveModel(String),
    LoadModel(String),
    UnloadModel(String),
    SleepModel(String),
    WakeModel(String),
    BenchModel(String),
    StartLocalServer(String),
    StopLocalServer,
    UpdateSetting {
        key: String,
        value: String,
    },
    SendChat {
        model: String,
        messages: Vec<ChatTurn>,
        enable_thinking: Option<bool>,
    },
    CancelChat,
    Quit,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum ModelPrimaryAction {
    OpenChat,
    LoadOnServer,
    StartServer,
    Pull,
}

pub(crate) fn model_variant(m: &ModelAssessment) -> ModelVariant {
    if m.kind == "image"
        || m.kind == "video"
        || m.kind == "tts"
        || m.kind == "stt"
        || m.kind == "media"
    {
        ModelVariant::Media
    } else if is_uncensored(&m.id, &m.source) {
        ModelVariant::Uncensored
    } else {
        ModelVariant::Standard
    }
}

pub(crate) struct AppState {
    pub tab: Tab,
    pub running: bool,
    pub show_help: bool,
    pub palette: Option<PaletteState>,
    pub input_mode: InputMode,
    pub hardware: HardwareSnapshot,
    pub telemetry: HostTelemetry,
    pub cluster: ClusterSnapshot,
    pub server: LiveServerStatus,
    pub catalog_label: String,
    pub models: Vec<ModelAssessment>,
    pub home_selected: usize,
    pub selected_model: usize,
    pub model_filter: ModelFilter,
    pub search_query: String,
    pub pull_input: String,
    pub chat_messages: Vec<UiChatMessage>,
    pub chat_input: String,
    pub chat_cursor: usize,
    pub chat_model: Option<String>,
    pub chat_streaming: bool,
    pub chat_stream_start_tick: Option<u64>,
    pub chat_reasoning: Option<bool>,
    pub show_reasoning: bool,
    pub last_chat_stats: Option<String>,
    pub chat_scroll_from_bottom: u16,
    pub logs: VecDeque<LogEntry>,
    pub log_filter: LogFilter,
    pub log_scroll: u16,
    pub help_scroll: u16,
    pub settings: Vec<SettingItem>,
    pub selected_setting: usize,
    pub pulling_model: Option<String>,
    pub benching_model: Option<String>,
    pub managed_server_pid: Option<u32>,
    pub toast: Option<Toast>,
    pub tick: u64,
    pub models_table_area: Rect,
    pub models_filter_area: Rect,
    pub home_table_area: Rect,
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map_or(s.len(), |(byte_idx, _)| byte_idx)
}

impl AppState {
    pub(crate) fn new(
        hardware: HardwareSnapshot,
        server: LiveServerStatus,
        catalog_label: String,
        models: Vec<ModelAssessment>,
        cluster: ClusterSnapshot,
        settings: Vec<SettingItem>,
    ) -> Self {
        let chat_model = server
            .models
            .iter()
            .find(|m| m.state == "loaded")
            .or_else(|| server.models.first())
            .map(|m| m.id.clone());
        let mut state = Self {
            tab: Tab::Overview,
            running: true,
            show_help: false,
            palette: None,
            input_mode: InputMode::Normal,
            hardware,
            telemetry: HostTelemetry::default(),
            cluster,
            server,
            catalog_label,
            models,
            home_selected: 0,
            selected_model: 0,
            model_filter: ModelFilter::All,
            search_query: String::new(),
            pull_input: String::new(),
            chat_messages: Vec::new(),
            chat_input: String::new(),
            chat_cursor: 0,
            chat_model,
            chat_streaming: false,
            chat_stream_start_tick: None,
            chat_reasoning: None,
            show_reasoning: true,
            last_chat_stats: None,
            chat_scroll_from_bottom: 0,
            logs: VecDeque::new(),
            log_filter: LogFilter::All,
            log_scroll: 0,
            help_scroll: 0,
            settings,
            selected_setting: 0,
            pulling_model: None,
            benching_model: None,
            managed_server_pid: None,
            toast: None,
            tick: 0,
            models_table_area: Rect::default(),
            models_filter_area: Rect::default(),
            home_table_area: Rect::default(),
        };
        state.push_log(
            LogLevel::Info,
            format!(
                "Initialized on {} ({}, {:.1} GiB usable)",
                state.hardware.adapter, state.hardware.backend, state.hardware.allocatable_gib
            ),
        );
        state
    }

    pub(crate) fn push_log(&mut self, level: LogLevel, message: impl Into<String>) {
        if self.logs.len() >= LOG_CAP {
            self.logs.pop_front();
        }
        self.logs.push_back(LogEntry {
            tick: self.tick,
            level,
            message: message.into(),
        });
    }

    pub(crate) fn filtered_logs(&self) -> Vec<&LogEntry> {
        self.logs
            .iter()
            .filter(|e| match self.log_filter {
                LogFilter::All => true,
                LogFilter::Info => e.level == LogLevel::Info,
                LogFilter::Issues => matches!(e.level, LogLevel::Warn | LogLevel::Error),
            })
            .collect()
    }

    pub(crate) fn ssd_offload_label(&self) -> &str {
        self.settings
            .iter()
            .find(|s| s.key == "ssd.offload")
            .map_or("auto", |s| s.value.as_str())
    }

    pub(crate) fn kv_cache_usage(&self) -> Option<(u64, u64)> {
        self.server
            .models
            .iter()
            .find(|m| Some(&m.id) == self.chat_model.as_ref())
            .or_else(|| self.server.models.first())
            .and_then(|m| match (m.kv_used_blocks, m.kv_max_blocks) {
                (Some(u), Some(max)) if max > 0 => Some((u, max)),
                _ => None,
            })
    }

    pub(crate) fn set_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        let message = msg.into();
        let ttl = if is_error { 32 } else { 16 };
        self.push_log(
            if is_error {
                LogLevel::Error
            } else {
                LogLevel::Info
            },
            message.clone(),
        );
        self.toast = Some(Toast {
            message,
            is_error,
            expires_at_tick: self.tick.saturating_add(ttl),
        });
    }

    pub(crate) fn on_tick(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        if let Some(ref toast) = self.toast
            && self.tick >= toast.expires_at_tick
        {
            self.toast = None;
        }
    }

    fn switch_tab(&mut self, tab: Tab) {
        self.tab = tab;
        if tab == Tab::Chat {
            self.input_mode = InputMode::ChatInput;
        } else if matches!(
            self.input_mode,
            InputMode::ChatInput | InputMode::Search | InputMode::Settings
        ) {
            self.input_mode = InputMode::Normal;
        }
        self.clear_info_toast();
    }

    fn trigger_model_primary(&mut self, m: &ModelAssessment) -> Option<Action> {
        let id = m.id.clone();
        match self.model_primary_action(m) {
            ModelPrimaryAction::OpenChat => {
                self.chat_model = Some(id);
                self.switch_tab(Tab::Chat);
                None
            }
            ModelPrimaryAction::LoadOnServer => Some(Action::LoadModel(id)),
            ModelPrimaryAction::StartServer => Some(Action::StartLocalServer(id)),
            ModelPrimaryAction::Pull => Some(Action::PullModel(id)),
        }
    }

    fn trigger_home_primary(&mut self) -> Option<Action> {
        if let Some(m) = self.models.get(self.home_selected).cloned() {
            return self.trigger_model_primary(&m);
        }
        let (m, _) = self.spotlight_model()?;
        let cloned = m.clone();
        self.trigger_model_primary(&cloned)
    }

    fn clear_info_toast(&mut self) {
        if let Some(ref toast) = self.toast
            && !toast.is_error
        {
            self.toast = None;
        }
    }

    pub(crate) fn filtered_models(&self) -> Vec<&ModelAssessment> {
        let query = self.search_query.trim().to_ascii_lowercase();
        self.models
            .iter()
            .filter(|m| {
                let variant = model_variant(m);
                match self.model_filter {
                    ModelFilter::All => true,
                    ModelFilter::Installed => m.installed || m.loaded,
                    ModelFilter::Fits => !matches!(m.verdict, FitVerdict::DoesNotFit { .. }),
                    ModelFilter::Uncensored => variant == ModelVariant::Uncensored,
                    ModelFilter::Standard => variant == ModelVariant::Standard,
                    ModelFilter::Media => variant == ModelVariant::Media,
                }
            })
            .filter(|m| {
                query.is_empty()
                    || m.id.to_ascii_lowercase().contains(&query)
                    || m.source.to_ascii_lowercase().contains(&query)
                    || m.kind.to_ascii_lowercase().contains(&query)
            })
            .collect()
    }

    pub(crate) fn selected_model_assessment(&self) -> Option<&ModelAssessment> {
        let filtered = self.filtered_models();
        if filtered.is_empty() {
            None
        } else {
            Some(filtered[self.selected_model.min(filtered.len() - 1)])
        }
    }

    pub(crate) fn clamp_selection(&mut self) {
        let len = self.filtered_models().len();
        if len == 0 {
            self.selected_model = 0;
        } else if self.selected_model >= len {
            self.selected_model = len - 1;
        }
        if self.models.is_empty() {
            self.home_selected = 0;
        } else if self.home_selected >= self.models.len() {
            self.home_selected = self.models.len() - 1;
        }
    }

    pub(crate) fn model_primary_action(&self, m: &ModelAssessment) -> ModelPrimaryAction {
        let on_server = self.server.models.iter().any(|lm| lm.id == m.id);
        if m.loaded && self.server.reachable {
            ModelPrimaryAction::OpenChat
        } else if !m.installed && !on_server {
            ModelPrimaryAction::Pull
        } else if self.server.reachable && on_server {
            ModelPrimaryAction::LoadOnServer
        } else if m.installed {
            ModelPrimaryAction::StartServer
        } else {
            ModelPrimaryAction::Pull
        }
    }

    pub(crate) fn apply_server_status(&mut self, status: LiveServerStatus) {
        let prev_reachable = self.server.reachable;
        if status.reachable != prev_reachable {
            self.push_log(
                if status.reachable {
                    LogLevel::Info
                } else {
                    LogLevel::Warn
                },
                if status.reachable {
                    format!("Server online at {}", status.url)
                } else {
                    format!("Server offline ({})", status.url)
                },
            );
        }
        for m in &mut self.models {
            m.loaded = status
                .models
                .iter()
                .any(|live| live.id == m.id && live.state == "loaded");
        }
        if self.chat_model.is_none()
            || !status
                .models
                .iter()
                .any(|m| Some(&m.id) == self.chat_model.as_ref())
        {
            self.chat_model = status
                .models
                .iter()
                .find(|m| m.state == "loaded")
                .or_else(|| status.models.first())
                .map(|m| m.id.clone());
        }
        self.server = status;
    }

    pub(crate) fn spotlight_model(&self) -> Option<(&ModelAssessment, bool)> {
        if let Some(active) = self.models.iter().find(|m| m.loaded) {
            return Some((active, true));
        }
        self.models
            .iter()
            .find(|m| m.recommended)
            .or_else(|| self.models.first())
            .map(|m| (m, false))
    }

    pub(crate) fn recommended_model(&self) -> Option<&ModelAssessment> {
        self.models
            .iter()
            .find(|m| m.recommended)
            .or_else(|| self.models.first())
    }

    pub(crate) fn apply_chat_event(&mut self, event: ChatStreamEvent) {
        match event {
            ChatStreamEvent::Reasoning(chunk) => {
                if let Some(last) = self.chat_messages.last_mut()
                    && last.role == "assistant"
                {
                    last.reasoning.push_str(&chunk);
                }
            }
            ChatStreamEvent::Content(chunk) => {
                if let Some(last) = self.chat_messages.last_mut()
                    && last.role == "assistant"
                {
                    last.content.push_str(&chunk);
                }
            }
            ChatStreamEvent::Done {
                tokens,
                elapsed_ms,
                usage,
            } => {
                self.chat_streaming = false;
                self.chat_stream_start_tick = None;
                let summary = format_turn_stats(tokens, elapsed_ms, usage.as_ref());
                self.last_chat_stats = Some(summary.clone());
                self.push_log(LogLevel::Info, format!("Chat turn done: {summary}"));
                if let Some(last) = self.chat_messages.last_mut()
                    && last.role == "assistant"
                {
                    last.meta = Some(summary);
                }
            }
            ChatStreamEvent::Error(err) => {
                self.chat_streaming = false;
                self.chat_stream_start_tick = None;
                if let Some(last) = self.chat_messages.last_mut()
                    && last.role == "assistant"
                {
                    last.is_error = true;
                    if last.content.is_empty() {
                        last.content = format!("[error] {err}");
                    }
                }
                self.set_toast(err, true);
            }
        }
    }

    fn installed_server_model(&self) -> Option<String> {
        self.selected_model_assessment()
            .filter(|m| m.installed)
            .map(|m| m.id.clone())
            .or_else(|| {
                self.models
                    .iter()
                    .find(|m| m.installed)
                    .map(|m| m.id.clone())
            })
    }

    fn trigger_start_or_stop_server(&mut self) -> Option<Action> {
        if self.managed_server_pid.is_some() {
            return Some(Action::StopLocalServer);
        }
        if let Some(model) = self.installed_server_model() {
            Some(Action::StartLocalServer(model))
        } else {
            let rec = self
                .recommended_model()
                .map(|m| m.id.as_str())
                .unwrap_or("qwen3-0.6b");
            self.set_toast(
                format!("No model installed yet. Press p to pull {rec} first."),
                true,
            );
            None
        }
    }

    fn cycle_chat_model(&mut self) {
        if self.server.models.len() <= 1 {
            self.set_toast("Only one server model available", false);
            return;
        }
        let current_idx = self
            .chat_model
            .as_ref()
            .and_then(|id| self.server.models.iter().position(|m| &m.id == id))
            .unwrap_or(0);
        let next = &self.server.models[(current_idx + 1) % self.server.models.len()];
        let next_id = next.id.clone();
        self.chat_model = Some(next_id.clone());
        self.set_toast(format!("Chat model: {next_id}"), false);
    }

    pub(crate) fn chat_cursor_byte(&self) -> usize {
        char_to_byte_idx(&self.chat_input, self.chat_cursor)
    }

    pub(crate) fn cycle_reasoning_mode(&mut self) {
        self.chat_reasoning = match self.chat_reasoning {
            None => Some(true),
            Some(true) => Some(false),
            Some(false) => None,
        };
        let label = match self.chat_reasoning {
            None => "auto (server default)",
            Some(true) => "on",
            Some(false) => "off",
        };
        self.set_toast(format!("Thinking: {label}"), false);
    }

    fn notify_quantize_hint(&mut self) {
        if let Some(m) = self.selected_model_assessment() {
            let tier = &self.hardware.size_tier;
            let cmd = format!("dubu quantize {} --size {tier} --recipe dynamic-hq", m.id);
            self.set_toast(format!("Run: {cmd}"), false);
        } else {
            self.set_toast("Select a model first", true);
        }
    }

    fn handle_chat_slash(&mut self, cmd: &str) -> bool {
        let mut parts = cmd.split_whitespace();
        match parts.next().unwrap_or("") {
            "clear" => {
                self.chat_messages.clear();
                self.chat_scroll_from_bottom = 0;
                self.set_toast("Chat cleared", false);
                true
            }
            "help" | "h" => {
                self.show_help = true;
                self.help_scroll = 0;
                true
            }
            "think" => {
                match parts.next() {
                    Some("on") | Some("true") | Some("1") => {
                        self.chat_reasoning = Some(true);
                        self.set_toast("Thinking: on", false);
                    }
                    Some("off") | Some("false") | Some("0") => {
                        self.chat_reasoning = Some(false);
                        self.set_toast("Thinking: off", false);
                    }
                    Some("auto") | Some("default") => {
                        self.chat_reasoning = None;
                        self.set_toast("Thinking: auto (server default)", false);
                    }
                    None => self.cycle_reasoning_mode(),
                    Some(other) => {
                        self.set_toast(
                            format!("Unknown /think '{other}' (use on, off, or auto)"),
                            true,
                        );
                    }
                }
                true
            }
            "model" | "models" => {
                if let Some(id) = parts.next() {
                    self.chat_model = Some(id.to_owned());
                    self.set_toast(format!("Chat model: {id}"), false);
                } else {
                    self.cycle_chat_model();
                }
                true
            }
            _ => false,
        }
    }

    pub(crate) fn handle_mouse(&mut self, mouse: MouseEvent, _area: Rect) -> Option<Action> {
        if self.palette.is_some() || self.input_mode == InputMode::Settings {
            return None;
        }
        if self.show_help {
            match mouse.kind {
                MouseEventKind::ScrollUp => {
                    self.help_scroll = self.help_scroll.saturating_sub(2);
                }
                MouseEventKind::ScrollDown => {
                    self.help_scroll = self.help_scroll.saturating_add(2);
                }
                _ => {}
            }
            return None;
        }
        if matches!(
            self.input_mode,
            InputMode::ConfirmDelete(_) | InputMode::PullCustom
        ) {
            return None;
        }

        match mouse.kind {
            MouseEventKind::Down(MouseButton::Left) if mouse.row == 1 => {
                if let Some(tab) = Tab::hit_test(mouse.column) {
                    self.switch_tab(tab);
                }
            }
            MouseEventKind::Down(MouseButton::Left)
                if self.tab == Tab::Models
                    && self.models_filter_area.height > 0
                    && mouse.row == self.models_filter_area.y =>
            {
                let mut x = self.models_filter_area.x.saturating_add(1);
                for filter in ModelFilter::ALL {
                    let pill_w = (filter.label().len() + 2) as u16;
                    if mouse.column >= x && mouse.column < x + pill_w {
                        self.model_filter = filter;
                        self.selected_model = 0;
                        break;
                    }
                    x = x.saturating_add(pill_w + 1);
                }
            }
            MouseEventKind::Down(MouseButton::Left)
                if self.tab == Tab::Models
                    && self.models_table_area.height > 3
                    && mouse.row >= self.models_table_area.y + 2
                    && mouse.row < self.models_table_area.y + self.models_table_area.height - 1
                    && mouse.column >= self.models_table_area.x
                    && mouse.column < self.models_table_area.x + self.models_table_area.width =>
            {
                let rel = usize::from(mouse.row - (self.models_table_area.y + 2));
                let len = self.filtered_models().len();
                if rel < len {
                    self.selected_model = rel;
                }
            }
            MouseEventKind::Down(MouseButton::Left)
                if self.tab == Tab::Overview
                    && self.home_table_area.height > 3
                    && mouse.row >= self.home_table_area.y + 2
                    && mouse.row < self.home_table_area.y + self.home_table_area.height - 1
                    && mouse.column >= self.home_table_area.x
                    && mouse.column < self.home_table_area.x + self.home_table_area.width =>
            {
                let rel = usize::from(mouse.row - (self.home_table_area.y + 2));
                if rel < self.models.len() {
                    self.home_selected = rel;
                }
            }
            MouseEventKind::ScrollUp => match self.tab {
                Tab::Overview => {
                    self.home_selected = self.home_selected.saturating_sub(1);
                }
                Tab::Models => {
                    self.selected_model = self.selected_model.saturating_sub(1);
                }
                Tab::Chat => {
                    self.chat_scroll_from_bottom = self.chat_scroll_from_bottom.saturating_add(2);
                }
                Tab::Cluster => {}
                Tab::Logs => {
                    self.log_scroll = self.log_scroll.saturating_add(2);
                }
            },
            MouseEventKind::ScrollDown => match self.tab {
                Tab::Overview => {
                    if !self.models.is_empty() {
                        self.home_selected = (self.home_selected + 1).min(self.models.len() - 1);
                    }
                }
                Tab::Models => {
                    let len = self.filtered_models().len();
                    if len > 0 {
                        self.selected_model = (self.selected_model + 1).min(len - 1);
                    }
                }
                Tab::Chat => {
                    self.chat_scroll_from_bottom = self.chat_scroll_from_bottom.saturating_sub(2);
                }
                Tab::Cluster => {}
                Tab::Logs => {
                    self.log_scroll = self.log_scroll.saturating_sub(2);
                }
            },
            _ => {}
        }
        None
    }

    pub(crate) fn handle_key(&mut self, key: KeyEvent) -> Option<Action> {
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            if self.chat_streaming {
                self.chat_streaming = false;
                self.chat_stream_start_tick = None;
                return Some(Action::CancelChat);
            }
            self.running = false;
            return Some(Action::Quit);
        }

        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('k') {
            if self.palette.is_some() {
                self.palette = None;
            } else {
                self.show_help = false;
                self.palette = Some(PaletteState::new());
            }
            return None;
        }

        if let Some(mut palette) = self.palette.take() {
            match key.code {
                KeyCode::Esc => return None,
                KeyCode::Up => {
                    palette.move_up();
                    self.palette = Some(palette);
                    return None;
                }
                KeyCode::Down => {
                    palette.move_down();
                    self.palette = Some(palette);
                    return None;
                }
                KeyCode::Backspace => {
                    palette.pop_char();
                    self.palette = Some(palette);
                    return None;
                }
                KeyCode::Enter => {
                    if let Some(action) = palette.selected_action() {
                        return self.run_palette_action(action);
                    }
                    return None;
                }
                KeyCode::Char(ch) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    palette.push_char(ch);
                    self.palette = Some(palette);
                    return None;
                }
                _ => {
                    self.palette = Some(palette);
                    return None;
                }
            }
        }

        if self.show_help {
            match key.code {
                KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Enter => {
                    self.show_help = false;
                    self.help_scroll = 0;
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    self.help_scroll = self.help_scroll.saturating_add(1);
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.help_scroll = self.help_scroll.saturating_sub(1);
                }
                _ => {}
            }
            return None;
        }

        if !matches!(
            self.input_mode,
            InputMode::ConfirmDelete(_) | InputMode::PullCustom
        ) {
            let alt_tab = if key.modifiers.contains(KeyModifiers::ALT) {
                match key.code {
                    KeyCode::Char('1') => Some(Tab::Overview),
                    KeyCode::Char('2') => Some(Tab::Models),
                    KeyCode::Char('3') => Some(Tab::Chat),
                    KeyCode::Char('4') => Some(Tab::Cluster),
                    KeyCode::Char('5') => Some(Tab::Logs),
                    _ => None,
                }
            } else {
                match key.code {
                    KeyCode::F(1) => Some(Tab::Overview),
                    KeyCode::F(2) => Some(Tab::Models),
                    KeyCode::F(3) => Some(Tab::Chat),
                    KeyCode::F(4) => Some(Tab::Cluster),
                    KeyCode::F(5) => Some(Tab::Logs),
                    _ => None,
                }
            };
            if let Some(tab) = alt_tab {
                self.switch_tab(tab);
                return None;
            }
        }

        match self.input_mode.clone() {
            InputMode::Settings => match key.code {
                KeyCode::Esc | KeyCode::Char('S') | KeyCode::Char('q') => {
                    self.input_mode = InputMode::Normal;
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    if !self.settings.is_empty() {
                        self.selected_setting =
                            (self.selected_setting + 1).min(self.settings.len() - 1);
                    }
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    self.selected_setting = self.selected_setting.saturating_sub(1);
                }
                KeyCode::Enter | KeyCode::Char(' ') | KeyCode::Right | KeyCode::Char('l') => {
                    if let Some(item) = self.settings.get_mut(self.selected_setting) {
                        let key = item.key.to_owned();
                        let value = item.step(true);
                        return Some(Action::UpdateSetting { key, value });
                    }
                }
                KeyCode::Left | KeyCode::Char('h') => {
                    if let Some(item) = self.settings.get_mut(self.selected_setting) {
                        let key = item.key.to_owned();
                        let value = item.step(false);
                        return Some(Action::UpdateSetting { key, value });
                    }
                }
                _ => {}
            },
            InputMode::ConfirmDelete(id) => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') | KeyCode::Enter => {
                    self.input_mode = InputMode::Normal;
                    return Some(Action::RemoveModel(id));
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    self.input_mode = InputMode::Normal;
                    self.set_toast("Delete cancelled", false);
                }
                _ => {}
            },
            InputMode::PullCustom => match key.code {
                KeyCode::Esc => {
                    self.input_mode = InputMode::Normal;
                    self.pull_input.clear();
                }
                KeyCode::Backspace => {
                    self.pull_input.pop();
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.pull_input.clear();
                }
                KeyCode::Enter => {
                    let target = self.pull_input.trim().to_owned();
                    self.pull_input.clear();
                    self.input_mode = InputMode::Normal;
                    if !target.is_empty() {
                        return Some(Action::PullModel(target));
                    }
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.pull_input.push(c);
                }
                _ => {}
            },
            InputMode::Search => match key.code {
                KeyCode::Esc => {
                    self.input_mode = InputMode::Normal;
                    self.search_query.clear();
                    self.clamp_selection();
                }
                KeyCode::Enter => {
                    self.input_mode = InputMode::Normal;
                }
                KeyCode::Backspace => {
                    self.search_query.pop();
                    self.clamp_selection();
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.search_query.push(c);
                    self.clamp_selection();
                }
                _ => {}
            },
            InputMode::ChatInput => match key.code {
                KeyCode::Esc => {
                    if self.chat_streaming {
                        self.chat_streaming = false;
                        self.chat_stream_start_tick = None;
                        return Some(Action::CancelChat);
                    }
                    self.input_mode = InputMode::Normal;
                }
                KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.chat_input.clear();
                    self.chat_cursor = 0;
                }
                KeyCode::Left => {
                    self.chat_cursor = self.chat_cursor.saturating_sub(1);
                }
                KeyCode::Right => {
                    let len = self.chat_input.chars().count();
                    self.chat_cursor = (self.chat_cursor + 1).min(len);
                }
                KeyCode::Home => {
                    self.chat_cursor = 0;
                }
                KeyCode::End => {
                    self.chat_cursor = self.chat_input.chars().count();
                }
                KeyCode::Backspace => {
                    if self.chat_cursor > 0 {
                        let start = char_to_byte_idx(&self.chat_input, self.chat_cursor - 1);
                        let end = char_to_byte_idx(&self.chat_input, self.chat_cursor);
                        self.chat_input.drain(start..end);
                        self.chat_cursor -= 1;
                    }
                }
                KeyCode::Delete => {
                    let len = self.chat_input.chars().count();
                    if self.chat_cursor < len {
                        let start = char_to_byte_idx(&self.chat_input, self.chat_cursor);
                        let end = char_to_byte_idx(&self.chat_input, self.chat_cursor + 1);
                        self.chat_input.drain(start..end);
                    }
                }
                KeyCode::Enter => {
                    let prompt = self.chat_input.trim().to_owned();
                    if prompt.is_empty() || self.chat_streaming {
                        return None;
                    }
                    if let Some(cmd) = prompt.strip_prefix('/')
                        && self.handle_chat_slash(cmd)
                    {
                        self.chat_input.clear();
                        self.chat_cursor = 0;
                        return None;
                    }
                    let Some(model) = self
                        .chat_model
                        .clone()
                        .or_else(|| self.server.models.first().map(|m| m.id.clone()))
                    else {
                        self.set_toast(
                            "No active server model. Press Esc then s to start local server.",
                            true,
                        );
                        return None;
                    };
                    self.chat_input.clear();
                    self.chat_cursor = 0;
                    self.chat_scroll_from_bottom = 0;
                    self.chat_messages.push(UiChatMessage {
                        role: "user".to_owned(),
                        reasoning: String::new(),
                        content: prompt,
                        meta: None,
                        is_error: false,
                    });
                    let messages: Vec<ChatTurn> = self
                        .chat_messages
                        .iter()
                        .filter(|m| !m.is_error && !m.content.trim().is_empty())
                        .map(|m| ChatTurn {
                            role: m.role.clone(),
                            content: m.content.clone(),
                        })
                        .collect();
                    self.chat_messages.push(UiChatMessage {
                        role: "assistant".to_owned(),
                        reasoning: String::new(),
                        content: String::new(),
                        meta: None,
                        is_error: false,
                    });
                    self.chat_streaming = true;
                    self.chat_stream_start_tick = Some(self.tick);
                    return Some(Action::SendChat {
                        model,
                        messages,
                        enable_thinking: self.chat_reasoning,
                    });
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    let byte_idx = char_to_byte_idx(&self.chat_input, self.chat_cursor);
                    self.chat_input.insert(byte_idx, c);
                    self.chat_cursor += 1;
                }
                _ => {}
            },
            InputMode::Normal => {
                match key.code {
                    KeyCode::Char('q') => {
                        self.running = false;
                        return Some(Action::Quit);
                    }
                    KeyCode::Char('?') => {
                        self.show_help = true;
                        self.help_scroll = 0;
                        return None;
                    }
                    KeyCode::Char('S') => {
                        self.input_mode = InputMode::Settings;
                        return None;
                    }
                    KeyCode::Char('1') => {
                        self.switch_tab(Tab::Overview);
                        return None;
                    }
                    KeyCode::Char('2') => {
                        self.switch_tab(Tab::Models);
                        return None;
                    }
                    KeyCode::Char('3') => {
                        self.switch_tab(Tab::Chat);
                        return None;
                    }
                    KeyCode::Char('4') => {
                        self.switch_tab(Tab::Cluster);
                        return None;
                    }
                    KeyCode::Char('5') => {
                        self.switch_tab(Tab::Logs);
                        return None;
                    }
                    KeyCode::Tab => {
                        self.switch_tab(self.tab.next());
                        return None;
                    }
                    KeyCode::BackTab => {
                        self.switch_tab(self.tab.prev());
                        return None;
                    }
                    KeyCode::Char('r') => return Some(Action::Refresh),
                    _ => {}
                }

                match self.tab {
                    Tab::Overview => match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.home_selected = self.home_selected.saturating_sub(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            if !self.models.is_empty() {
                                self.home_selected =
                                    (self.home_selected + 1).min(self.models.len() - 1);
                            }
                        }
                        KeyCode::Enter => return self.trigger_home_primary(),
                        KeyCode::Char('p') => {
                            if let Some(m) = self
                                .models
                                .get(self.home_selected)
                                .or_else(|| self.recommended_model())
                            {
                                return Some(Action::PullModel(m.id.clone()));
                            }
                        }
                        KeyCode::Char('s') => return self.trigger_start_or_stop_server(),
                        KeyCode::Char('c') => self.switch_tab(Tab::Chat),
                        KeyCode::Char('m') => self.switch_tab(Tab::Models),
                        _ => {}
                    },
                    Tab::Models => match key.code {
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.selected_model = self.selected_model.saturating_sub(1);
                            self.clear_info_toast();
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            let len = self.filtered_models().len();
                            if len > 0 {
                                self.selected_model = (self.selected_model + 1).min(len - 1);
                            }
                            self.clear_info_toast();
                        }
                        KeyCode::Char('f') => {
                            self.model_filter = self.model_filter.cycle();
                            self.selected_model = 0;
                        }
                        KeyCode::Char('/') => {
                            self.input_mode = InputMode::Search;
                        }
                        KeyCode::Char('P') => {
                            self.pull_input.clear();
                            self.input_mode = InputMode::PullCustom;
                        }
                        KeyCode::Esc => {
                            if !self.search_query.is_empty() {
                                self.search_query.clear();
                                self.clamp_selection();
                            }
                        }
                        KeyCode::Char('p') => {
                            if let Some(m) = self.selected_model_assessment() {
                                return Some(Action::PullModel(m.id.clone()));
                            }
                        }
                        KeyCode::Char('b') => {
                            if let Some(m) = self.selected_model_assessment() {
                                return Some(Action::BenchModel(m.id.clone()));
                            }
                        }
                        KeyCode::Char('Q') => self.notify_quantize_hint(),
                        KeyCode::Char('d') | KeyCode::Delete => {
                            if let Some(m) = self.selected_model_assessment()
                                && m.installed
                            {
                                self.input_mode = InputMode::ConfirmDelete(m.id.clone());
                            }
                        }
                        KeyCode::Enter | KeyCode::Char('l') => {
                            if let Some(m) = self.selected_model_assessment().cloned() {
                                return self.trigger_model_primary(&m);
                            }
                        }
                        KeyCode::Char('u') => {
                            if let Some(m) = self.selected_model_assessment()
                                && m.loaded
                                && self.server.reachable
                            {
                                return Some(Action::UnloadModel(m.id.clone()));
                            }
                        }
                        KeyCode::Char('s') => return self.trigger_start_or_stop_server(),
                        _ => {}
                    },
                    Tab::Chat => match key.code {
                        KeyCode::Char('i') | KeyCode::Enter => {
                            self.input_mode = InputMode::ChatInput;
                        }
                        KeyCode::Char('m') => self.cycle_chat_model(),
                        KeyCode::Char('t') => self.cycle_reasoning_mode(),
                        KeyCode::Char('h') => {
                            self.show_reasoning = !self.show_reasoning;
                            self.set_toast(
                                if self.show_reasoning {
                                    "Reasoning display: shown"
                                } else {
                                    "Reasoning display: collapsed"
                                },
                                false,
                            );
                        }
                        KeyCode::Char('s') => return self.trigger_start_or_stop_server(),
                        KeyCode::Char('x') => {
                            self.chat_messages.clear();
                            self.chat_scroll_from_bottom = 0;
                            self.set_toast("Chat cleared", false);
                        }
                        KeyCode::Esc => {
                            if self.chat_streaming {
                                self.chat_streaming = false;
                                self.chat_stream_start_tick = None;
                                return Some(Action::CancelChat);
                            }
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.chat_scroll_from_bottom =
                                self.chat_scroll_from_bottom.saturating_add(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            self.chat_scroll_from_bottom =
                                self.chat_scroll_from_bottom.saturating_sub(1);
                        }
                        KeyCode::PageUp => {
                            self.chat_scroll_from_bottom =
                                self.chat_scroll_from_bottom.saturating_add(6);
                        }
                        KeyCode::PageDown => {
                            self.chat_scroll_from_bottom =
                                self.chat_scroll_from_bottom.saturating_sub(6);
                        }
                        KeyCode::End | KeyCode::Char('G') => {
                            self.chat_scroll_from_bottom = 0;
                        }
                        _ => {}
                    },
                    Tab::Cluster => {
                        if key.code == KeyCode::Char('s') {
                            return self.trigger_start_or_stop_server();
                        }
                    }
                    Tab::Logs => match key.code {
                        KeyCode::Char('f') => {
                            self.log_filter = self.log_filter.cycle();
                            self.log_scroll = 0;
                        }
                        KeyCode::Char('x') => {
                            self.logs.clear();
                            self.log_scroll = 0;
                            self.set_toast("Logs cleared", false);
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.log_scroll = self.log_scroll.saturating_add(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            self.log_scroll = self.log_scroll.saturating_sub(1);
                        }
                        KeyCode::PageUp => {
                            self.log_scroll = self.log_scroll.saturating_add(8);
                        }
                        KeyCode::PageDown => {
                            self.log_scroll = self.log_scroll.saturating_sub(8);
                        }
                        KeyCode::End | KeyCode::Char('G') => {
                            self.log_scroll = 0;
                        }
                        _ => {}
                    },
                }
            }
        }
        None
    }

    fn run_palette_action(&mut self, action: PaletteAction) -> Option<Action> {
        match action {
            PaletteAction::SwitchOverview => {
                self.switch_tab(Tab::Overview);
                None
            }
            PaletteAction::SwitchModels => {
                self.switch_tab(Tab::Models);
                None
            }
            PaletteAction::SwitchChat => {
                self.switch_tab(Tab::Chat);
                None
            }
            PaletteAction::SwitchCluster => {
                self.switch_tab(Tab::Cluster);
                None
            }
            PaletteAction::SwitchLogs => {
                self.switch_tab(Tab::Logs);
                None
            }
            PaletteAction::OpenSettings => {
                self.input_mode = InputMode::Settings;
                None
            }
            PaletteAction::Refresh => Some(Action::Refresh),
            PaletteAction::PullModel => {
                self.pull_input.clear();
                self.input_mode = InputMode::PullCustom;
                None
            }
            PaletteAction::ToggleServer => {
                if self.managed_server_pid.is_some() {
                    Some(Action::StopLocalServer)
                } else {
                    let target = self
                        .chat_model
                        .clone()
                        .or_else(|| {
                            self.models
                                .iter()
                                .find(|m| m.installed)
                                .map(|m| m.id.clone())
                        })
                        .unwrap_or_else(|| "qwen3-0.6b".to_owned());
                    Some(Action::StartLocalServer(target))
                }
            }
            PaletteAction::BenchSelected => {
                if let Some(m) = self
                    .selected_model_assessment()
                    .or_else(|| self.recommended_model())
                {
                    Some(Action::BenchModel(m.id.clone()))
                } else {
                    self.set_toast("No model available to benchmark", true);
                    None
                }
            }
            PaletteAction::QuantizeHint => {
                self.notify_quantize_hint();
                None
            }
            PaletteAction::ToggleReasoning => {
                self.cycle_reasoning_mode();
                None
            }
            PaletteAction::SleepLoaded => {
                if let Some(m) = self.server.models.iter().find(|m| m.state == "loaded") {
                    Some(Action::SleepModel(m.id.clone()))
                } else {
                    self.set_toast("No loaded model to sleep", true);
                    None
                }
            }
            PaletteAction::WakeLoaded => {
                if let Some(m) = self.server.models.iter().find(|m| m.state == "sleeping") {
                    Some(Action::WakeModel(m.id.clone()))
                } else if let Some(m) = self.server.models.first() {
                    Some(Action::WakeModel(m.id.clone()))
                } else {
                    self.set_toast("No server model to wake", true);
                    None
                }
            }
            PaletteAction::OpenHelp => {
                self.show_help = true;
                self.help_scroll = 0;
                None
            }
            PaletteAction::Quit => {
                self.running = false;
                Some(Action::Quit)
            }
        }
    }
}
