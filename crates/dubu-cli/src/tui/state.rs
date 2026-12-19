use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use unicode_width::UnicodeWidthStr;

use crate::fit::{FitVerdict, HardwareSnapshot, ModelAssessment};
use crate::server_client::{ChatStreamEvent, ChatTurn, LiveServerStatus};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum Tab {
    Overview,
    Models,
    Chat,
    Hardware,
    Config,
}

impl Tab {
    pub(crate) const ALL: [Tab; 5] = [
        Tab::Overview,
        Tab::Models,
        Tab::Chat,
        Tab::Hardware,
        Tab::Config,
    ];

    pub(crate) fn index(self) -> usize {
        match self {
            Tab::Overview => 0,
            Tab::Models => 1,
            Tab::Chat => 2,
            Tab::Hardware => 3,
            Tab::Config => 4,
        }
    }

    pub(crate) fn title(self) -> &'static str {
        match self {
            Tab::Overview => "Overview",
            Tab::Models => "Models",
            Tab::Chat => "Chat",
            Tab::Hardware => "Hardware",
            Tab::Config => "Config",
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
            x = x.saturating_add(w + 1); // 1-column spacer between tabs
        }
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum ModelFilter {
    All,
    Installed,
    Fits,
    Catalog,
}

impl ModelFilter {
    pub(crate) fn cycle(self) -> Self {
        match self {
            ModelFilter::All => ModelFilter::Installed,
            ModelFilter::Installed => ModelFilter::Fits,
            ModelFilter::Fits => ModelFilter::Catalog,
            ModelFilter::Catalog => ModelFilter::All,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            ModelFilter::All => "All",
            ModelFilter::Installed => "Installed",
            ModelFilter::Fits => "Fits",
            ModelFilter::Catalog => "Catalog",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum InputMode {
    Normal,
    Search,
    ChatInput,
    ConfirmDelete(String),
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

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum Action {
    Refresh,
    PullModel(String),
    RemoveModel(String),
    LoadModel(String),
    UnloadModel(String),
    StartLocalServer(String),
    StopLocalServer,
    SendChat {
        model: String,
        messages: Vec<ChatTurn>,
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

pub(crate) struct AppState {
    pub tab: Tab,
    pub running: bool,
    pub show_help: bool,
    pub input_mode: InputMode,
    pub hardware: HardwareSnapshot,
    pub server: LiveServerStatus,
    pub models: Vec<ModelAssessment>,
    pub selected_model: usize,
    pub model_filter: ModelFilter,
    pub search_query: String,
    pub chat_messages: Vec<UiChatMessage>,
    pub chat_input: String,
    pub chat_cursor: usize,
    pub chat_model: Option<String>,
    pub chat_streaming: bool,
    pub chat_scroll_from_bottom: u16,
    pub hardware_scroll: u16,
    pub config_scroll: u16,
    pub help_scroll: u16,
    pub pulling_model: Option<String>,
    pub managed_server_pid: Option<u32>,
    pub stack_summary: Vec<(String, Vec<(String, String)>)>,
    pub hardware_sections: Vec<(String, Vec<(String, String)>)>,
    pub toast: Option<Toast>,
    pub tick: u64,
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
        models: Vec<ModelAssessment>,
        stack_summary: Vec<(String, Vec<(String, String)>)>,
        hardware_sections: Vec<(String, Vec<(String, String)>)>,
    ) -> Self {
        let chat_model = server
            .models
            .iter()
            .find(|m| m.state == "loaded")
            .or_else(|| server.models.first())
            .map(|m| m.id.clone());
        Self {
            tab: Tab::Overview,
            running: true,
            show_help: false,
            input_mode: InputMode::Normal,
            hardware,
            server,
            models,
            selected_model: 0,
            model_filter: ModelFilter::All,
            search_query: String::new(),
            chat_messages: Vec::new(),
            chat_input: String::new(),
            chat_cursor: 0,
            chat_model,
            chat_streaming: false,
            chat_scroll_from_bottom: 0,
            hardware_scroll: 0,
            config_scroll: 0,
            help_scroll: 0,
            pulling_model: None,
            managed_server_pid: None,
            stack_summary,
            hardware_sections,
            toast: None,
            tick: 0,
        }
    }

    pub(crate) fn set_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        let ttl = if is_error { 32 } else { 16 };
        self.toast = Some(Toast {
            message: msg.into(),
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
            .filter(|m| match self.model_filter {
                ModelFilter::All => true,
                ModelFilter::Installed => m.installed || m.loaded,
                ModelFilter::Fits => !matches!(m.verdict, FitVerdict::DoesNotFit { .. }),
                ModelFilter::Catalog => !m.installed,
            })
            .filter(|m| {
                query.is_empty()
                    || m.id.to_ascii_lowercase().contains(&query)
                    || m.source.to_ascii_lowercase().contains(&query)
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
            ChatStreamEvent::Done { tokens, elapsed_ms } => {
                self.chat_streaming = false;
                let tps = if elapsed_ms > 0 {
                    tokens as f64 / (elapsed_ms as f64 / 1000.0)
                } else {
                    0.0
                };
                if let Some(last) = self.chat_messages.last_mut()
                    && last.role == "assistant"
                {
                    last.meta = Some(format!(
                        "{tokens} chunks · {elapsed_ms} ms · {tps:.1} tok/s"
                    ));
                }
            }
            ChatStreamEvent::Error(err) => {
                self.chat_streaming = false;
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

    pub(crate) fn handle_mouse(&mut self, mouse: MouseEvent, _area: Rect) -> Option<Action> {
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

        match mouse.kind {
            MouseEventKind::Down(crossterm::event::MouseButton::Left)
                if mouse.row == 1 && self.input_mode == InputMode::Normal =>
            {
                if let Some(tab) = Tab::hit_test(mouse.column) {
                    self.tab = tab;
                    self.clear_info_toast();
                }
            }
            MouseEventKind::ScrollUp => match self.tab {
                Tab::Models => {
                    self.selected_model = self.selected_model.saturating_sub(1);
                }
                Tab::Chat => {
                    self.chat_scroll_from_bottom = self.chat_scroll_from_bottom.saturating_add(2);
                }
                Tab::Hardware => {
                    self.hardware_scroll = self.hardware_scroll.saturating_sub(2);
                }
                Tab::Config => {
                    self.config_scroll = self.config_scroll.saturating_sub(2);
                }
                Tab::Overview => {}
            },
            MouseEventKind::ScrollDown => match self.tab {
                Tab::Models => {
                    let len = self.filtered_models().len();
                    if len > 0 {
                        self.selected_model = (self.selected_model + 1).min(len - 1);
                    }
                }
                Tab::Chat => {
                    self.chat_scroll_from_bottom = self.chat_scroll_from_bottom.saturating_sub(2);
                }
                Tab::Hardware => {
                    self.hardware_scroll = self.hardware_scroll.saturating_add(2);
                }
                Tab::Config => {
                    self.config_scroll = self.config_scroll.saturating_add(2);
                }
                Tab::Overview => {}
            },
            _ => {}
        }
        None
    }

    pub(crate) fn handle_key(&mut self, key: KeyEvent) -> Option<Action> {
        // Always allow Ctrl+C to cancel stream or quit cleanly.
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            if self.chat_streaming {
                self.chat_streaming = false;
                return Some(Action::CancelChat);
            }
            self.running = false;
            return Some(Action::Quit);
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

        match self.input_mode.clone() {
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
                    let Some(model) = self
                        .chat_model
                        .clone()
                        .or_else(|| self.server.models.first().map(|m| m.id.clone()))
                    else {
                        self.set_toast(
                            "No active server model. Press s to start local server.",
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
                    return Some(Action::SendChat { model, messages });
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    let byte_idx = char_to_byte_idx(&self.chat_input, self.chat_cursor);
                    self.chat_input.insert(byte_idx, c);
                    self.chat_cursor += 1;
                }
                _ => {}
            },
            InputMode::Normal => {
                // Global keys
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
                    KeyCode::Char('1') => {
                        self.tab = Tab::Overview;
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::Char('2') => {
                        self.tab = Tab::Models;
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::Char('3') => {
                        self.tab = Tab::Chat;
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::Char('4') => {
                        self.tab = Tab::Hardware;
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::Char('5') => {
                        self.tab = Tab::Config;
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::Tab => {
                        self.tab = self.tab.next();
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::BackTab => {
                        self.tab = self.tab.prev();
                        self.clear_info_toast();
                        return None;
                    }
                    KeyCode::Char('r') => return Some(Action::Refresh),
                    _ => {}
                }

                // Tab-specific keys
                match self.tab {
                    Tab::Overview => match key.code {
                        KeyCode::Char('p') => {
                            if let Some(rec) = self.recommended_model() {
                                return Some(Action::PullModel(rec.id.clone()));
                            }
                        }
                        KeyCode::Char('s') => {
                            return self.trigger_start_or_stop_server();
                        }
                        KeyCode::Char('c') => {
                            self.tab = Tab::Chat;
                            self.input_mode = InputMode::ChatInput;
                        }
                        KeyCode::Char('m') => {
                            self.tab = Tab::Models;
                        }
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
                        KeyCode::Char('d') | KeyCode::Delete => {
                            if let Some(m) = self.selected_model_assessment()
                                && m.installed
                            {
                                self.input_mode = InputMode::ConfirmDelete(m.id.clone());
                            }
                        }
                        KeyCode::Enter | KeyCode::Char('l') => {
                            if let Some(m) = self.selected_model_assessment() {
                                let id = m.id.clone();
                                match self.model_primary_action(m) {
                                    ModelPrimaryAction::OpenChat => {
                                        self.chat_model = Some(id);
                                        self.tab = Tab::Chat;
                                        self.input_mode = InputMode::ChatInput;
                                    }
                                    ModelPrimaryAction::LoadOnServer => {
                                        return Some(Action::LoadModel(id));
                                    }
                                    ModelPrimaryAction::StartServer => {
                                        return Some(Action::StartLocalServer(id));
                                    }
                                    ModelPrimaryAction::Pull => {
                                        return Some(Action::PullModel(id));
                                    }
                                }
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
                        KeyCode::Char('s') => {
                            return self.trigger_start_or_stop_server();
                        }
                        _ => {}
                    },
                    Tab::Chat => match key.code {
                        KeyCode::Char('i') | KeyCode::Enter => {
                            self.input_mode = InputMode::ChatInput;
                        }
                        KeyCode::Char('m') => {
                            self.cycle_chat_model();
                        }
                        KeyCode::Char('s') => {
                            return self.trigger_start_or_stop_server();
                        }
                        KeyCode::Char('x') => {
                            self.chat_messages.clear();
                            self.chat_scroll_from_bottom = 0;
                            self.set_toast("Chat cleared", false);
                        }
                        KeyCode::Esc => {
                            if self.chat_streaming {
                                self.chat_streaming = false;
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
                    Tab::Hardware => match key.code {
                        KeyCode::Down | KeyCode::Char('j') => {
                            self.hardware_scroll = self.hardware_scroll.saturating_add(1);
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.hardware_scroll = self.hardware_scroll.saturating_sub(1);
                        }
                        KeyCode::PageDown => {
                            self.hardware_scroll = self.hardware_scroll.saturating_add(8);
                        }
                        KeyCode::PageUp => {
                            self.hardware_scroll = self.hardware_scroll.saturating_sub(8);
                        }
                        KeyCode::Home | KeyCode::Char('g') => {
                            self.hardware_scroll = 0;
                        }
                        _ => {}
                    },
                    Tab::Config => match key.code {
                        KeyCode::Down | KeyCode::Char('j') => {
                            self.config_scroll = self.config_scroll.saturating_add(1);
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.config_scroll = self.config_scroll.saturating_sub(1);
                        }
                        KeyCode::PageDown => {
                            self.config_scroll = self.config_scroll.saturating_add(8);
                        }
                        KeyCode::PageUp => {
                            self.config_scroll = self.config_scroll.saturating_sub(8);
                        }
                        KeyCode::Home | KeyCode::Char('g') => {
                            self.config_scroll = 0;
                        }
                        _ => {}
                    },
                }
            }
        }
        None
    }
}
