use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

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

    pub(crate) fn next(self) -> Self {
        Self::ALL[(self.index() + 1) % Self::ALL.len()]
    }

    pub(crate) fn prev(self) -> Self {
        Self::ALL[(self.index() + Self::ALL.len() - 1) % Self::ALL.len()]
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
pub(crate) struct UiChatMessage {
    pub role: String,
    pub reasoning: String,
    pub content: String,
    pub meta: Option<String>,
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
    pub chat_model: Option<String>,
    pub chat_streaming: bool,
    pub chat_scroll: u16,
    pub pulling_model: Option<String>,
    pub managed_server_pid: Option<u32>,
    pub stack_summary: Vec<(String, Vec<(String, String)>)>,
    pub hardware_sections: Vec<(String, Vec<(String, String)>)>,
    pub toast: Option<(String, bool)>,
    pub tick: u64,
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
            chat_model,
            chat_streaming: false,
            chat_scroll: 0,
            pulling_model: None,
            managed_server_pid: None,
            stack_summary,
            hardware_sections,
            toast: None,
            tick: 0,
        }
    }

    pub(crate) fn set_toast(&mut self, msg: impl Into<String>, is_error: bool) {
        self.toast = Some((msg.into(), is_error));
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
                    && last.content.is_empty()
                {
                    last.content = format!("[error] {err}");
                }
                self.set_toast(err, true);
            }
        }
    }

    fn preferred_server_model(&self) -> Option<String> {
        self.selected_model_assessment()
            .filter(|m| m.installed)
            .map(|m| m.id.clone())
            .or_else(|| {
                self.models
                    .iter()
                    .find(|m| m.installed)
                    .map(|m| m.id.clone())
            })
            .or_else(|| self.recommended_model().map(|m| m.id.clone()))
    }

    pub(crate) fn handle_key(&mut self, key: KeyEvent) -> Option<Action> {
        // Always allow Ctrl+C to quit cleanly.
        if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
            if self.chat_streaming {
                self.chat_streaming = false;
                return Some(Action::CancelChat);
            }
            self.running = false;
            return Some(Action::Quit);
        }

        if self.show_help {
            if matches!(
                key.code,
                KeyCode::Esc | KeyCode::Char('?') | KeyCode::Char('q') | KeyCode::Enter
            ) {
                self.show_help = false;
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
                KeyCode::Char(c) => {
                    self.search_query.push(c);
                    self.clamp_selection();
                }
                _ => {}
            },
            InputMode::ChatInput => match key.code {
                KeyCode::Esc => {
                    self.input_mode = InputMode::Normal;
                }
                KeyCode::Backspace => {
                    self.chat_input.pop();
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
                    self.chat_messages.push(UiChatMessage {
                        role: "user".to_owned(),
                        reasoning: String::new(),
                        content: prompt,
                        meta: None,
                    });
                    let messages: Vec<ChatTurn> = self
                        .chat_messages
                        .iter()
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
                    });
                    self.chat_streaming = true;
                    return Some(Action::SendChat { model, messages });
                }
                KeyCode::Char(c) => {
                    self.chat_input.push(c);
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
                        return None;
                    }
                    KeyCode::Char('1') => {
                        self.tab = Tab::Overview;
                        return None;
                    }
                    KeyCode::Char('2') => {
                        self.tab = Tab::Models;
                        return None;
                    }
                    KeyCode::Char('3') => {
                        self.tab = Tab::Chat;
                        return None;
                    }
                    KeyCode::Char('4') => {
                        self.tab = Tab::Hardware;
                        return None;
                    }
                    KeyCode::Char('5') => {
                        self.tab = Tab::Config;
                        return None;
                    }
                    KeyCode::Tab => {
                        self.tab = self.tab.next();
                        return None;
                    }
                    KeyCode::BackTab => {
                        self.tab = self.tab.prev();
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
                            if self.managed_server_pid.is_some() {
                                return Some(Action::StopLocalServer);
                            }
                            if let Some(model) = self.preferred_server_model() {
                                return Some(Action::StartLocalServer(model));
                            }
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
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            let len = self.filtered_models().len();
                            if len > 0 {
                                self.selected_model = (self.selected_model + 1).min(len - 1);
                            }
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
                                if m.loaded && self.server.reachable {
                                    self.chat_model = Some(id);
                                    self.tab = Tab::Chat;
                                    self.input_mode = InputMode::ChatInput;
                                } else if self.server.reachable {
                                    return Some(Action::LoadModel(id));
                                } else if m.installed {
                                    return Some(Action::StartLocalServer(id));
                                } else {
                                    return Some(Action::PullModel(id));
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
                            if self.managed_server_pid.is_some() {
                                return Some(Action::StopLocalServer);
                            }
                            if let Some(model) = self.preferred_server_model() {
                                return Some(Action::StartLocalServer(model));
                            }
                        }
                        _ => {}
                    },
                    Tab::Chat => match key.code {
                        KeyCode::Char('i') | KeyCode::Enter => {
                            self.input_mode = InputMode::ChatInput;
                        }
                        KeyCode::Char('s') => {
                            if self.managed_server_pid.is_some() {
                                return Some(Action::StopLocalServer);
                            }
                            if let Some(model) = self.preferred_server_model() {
                                return Some(Action::StartLocalServer(model));
                            }
                        }
                        KeyCode::Char('x') => {
                            self.chat_messages.clear();
                            self.chat_scroll = 0;
                            self.set_toast("Chat cleared", false);
                        }
                        KeyCode::Esc => {
                            if self.chat_streaming {
                                self.chat_streaming = false;
                                return Some(Action::CancelChat);
                            }
                        }
                        KeyCode::Up | KeyCode::Char('k') => {
                            self.chat_scroll = self.chat_scroll.saturating_add(1);
                        }
                        KeyCode::Down | KeyCode::Char('j') => {
                            self.chat_scroll = self.chat_scroll.saturating_sub(1);
                        }
                        _ => {}
                    },
                    Tab::Hardware | Tab::Config => {}
                }
            }
        }
        None
    }
}
