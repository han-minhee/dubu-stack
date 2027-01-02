//! Fuzzy command palette modal for the Dubu Ops TUI (`Ctrl+K`).

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum PaletteAction {
    SwitchOverview,
    SwitchModels,
    SwitchChat,
    SwitchCluster,
    SwitchLogs,
    OpenSettings,
    Refresh,
    PullModel,
    ToggleServer,
    BenchSelected,
    QuantizeHint,
    ToggleReasoning,
    SleepLoaded,
    WakeLoaded,
    OpenHelp,
    Quit,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct PaletteItem {
    pub label: &'static str,
    pub hint: &'static str,
    pub action: PaletteAction,
}

pub(crate) const PALETTE_ITEMS: &[PaletteItem] = &[
    PaletteItem {
        label: "Go to Overview & Telemetry",
        hint: "1",
        action: PaletteAction::SwitchOverview,
    },
    PaletteItem {
        label: "Go to Models matrix",
        hint: "2",
        action: PaletteAction::SwitchModels,
    },
    PaletteItem {
        label: "Go to Chat REPL",
        hint: "3",
        action: PaletteAction::SwitchChat,
    },
    PaletteItem {
        label: "Go to Cluster & USB4",
        hint: "4",
        action: PaletteAction::SwitchCluster,
    },
    PaletteItem {
        label: "Go to Logs & Console",
        hint: "5",
        action: PaletteAction::SwitchLogs,
    },
    PaletteItem {
        label: "Open Quick Settings",
        hint: "S",
        action: PaletteAction::OpenSettings,
    },
    PaletteItem {
        label: "Refresh telemetry & server status",
        hint: "r",
        action: PaletteAction::Refresh,
    },
    PaletteItem {
        label: "Pull model from catalog or HF",
        hint: "P",
        action: PaletteAction::PullModel,
    },
    PaletteItem {
        label: "Start or stop local server",
        hint: "s",
        action: PaletteAction::ToggleServer,
    },
    PaletteItem {
        label: "Benchmark selected model",
        hint: "b",
        action: PaletteAction::BenchSelected,
    },
    PaletteItem {
        label: "Show quantize command for model",
        hint: "Q",
        action: PaletteAction::QuantizeHint,
    },
    PaletteItem {
        label: "Cycle chat reasoning mode",
        hint: "t",
        action: PaletteAction::ToggleReasoning,
    },
    PaletteItem {
        label: "Sleep loaded model",
        hint: "admin",
        action: PaletteAction::SleepLoaded,
    },
    PaletteItem {
        label: "Wake sleeping model",
        hint: "admin",
        action: PaletteAction::WakeLoaded,
    },
    PaletteItem {
        label: "Open keyboard shortcuts",
        hint: "?",
        action: PaletteAction::OpenHelp,
    },
    PaletteItem {
        label: "Quit dubu",
        hint: "q",
        action: PaletteAction::Quit,
    },
];

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct PaletteState {
    pub query: String,
    pub selected: usize,
}

impl PaletteState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn filtered(&self) -> Vec<&'static PaletteItem> {
        let q = self.query.trim().to_ascii_lowercase();
        if q.is_empty() {
            return PALETTE_ITEMS.iter().collect();
        }
        let mut exact = Vec::new();
        let mut subseq = Vec::new();
        for item in PALETTE_ITEMS {
            let hay = item.label.to_ascii_lowercase();
            if hay.contains(&q) {
                exact.push(item);
            } else if is_subsequence(&q, &hay) {
                subseq.push(item);
            }
        }
        exact.extend(subseq);
        exact
    }

    pub(crate) fn move_up(&mut self) {
        self.selected = self.selected.saturating_sub(1);
    }

    pub(crate) fn move_down(&mut self) {
        let len = self.filtered().len();
        if len > 0 {
            self.selected = (self.selected + 1).min(len - 1);
        }
    }

    pub(crate) fn push_char(&mut self, ch: char) {
        self.query.push(ch);
        self.selected = 0;
    }

    pub(crate) fn pop_char(&mut self) {
        self.query.pop();
        self.selected = 0;
    }

    pub(crate) fn selected_action(&self) -> Option<PaletteAction> {
        let items = self.filtered();
        items
            .get(self.selected.min(items.len().saturating_sub(1)))
            .map(|item| item.action)
    }
}

fn is_subsequence(needle: &str, haystack: &str) -> bool {
    let mut hay = haystack.chars();
    needle.chars().all(|nc| hay.any(|hc| hc == nc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_substring_and_subsequence_and_navigates() {
        let mut p = PaletteState::new();
        assert_eq!(p.filtered().len(), PALETTE_ITEMS.len());

        p.push_char('s');
        p.push_char('l');
        p.push_char('p');
        assert!(
            p.filtered()
                .iter()
                .any(|i| i.action == PaletteAction::SleepLoaded)
        );

        p.query = "cluster".to_owned();
        assert_eq!(p.selected_action(), Some(PaletteAction::SwitchCluster));

        p.query = "logs".to_owned();
        assert_eq!(p.selected_action(), Some(PaletteAction::SwitchLogs));

        p.query.clear();
        p.move_down();
        assert_eq!(p.selected_action(), Some(PaletteAction::SwitchModels));
        p.move_up();
        assert_eq!(p.selected_action(), Some(PaletteAction::SwitchOverview));
    }
}
