use std::net::Ipv4Addr;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use dubu_dist::dist::net::{Usb4Interface, Usb4LinkKind};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::layout::Rect;

use super::state::{
    Action, AppState, ClusterSnapshot, InputMode, LogFilter, LogLevel, ModelFilter, SettingItem,
    Tab, UiChatMessage,
};
use super::{parse_loopback_host_port, ui};
use crate::fit::{HardwareSnapshot, assess_model};
use crate::server_client::{ChatStreamEvent, LiveModelInfo, LiveServerStatus};

fn fixture_app() -> AppState {
    let hw = HardwareSnapshot {
        adapter: "AMD Radeon 8060S (Strix Halo)".to_owned(),
        backend: "hip".to_owned(),
        total_ram_gib: 128.0,
        allocatable_gib: 100.0,
        reserve_gib: 28.0,
        peak_bandwidth_gbs: 256.0,
        size_tier: "100gb".to_owned(),
        npu_ready: true,
        npu_device: "AMD XDNA 2".to_owned(),
        npu_tops: 50.0,
        usb4_links: 2,
        ..HardwareSnapshot::default()
    };
    let server = LiveServerStatus {
        url: "http://127.0.0.1:13828".to_owned(),
        reachable: true,
        healthy: true,
        error: None,
        models: vec![LiveModelInfo {
            id: "qwen4-35b-a3b".to_owned(),
            state: "loaded".to_owned(),
            context_length: 32768,
            kv_used_blocks: Some(16),
            kv_max_blocks: Some(100),
            failed: false,
        }],
        max_concurrent_requests: 8,
        available_request_slots: 6,
        requests_total: 42,
        requests_in_flight: 2,
        tokens_generated: 4096,
        npu_available: true,
        npu_device: "AMD XDNA 2".to_owned(),
        npu_gemm_ops: 24,
        npu_measured_gflops: 12_500.0,
        ..LiveServerStatus::offline("http://127.0.0.1:13828", None)
    };
    let models = vec![
        assess_model(
            &hw,
            "qwen4-35b-a3b",
            "generation",
            Some(20.0),
            Some(32768),
            "dubu-stack/Qwen4-35B-DUBU",
            true,
            true,
            true,
            None,
        ),
        assess_model(
            &hw,
            "gemma-4-31b-uncensored",
            "generation",
            Some(20.0),
            Some(32768),
            "dubu-stack/gemma-4-31b-uncensored",
            false,
            false,
            false,
            None,
        ),
        assess_model(
            &hw,
            "flux3-klein",
            "image",
            Some(12.0),
            None,
            "catalog/media/models.json",
            false,
            false,
            false,
            None,
        ),
        assess_model(
            &hw,
            "nemochonk-flash-422b",
            "generation",
            Some(800.0),
            Some(32768),
            "dubu-stack/NemoChonk",
            false,
            false,
            false,
            None,
        ),
    ];
    let cluster = ClusterSnapshot {
        mode: "pp".to_owned(),
        transport: "usb4-rdma".to_owned(),
        rank: 0,
        world_size: 2,
        profile: Some("200gb-2node".to_owned()),
        bootstrap: "169.254.1.1:42100".to_owned(),
        wire_dtype: "bf16".to_owned(),
        layer_split: Some(vec![24, 24]),
        usb4_links: vec![Usb4Interface {
            name: "thunderbolt0".to_owned(),
            description: "USB4 P2P".to_owned(),
            ipv4: Ipv4Addr::new(169, 254, 198, 62),
            mtu: 9000,
            link_speed_gbps: 40.0,
            kind: Usb4LinkKind::LinuxThunderboltNet,
            is_link_local: true,
            advisory: None,
        }],
    };
    let settings = SettingItem::from_config(&dubu_core::core::DubuConfig::default());
    let mut app = AppState::new(hw, server, "local".to_owned(), models, cluster, settings);
    app.telemetry.cpu_pct = Some(37.5);
    app.telemetry.ram_used_gib = Some(48.0);
    app.telemetry.ram_total_gib = Some(128.0);
    app.telemetry.package_watts = Some(62.4);
    app.telemetry.temp_c = Some(68.0);
    app.telemetry.watts_history.extend([420, 510, 624, 580]);
    app.push_log(LogLevel::Warn, "Sample thermal warning");
    app.push_log(LogLevel::Error, "Sample error line");
    app
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn ctrl(c: char) -> KeyEvent {
    KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn renders_all_five_tabs_and_modals_across_sizes_without_panic() {
    for (w, h) in [(140, 40), (80, 24), (60, 18), (48, 14)] {
        let mut app = fixture_app();
        app.chat_messages.push(UiChatMessage {
            role: "user".to_owned(),
            reasoning: String::new(),
            content: "Hello DUBU".to_owned(),
            meta: None,
            is_error: false,
        });
        app.chat_messages.push(UiChatMessage {
            role: "assistant".to_owned(),
            reasoning: "Thinking...".to_owned(),
            content: "Ready!".to_owned(),
            meta: Some("2 tok · 40 ms · 50.0 tok/s".to_owned()),
            is_error: false,
        });
        app.last_chat_stats = Some("50.0 tok/s".to_owned());

        let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
        for tab in Tab::ALL {
            app.tab = tab;
            terminal.draw(|f| ui::render(f, &mut app)).unwrap();
            let text = buffer_text(&terminal);
            assert!(
                text.contains("DUBU"),
                "header missing at {w}x{h} on {tab:?}"
            );
            match tab {
                Tab::Overview if w >= 60 => {
                    assert!(text.contains("Memory / UMA") || text.contains("Active Model"));
                }
                Tab::Models => assert!(text.contains("Models")),
                Tab::Chat => assert!(text.contains("Chat")),
                Tab::Cluster => assert!(text.contains("Topology") || text.contains("USB4")),
                Tab::Logs => assert!(text.contains("Logs")),
                _ => {}
            }
        }

        // Modals at every resolution.
        app.handle_key(ctrl('k'));
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&terminal).contains("Command Palette"));
        app.handle_key(key(KeyCode::Esc));

        app.show_help = true;
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&terminal).contains("Shortcuts"));
        app.show_help = false;

        app.input_mode = InputMode::Settings;
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&terminal).contains("Quick Settings"));
        app.input_mode = InputMode::Normal;

        app.input_mode = InputMode::PullCustom;
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&terminal).contains("Pull Model"));
        app.input_mode = InputMode::Normal;

        terminal.draw(|f| ui::render_exit_modal(f, true)).unwrap();
        assert!(buffer_text(&terminal).contains("Exit dubu"));
    }
}

#[test]
fn models_filters_cover_uncensored_standard_media_fit_and_actions() {
    let mut app = fixture_app();
    app.handle_key(key(KeyCode::Char('2')));
    assert_eq!(app.tab, Tab::Models);
    assert_eq!(app.filtered_models().len(), 4);

    app.model_filter = ModelFilter::Uncensored;
    assert_eq!(app.filtered_models().len(), 1);
    assert_eq!(app.filtered_models()[0].id, "gemma-4-31b-uncensored");

    app.model_filter = ModelFilter::Media;
    assert_eq!(app.filtered_models().len(), 1);
    assert_eq!(app.filtered_models()[0].id, "flux3-klein");

    app.model_filter = ModelFilter::Fits;
    assert_eq!(app.filtered_models().len(), 3);

    app.model_filter = ModelFilter::Standard;
    assert_eq!(app.filtered_models().len(), 2);

    // One-key bench action
    assert_eq!(
        app.handle_key(key(KeyCode::Char('b'))),
        Some(Action::BenchModel("qwen4-35b-a3b".to_owned()))
    );

    // Quantize hint toast logs a concrete CLI command
    app.handle_key(key(KeyCode::Char('Q')));
    assert!(
        app.toast
            .as_ref()
            .unwrap()
            .message
            .contains("dubu quantize")
    );
}

#[test]
fn chat_streams_reasoning_kv_meter_and_logs_filter() {
    let mut app = fixture_app();
    app.handle_key(key(KeyCode::Char('3')));
    assert_eq!(app.tab, Tab::Chat);
    assert_eq!(app.input_mode, InputMode::ChatInput);

    // Send a prompt via Enter
    for ch in "hi".chars() {
        app.handle_key(key(KeyCode::Char(ch)));
    }
    let act = app.handle_key(key(KeyCode::Enter));
    assert!(matches!(act, Some(Action::SendChat { .. })));

    app.apply_chat_event(ChatStreamEvent::Reasoning("hmm".to_owned()));
    app.apply_chat_event(ChatStreamEvent::Content("hello!".to_owned()));
    app.apply_chat_event(ChatStreamEvent::Done {
        tokens: 2,
        elapsed_ms: 50,
        usage: None,
    });
    assert!(!app.chat_streaming);
    assert!(app.last_chat_stats.is_some());

    let mut terminal = Terminal::new(TestBackend::new(100, 24)).unwrap();
    terminal.draw(|f| ui::render(f, &mut app)).unwrap();
    assert!(buffer_text(&terminal).contains("KV 16%"));

    // Logs tab filtering
    app.handle_key(key(KeyCode::Esc));
    app.handle_key(key(KeyCode::Char('5')));
    assert_eq!(app.tab, Tab::Logs);
    let all_n = app.filtered_logs().len();
    assert!(all_n >= 3);
    app.log_filter = LogFilter::Issues;
    assert_eq!(app.filtered_logs().len(), 2);
}

#[test]
fn palette_settings_and_mouse_tab_switching_work() {
    let mut app = fixture_app();
    assert_eq!(
        parse_loopback_host_port("http://127.0.0.1:13828"),
        Some(("127.0.0.1".to_owned(), 13828))
    );
    assert_eq!(parse_loopback_host_port("http://192.168.1.5:13828"), None);

    // Palette jump to Cluster
    app.handle_key(ctrl('k'));
    for ch in "cluster".chars() {
        app.handle_key(key(KeyCode::Char(ch)));
    }
    app.handle_key(key(KeyCode::Enter));
    assert_eq!(app.tab, Tab::Cluster);

    // Open Quick Settings modal and step a setting
    app.handle_key(key(KeyCode::Char('S')));
    assert_eq!(app.input_mode, InputMode::Settings);
    let act = app.handle_key(key(KeyCode::Right));
    assert!(matches!(act, Some(Action::UpdateSetting { .. })));
    app.handle_key(key(KeyCode::Esc));
    assert_eq!(app.input_mode, InputMode::Normal);

    // Mouse click on Tab 1 (Overview)
    let click = MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: 2,
        row: 1,
        modifiers: KeyModifiers::NONE,
    };
    app.handle_mouse(click, Rect::new(0, 0, 100, 30));
    assert_eq!(app.tab, Tab::Overview);
}
