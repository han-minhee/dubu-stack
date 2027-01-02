use super::*;

pub(super) const MAX_RESPONSE_HISTORY: usize = 256;

pub(crate) struct StoredResponse {
    pub(crate) id: String,
    pub(crate) body: Value,
    pub(crate) messages: Vec<ChatMessage>,
    pub(crate) cancel: Option<Arc<AtomicBool>>,
}

impl ServerState {
    pub(crate) fn store_response(&self, rec: StoredResponse) {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store_response_in(&mut store, rec);
    }

    pub(crate) fn update_stored_response(&self, id: &str, body: Value, messages: Vec<ChatMessage>) {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        update_stored_response_in(&mut store, id, body, messages);
    }

    pub(crate) fn get_stored_response(&self, id: &str) -> Option<Value> {
        let store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store
            .iter()
            .rev()
            .find(|r| r.id == id)
            .map(|r| r.body.clone())
    }

    pub(crate) fn delete_stored_response(&self, id: &str) -> bool {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        delete_stored_response_in(&mut store, id, &self.metrics)
    }

    pub(crate) fn cancel_stored_response(&self, id: &str) -> Option<Value> {
        let mut store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cancel_stored_response_in(&mut store, id, &self.metrics)
    }

    pub(crate) fn get_response_history(&self, id: &str) -> Option<Vec<ChatMessage>> {
        let store = self
            .responses_store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        store
            .iter()
            .rev()
            .find(|r| r.id == id)
            .map(|r| r.messages.clone())
    }
}

pub(super) fn store_response_in(store: &mut VecDeque<StoredResponse>, rec: StoredResponse) {
    store.retain(|r| r.id != rec.id);
    while store.len() >= MAX_RESPONSE_HISTORY {
        // Prefer evicting the oldest terminal record; if every record still holds a cancel
        // handle (e.g. client disconnects before terminal update), evict and cancel the oldest
        // so history stays strictly bounded at MAX_RESPONSE_HISTORY.
        if let Some(evict_idx) = store.iter().position(|r| r.cancel.is_none()) {
            store.remove(evict_idx);
        } else if let Some(evicted) = store.pop_front()
            && let Some(cancel) = evicted.cancel
        {
            cancel.store(true, Ordering::Relaxed);
        }
    }
    store.push_back(rec);
}

pub(super) fn update_stored_response_in(
    store: &mut VecDeque<StoredResponse>,
    id: &str,
    body: Value,
    messages: Vec<ChatMessage>,
) {
    if let Some(rec) = store.iter_mut().rev().find(|r| r.id == id) {
        let current_status = rec.body.get("status").and_then(Value::as_str);
        // Refuse overwriting terminal states (cancelled/failed/completed/incomplete); allow
        // in_progress or status-less records only.
        if current_status.is_some_and(|s| s != "in_progress") {
            return;
        }
        rec.body = body;
        rec.messages = messages;
        rec.cancel = None;
    }
}

pub(super) fn delete_stored_response_in(
    store: &mut VecDeque<StoredResponse>,
    id: &str,
    metrics: &ServerMetrics,
) -> bool {
    let before = store.len();
    let mut cancelled = false;
    store.retain(|r| {
        if r.id == id {
            if let Some(cancel) = &r.cancel {
                cancel.store(true, Ordering::Relaxed);
                cancelled = true;
            }
            false
        } else {
            true
        }
    });
    if cancelled {
        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
    }
    store.len() < before
}

pub(super) fn cancel_stored_response_in(
    store: &mut VecDeque<StoredResponse>,
    id: &str,
    metrics: &ServerMetrics,
) -> Option<Value> {
    let rec = store.iter_mut().rev().find(|r| r.id == id)?;
    if let Some(cancel) = rec.cancel.take() {
        cancel.store(true, Ordering::Relaxed);
        metrics.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        if let Some(obj) = rec.body.as_object_mut() {
            obj.insert("status".to_owned(), json!("cancelled"));
        }
    }
    Some(rec.body.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn stored(id: &str, status: &str, cancel: Option<Arc<AtomicBool>>) -> StoredResponse {
        StoredResponse {
            id: id.to_owned(),
            body: json!({"id": id, "status": status}),
            messages: vec![ChatMessage {
                role: "user".to_owned(),
                content: id.to_owned(),
            }],
            cancel,
        }
    }

    #[test]
    fn store_response_evicts_oldest_terminal_never_active() {
        let mut store = VecDeque::new();
        let active_flag = Arc::new(AtomicBool::new(false));
        store.push_back(stored(
            "active",
            "in_progress",
            Some(Arc::clone(&active_flag)),
        ));
        for i in 0..(MAX_RESPONSE_HISTORY - 1) {
            store.push_back(stored(&format!("t{i}"), "completed", None));
        }
        assert_eq!(store.len(), MAX_RESPONSE_HISTORY);
        store_response_in(&mut store, stored("new", "completed", None));
        assert_eq!(store.len(), MAX_RESPONSE_HISTORY);
        let active = store
            .iter()
            .find(|r| r.id == "active")
            .expect("active response must survive eviction");
        assert!(active.cancel.is_some());
        assert!(!active_flag.load(Ordering::Relaxed));
        assert!(!store.iter().any(|r| r.id == "t0"));
        assert!(store.iter().any(|r| r.id == "new"));
        assert!(store.iter().any(|r| r.id == "t1"));

        // When every entry is still active, stay hard-capped at MAX_RESPONSE_HISTORY.
        let mut all_active = VecDeque::new();
        let oldest_flag = Arc::new(AtomicBool::new(false));
        all_active.push_back(stored("a0", "in_progress", Some(Arc::clone(&oldest_flag))));
        for i in 1..MAX_RESPONSE_HISTORY {
            all_active.push_back(stored(
                &format!("a{i}"),
                "in_progress",
                Some(Arc::new(AtomicBool::new(false))),
            ));
        }
        store_response_in(
            &mut all_active,
            stored(
                "a_new",
                "in_progress",
                Some(Arc::new(AtomicBool::new(false))),
            ),
        );
        assert_eq!(all_active.len(), MAX_RESPONSE_HISTORY);
        assert!(!all_active.iter().any(|r| r.id == "a0"));
        assert!(oldest_flag.load(Ordering::Relaxed));
        assert!(all_active.iter().any(|r| r.id == "a_new"));
    }

    #[test]
    fn delete_stored_response_cancels_and_counts_once() {
        let mut store = VecDeque::new();
        let metrics = ServerMetrics::default();
        let flag = Arc::new(AtomicBool::new(false));
        store.push_back(stored("r1", "in_progress", Some(Arc::clone(&flag))));
        assert!(delete_stored_response_in(&mut store, "r1", &metrics));
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        assert!(!delete_stored_response_in(&mut store, "r1", &metrics));
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        assert!(cancel_stored_response_in(&mut store, "r1", &metrics).is_none());
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn cancel_stored_response_wins_over_completion_update() {
        let mut store = VecDeque::new();
        let metrics = ServerMetrics::default();
        let flag = Arc::new(AtomicBool::new(false));
        store.push_back(stored("r2", "in_progress", Some(Arc::clone(&flag))));
        let cancelled =
            cancel_stored_response_in(&mut store, "r2", &metrics).expect("response exists");
        assert_eq!(
            cancelled.get("status").and_then(Value::as_str),
            Some("cancelled")
        );
        assert!(flag.load(Ordering::Relaxed));
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        assert!(cancel_stored_response_in(&mut store, "r2", &metrics).is_some());
        assert_eq!(metrics.requests_cancelled.load(Ordering::Relaxed), 1);
        update_stored_response_in(
            &mut store,
            "r2",
            json!({"id": "r2", "status": "completed"}),
            vec![ChatMessage {
                role: "assistant".to_owned(),
                content: "late".to_owned(),
            }],
        );
        let rec = store.iter().find(|r| r.id == "r2").unwrap();
        assert_eq!(
            rec.body.get("status").and_then(Value::as_str),
            Some("cancelled")
        );
        assert_eq!(rec.messages.len(), 1);
        assert!(rec.cancel.is_none());

        // Completed/failed records also refuse overwrite.
        store.push_back(stored("done", "completed", None));
        update_stored_response_in(
            &mut store,
            "done",
            json!({"id": "done", "status": "failed"}),
            Vec::new(),
        );
        assert_eq!(
            store
                .iter()
                .find(|r| r.id == "done")
                .unwrap()
                .body
                .get("status")
                .and_then(Value::as_str),
            Some("completed")
        );
    }
}
