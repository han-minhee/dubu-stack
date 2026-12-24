use super::schema::{ConfigProvenance, ConfigSource, DubuConfig};
use super::set::CONFIG_KEYS;
use crate::core::dtype::Result;

impl DubuConfig {
    /// Overlay mechanical `DUBU_<SECTION>__<KEY>` environment variables on top of this config.
    pub fn apply_env(&mut self) -> Result<()> {
        self.apply_env_with(|key| std::env::var(key).ok(), None)
    }

    pub fn apply_env_with_provenance(&mut self, prov: &mut ConfigProvenance) -> Result<()> {
        self.apply_env_with(|key| std::env::var(key).ok(), Some(prov))
    }

    /// Pure env overlay helper taking a lookup closure (keeps unit tests race-free).
    pub fn apply_env_with<F>(
        &mut self,
        mut get: F,
        mut prov: Option<&mut ConfigProvenance>,
    ) -> Result<()>
    where
        F: FnMut(&str) -> Option<String>,
    {
        for doc in CONFIG_KEYS {
            if let Some(val) = get(doc.env) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    self.apply_set_inner(doc.key, trimmed)?;
                    if let Some(p) = prov.as_deref_mut() {
                        p.record(doc.key, ConfigSource::Env);
                    }
                }
            }
        }
        self.validate()
    }
}
