use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use reqwest::{Client, Method, StatusCode};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::catalog::Kind;
use crate::gateway::Models;

const CONTROL_BODY: usize = 1024 * 1024;
const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);
const POLL_INTERVAL: Duration = Duration::from_millis(250);

#[derive(Clone)]
pub struct Backend {
    pub(crate) client: Client,
    pub(crate) origin: String,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum ModelState {
    Unloaded,
    Loading,
    Loaded,
    Sleeping,
}

#[derive(Deserialize)]
struct ModelStatus {
    value: ModelState,
    #[serde(default)]
    failed: bool,
}

type Inventory = BTreeMap<String, ModelStatus>;

impl Backend {
    pub fn new(origin: String) -> Result<Self> {
        let client = Client::builder()
            .no_proxy()
            .http1_only()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Self { client, origin })
    }

    async fn control(&self, path: &str, data: Option<Value>) -> Result<Value> {
        let method = if data.is_some() {
            Method::POST
        } else {
            Method::GET
        };
        let mut request = self
            .client
            .request(method, format!("{}{path}", self.origin))
            .timeout(CONTROL_TIMEOUT);
        if let Some(value) = data {
            request = request.json(&value);
        }
        let mut response = request.send().await?;
        ensure!(
            response.status() == StatusCode::OK,
            "dubu-server control {path} returned {}",
            response.status()
        );
        let mut body = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                body.len() + chunk.len() <= CONTROL_BODY,
                "dubu-server control response is too large"
            );
            body.extend_from_slice(&chunk);
        }
        Ok(serde_json::from_slice(&body)?)
    }

    async fn inventory(&self, models: &Models) -> Result<Inventory> {
        #[derive(Deserialize)]
        struct Item {
            id: String,
            status: ModelStatus,
        }
        let response = self.control("/v1/models", None).await?;
        let items: Vec<Item> = serde_json::from_value(response["data"].clone())
            .context("invalid dubu-server model inventory")?;
        let count = items.len();
        let inventory = items
            .into_iter()
            .map(|item| (item.id, item.status))
            .collect::<Inventory>();
        ensure!(
            inventory.len() == count && inventory.keys().eq(models.keys()),
            "dubu-server inventory differs from the admitted catalog"
        );
        Ok(inventory)
    }

    pub async fn readiness(&self, models: &Models) -> Result<()> {
        self.inventory(models).await?;
        Ok(())
    }

    async fn wait(
        &self,
        models: &Models,
        model: &str,
        desired: ModelState,
        timeout: Duration,
    ) -> Result<()> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.inventory(models).await {
                Ok(inventory) => {
                    let status = inventory.get(model).context("unknown model")?;
                    if status.value == desired {
                        return Ok(());
                    }
                    ensure!(
                        !(desired == ModelState::Loaded && status.failed)
                            && Instant::now() < deadline,
                        "dubu-server did not make {model} {desired:?}"
                    );
                }
                Err(err) => {
                    if Instant::now() >= deadline {
                        return Err(err);
                    }
                    eprintln!("dubu-server inventory poll transient error: {err:#}");
                }
            }
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }

    pub async fn load(&self, models: &Models, model: &str) -> Result<()> {
        let response = self
            .control(
                "/v1/models/load",
                Some(json!({"model": model, "async": true})),
            )
            .await?;
        ensure!(
            response["success"] == true,
            "dubu-server rejected the load for {model}"
        );
        self.wait(models, model, ModelState::Loaded, Duration::from_secs(960))
            .await
    }

    async fn unload(&self, models: &Models, model: &str) -> Result<()> {
        let inventory = self.inventory(models).await?;
        let status = inventory.get(model).context("unknown model")?;
        if status.value == ModelState::Unloaded {
            return Ok(());
        }
        let response = self
            .control("/v1/models/unload", Some(json!({"model": model})))
            .await?;
        ensure!(
            response["success"] == true,
            "dubu-server rejected the unload for {model}"
        );
        self.wait(models, model, ModelState::Unloaded, Duration::from_secs(45))
            .await
    }

    fn resident(models: &Models, inventory: &Inventory) -> BTreeSet<String> {
        models
            .iter()
            .filter(|&(id, model)| {
                *model == Kind::Generation
                    && inventory
                        .get(id)
                        .is_some_and(|s| s.value != ModelState::Unloaded)
            })
            .map(|(id, _)| id.clone())
            .collect()
    }

    pub async fn check_generation(&self, models: &Models, model: &str) -> Result<()> {
        let inventory = self.inventory(models).await?;
        ensure!(
            Self::resident(models, &inventory) == BTreeSet::from([model.to_owned()])
                && inventory
                    .get(model)
                    .is_some_and(|s| s.value == ModelState::Loaded),
            "dubu-server did not make {model} the sole resident generation model"
        );
        Ok(())
    }

    pub async fn smoke_generation(&self, model: &str) -> Result<()> {
        let mut response = self
            .client
            .post(format!("{}/v1/chat/completions", self.origin))
            .timeout(Duration::from_secs(60))
            .json(&json!({
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 4,
                "temperature": 0.0,
                "stream": false
            }))
            .send()
            .await
            .context("send startup smoke generation request")?;
        ensure!(
            response.status() == StatusCode::OK,
            "startup smoke generation for {model} returned {}",
            response.status()
        );
        let mut raw = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                raw.len() + chunk.len() <= CONTROL_BODY,
                "startup smoke generation response is too large"
            );
            raw.extend_from_slice(&chunk);
        }
        let body: Value =
            serde_json::from_slice(&raw).context("decode startup smoke generation response")?;
        ensure!(
            body.get("choices")
                .and_then(Value::as_array)
                .is_some_and(|choices| !choices.is_empty()),
            "startup smoke generation for {model} returned no choices"
        );
        Ok(())
    }

    pub(crate) async fn switch(
        &self,
        models: &Models,
        mut previous: Option<String>,
        target: &str,
    ) -> Result<Option<String>> {
        let inventory = self.inventory(models).await?;
        let loaded = Self::resident(models, &inventory);
        if previous.is_none() && loaded.len() == 1 {
            previous = loaded.first().cloned();
            if previous.as_deref() == Some(target)
                && inventory
                    .get(target)
                    .is_some_and(|s| matches!(s.value, ModelState::Loaded | ModelState::Sleeping))
            {
                return Ok(previous);
            }
        }
        ensure!(
            loaded.iter().all(|name| Some(name) == previous.as_ref()),
            "unexpected resident generation model"
        );
        if let Some(old) = previous.as_ref().filter(|old| loaded.contains(*old)) {
            self.unload(models, old).await?;
        }
        let activation = async {
            self.load(models, target).await?;
            self.check_generation(models, target).await
        }
        .await;
        if activation.is_ok() {
            return Ok(Some(target.to_owned()));
        }
        if let Err(error) = activation {
            eprintln!("UMA model load for {target}: {error:#}");
        }
        self.unload(models, target).await?;
        let inventory = self.inventory(models).await?;
        ensure!(
            Self::resident(models, &inventory).is_empty(),
            "unexpected resident generation model"
        );
        if let Some(old) = &previous {
            self.load(models, old).await?;
            self.check_generation(models, old).await?;
        }
        Ok(previous)
    }
}
