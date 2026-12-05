use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use dubu_kv::KvDType;
use dubu_server::CatalogModel;

use crate::catalog::{Cache, Model};

pub fn native_model(model: &Model, path: PathBuf) -> Result<CatalogModel> {
    let kv_dtype = match model.cache {
        Cache::F16 => KvDType::F16,
        Cache::Q8_0 => KvDType::Q8_0,
        Cache::Q4_0 => bail!(
            "{} uses q4_0, which the native engine does not support",
            model.id
        ),
    };
    ensure!(
        model.context >= 64,
        "{} requires at least 64 context tokens",
        model.id
    );
    Ok(CatalogModel {
        id: model.id.clone(),
        path,
        max_context_len: usize::try_from(model.context)?,
        kv_dtype,
        repack_soa: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::Manifest;

    #[test]
    fn native_catalog_preserves_model_identity_and_context() -> Result<()> {
        let manifest = Manifest::parse(
            include_bytes!("../../../catalog/profiles/2-node.json"),
            2,
            true,
        )?;
        let mut model = manifest.models[0].clone();
        model.cache = Cache::Q8_0;
        let path = PathBuf::from("/weights/model with spaces.gguf");
        let entry = native_model(&model, path.clone())?;
        assert_eq!(entry.id, model.id);
        assert_eq!(entry.path, path);
        assert_eq!(entry.max_context_len as u64, model.context);
        assert_eq!(entry.kv_dtype, KvDType::Q8_0);

        model.cache = Cache::Q4_0;
        assert!(native_model(&model, path).is_err());
        Ok(())
    }
}
