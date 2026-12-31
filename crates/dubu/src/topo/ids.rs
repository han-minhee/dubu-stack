use serde::de::{SeqAccess, Visitor};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

use crate::topo::model::TopoError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BackingGroupId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AllocDomainId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ComputeNodeId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentionGroupId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LinkId(pub u32);

/// Fixed-capacity inline list of up to 4 [`ContentionGroupId`]s avoiding heap allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct InlineContentionGroups {
    items: [ContentionGroupId; 4],
    len: u8,
}

impl Default for InlineContentionGroups {
    fn default() -> Self {
        Self::new()
    }
}

impl InlineContentionGroups {
    pub const MAX_LEN: usize = 4;

    pub const fn new() -> Self {
        Self {
            items: [ContentionGroupId(0); 4],
            len: 0,
        }
    }

    pub fn push(&mut self, id: ContentionGroupId) -> Result<(), TopoError> {
        if self.as_slice().contains(&id) {
            return Ok(());
        }
        let idx = self.len as usize;
        if idx >= Self::MAX_LEN {
            return Err(TopoError::InvalidConfig(format!(
                "contention group list exceeds inline capacity {}",
                Self::MAX_LEN
            )));
        }
        self.items[idx] = id;
        self.len += 1;
        Ok(())
    }

    #[inline]
    pub fn as_slice(&self) -> &[ContentionGroupId] {
        &self.items[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, ContentionGroupId> {
        self.as_slice().iter()
    }

    #[inline]
    pub fn contains(&self, id: ContentionGroupId) -> bool {
        self.as_slice().contains(&id)
    }
}

impl TryFrom<&[ContentionGroupId]> for InlineContentionGroups {
    type Error = TopoError;

    fn try_from(slice: &[ContentionGroupId]) -> Result<Self, Self::Error> {
        let mut out = Self::new();
        for &id in slice {
            out.push(id)?;
        }
        Ok(out)
    }
}

impl<const N: usize> From<[ContentionGroupId; N]> for InlineContentionGroups {
    fn from(arr: [ContentionGroupId; N]) -> Self {
        let mut out = Self::new();
        for id in arr.into_iter().take(Self::MAX_LEN) {
            let _ = out.push(id);
        }
        out
    }
}

impl Serialize for InlineContentionGroups {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.len()))?;
        for id in self.as_slice() {
            seq.serialize_element(id)?;
        }
        seq.end()
    }
}

impl<'de> Deserialize<'de> for InlineContentionGroups {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct GroupsVisitor;

        impl<'de> Visitor<'de> for GroupsVisitor {
            type Value = InlineContentionGroups;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a sequence of up to 4 ContentionGroupId values")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = InlineContentionGroups::new();
                while let Some(id) = seq.next_element::<ContentionGroupId>()? {
                    out.push(id).map_err(serde::de::Error::custom)?;
                }
                Ok(out)
            }
        }

        deserializer.deserialize_seq(GroupsVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_push_is_noop_even_at_capacity() {
        let mut groups = InlineContentionGroups::new();
        for id in 0..InlineContentionGroups::MAX_LEN as u32 {
            groups.push(ContentionGroupId(id)).unwrap();
        }
        assert!(groups.push(ContentionGroupId(2)).is_ok());
        assert_eq!(groups.len(), InlineContentionGroups::MAX_LEN);
        assert!(groups.push(ContentionGroupId(4)).is_err());
    }
}
