use crate::objects::key::{ObjectId, ObjectKey};
use crate::objects::kv_state::{InstanceRef, KvState};
use crate::objects::representation::{
    LayoutEncoding, PlacementUnit, RefinesDependency, Representation,
};
use crate::objects::store::{ObjectCatalog, ObjectError};

fn dummy_repr(bytes: u64) -> Representation {
    Representation {
        format_code: 1,
        layout: LayoutEncoding::RowQuadSoA,
        byte_len: bytes,
        alignment_bytes: 64,
        compressed: false,
    }
}

#[test]
fn kv_state_cow_forbids_speculative_spill_and_stale_restore() {
    let draft = KvState::Draft;
    assert!(!draft.can_spill_to_storage());
    assert!(draft.is_readable(1));

    let spec = draft.branch_speculative(10, 3).unwrap();
    assert!(!spec.can_spill_to_storage());
    assert!(spec.is_readable(1));

    let committed = spec.commit(11).unwrap();
    assert!(committed.can_spill_to_storage());

    let src = InstanceRef {
        id: 9,
        generation: 2,
    };
    let restoring = committed.begin_restore(5, src).unwrap();
    assert!(!restoring.is_readable(5));
    assert!(!restoring.can_spill_to_storage());

    // Stale generation CQE must be ignored without transitioning to Committed.
    let (still_restoring, applied) = restoring.complete_restore(4, 12).unwrap();
    assert!(!applied);
    assert_eq!(still_restoring, restoring);

    // Matching generation seals back into Committed.
    let (sealed, applied_ok) = restoring.complete_restore(5, 12).unwrap();
    assert!(applied_ok);
    assert_eq!(sealed, KvState::Committed { epoch: 12 });
}

#[test]
fn catalog_enforces_refines_base_and_branch_rollback() {
    let mut cat = ObjectCatalog::new();
    let base_id = ObjectId(1);
    let ref_id = ObjectId(2);

    // Registering refinement without base must fail.
    let mut orphan = PlacementUnit::new(
        ref_id,
        ObjectKey::QuantPlane {
            base_obj: base_id,
            plane_idx: 1,
            bit_range: (0, 2),
        },
        dummy_repr(1024),
    );
    orphan.refines = Some(RefinesDependency {
        base_obj: base_id,
        bit_range: (0, 2),
    });
    assert!(matches!(
        cat.register(orphan.clone()),
        Err(ObjectError::MissingBaseObject { .. })
    ));

    // Register base, then refinement succeeds.
    cat.register(PlacementUnit::new(
        base_id,
        ObjectKey::DenseProjection {
            layer: 0,
            proj_hash: 0xAA,
            tp_rank: 0,
        },
        dummy_repr(2048),
    ))
    .unwrap();
    cat.register(orphan).unwrap();
    assert_eq!(cat.dependents_of(base_id).collect::<Vec<_>>(), vec![ref_id]);

    // Active tail cannot opt into storage spilling.
    let mut bad_tail = PlacementUnit::new(
        ObjectId(3),
        ObjectKey::KvActiveTail {
            seq_id: 1,
            block_idx: 0,
        },
        dummy_repr(4096),
    );
    assert!(!bad_tail.allow_storage_spill);
    bad_tail.allow_storage_spill = true;
    assert!(matches!(
        cat.register(bad_tail),
        Err(ObjectError::SpillForbidden(ObjectId(3)))
    ));

    // Speculative branch rollback invalidates only tagged branch blocks.
    let t1 = ObjectId(4);
    cat.register(PlacementUnit::new(
        t1,
        ObjectKey::KvActiveTail {
            seq_id: 1,
            block_idx: 1,
        },
        dummy_repr(4096),
    ))
    .unwrap();
    cat.set_kv_state(
        t1,
        KvState::Speculative {
            parent_epoch: 7,
            branch_id: 99,
        },
    )
    .unwrap();
    let rolled = cat.invalidate_branch(99);
    assert_eq!(rolled, vec![t1]);
    assert_eq!(cat.kv_state(t1), Some(KvState::Invalidated));
}

#[test]
fn register_rejects_duplicate_object_key_without_mutating_state() {
    let mut cat = ObjectCatalog::new();
    let id1 = ObjectId(20);
    let id2 = ObjectId(21);
    let key = ObjectKey::KvPrefixBlock {
        prefix_hash: 0x55,
        layer_group: 1,
    };
    cat.register(PlacementUnit::new(id1, key.clone(), dummy_repr(1024)))
        .unwrap();
    assert_eq!(cat.prefix_refcount(0x55), 1);

    let err = cat
        .register(PlacementUnit::new(id2, key.clone(), dummy_repr(1024)))
        .unwrap_err();
    assert!(matches!(err, ObjectError::DuplicateKey(_)));
    assert_eq!(cat.id_for_key(&key), Some(id1));
    assert!(cat.get(id1).is_some());
    assert!(cat.get(id2).is_none());
    assert_eq!(cat.prefix_refcount(0x55), 1);
    assert_eq!(cat.kv_state(id2), None);
    assert_eq!(cat.units().count(), 1);
}
