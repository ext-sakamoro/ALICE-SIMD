//! `AlignedVec`'s promise: its buffer starts on a 32-byte boundary (or on the
//! element's own alignment when that is larger), at every capacity and after
//! every operation that can move the buffer. The expected boundary comes from
//! the type's documented contract, not from the implementation.

// the stored values are small integers, exact in f32: equality is the check
#![allow(clippy::float_cmp)]

use alice_simd::AlignedVec;

const BOUNDARY: usize = 32;

fn on_boundary<T>(v: &AlignedVec<T>) -> bool {
    let want = BOUNDARY.max(core::mem::align_of::<T>());
    (v.as_ptr() as usize).is_multiple_of(want)
}

#[test]
fn with_capacity_is_on_the_boundary_for_every_capacity() {
    for cap in 0..=300usize {
        let v: AlignedVec<f32> = AlignedVec::with_capacity(cap);
        assert!(on_boundary(&v), "f32 cap {cap}: {:p}", v.as_ptr());
        assert!(v.capacity() >= cap);
        let b: AlignedVec<u8> = AlignedVec::with_capacity(cap);
        assert!(on_boundary(&b), "u8 cap {cap}: {:p}", b.as_ptr());
    }
}

#[test]
fn every_push_keeps_the_boundary() {
    let mut v: AlignedVec<f32> = AlignedVec::new();
    assert!(on_boundary(&v), "empty");
    for i in 0..2000u16 {
        v.push(f32::from(i));
        assert!(on_boundary(&v), "after push {i}: {:p}", v.as_ptr());
    }
    for (i, x) in (0u16..).zip(v.iter()) {
        assert_eq!(*x, f32::from(i));
    }
}

#[test]
fn reserve_extend_and_shrink_keep_the_boundary_and_the_values() {
    let mut v: AlignedVec<u8> = AlignedVec::new();
    let mut model: Vec<u8> = Vec::new();
    for round in 0..50u8 {
        let extra = usize::from(round) * 7 + 1;
        v.reserve(extra);
        assert!(on_boundary(&v), "reserve round {round}");
        assert!(v.capacity() >= v.len() + extra);
        v.extend_from_slice(&[round; 13]);
        model.extend_from_slice(&[round; 13]);
        assert!(on_boundary(&v), "extend round {round}");
        if round % 5 == 4 {
            let keep = v.len() / 2;
            v.truncate(keep);
            model.truncate(keep);
            v.shrink_to_fit();
            assert!(on_boundary(&v), "shrink round {round}");
            assert_eq!(v.capacity(), v.len());
        }
        assert_eq!(v.as_slice(), model.as_slice(), "values round {round}");
    }
    v.clear();
    v.shrink_to_fit();
    assert_eq!(v.capacity(), 0);
    assert!(on_boundary(&v), "empty after shrink");
}

#[test]
fn conversions_and_clone_land_on_the_boundary() {
    let src: Vec<f32> = (0u16..37).map(f32::from).collect();
    let a = AlignedVec::from(src.clone());
    assert!(on_boundary(&a));
    assert_eq!(a.as_slice(), src.as_slice());
    let b = AlignedVec::from(&src[..]);
    assert!(on_boundary(&b));
    let c = a.clone();
    assert!(on_boundary(&c));
    assert_eq!(c, a);
    assert_eq!(c.into_vec(), src);
    let back: Vec<f32> = b.into_iter().collect();
    assert_eq!(back, src);
}

#[repr(align(64))]
#[derive(Clone, Copy, PartialEq, Debug)]
struct Wide(u8);

#[test]
fn an_element_aligned_beyond_32_keeps_its_own_alignment() {
    let mut v: AlignedVec<Wide> = AlignedVec::new();
    for i in 0..100u8 {
        v.push(Wide(i));
        assert!((v.as_ptr() as usize).is_multiple_of(64), "Wide push {i}");
    }
    assert_eq!(v[99], Wide(99));
}

#[test]
fn zero_sized_elements_never_allocate_and_count_correctly() {
    // nothing is allocated for a zero-sized element, so every slot already fits
    let mut v: AlignedVec<()> = AlignedVec::new();
    assert_eq!(v.capacity(), usize::MAX);
    for _ in 0..1000 {
        v.push(());
    }
    assert_eq!(v.len(), 1000);
    assert_eq!(v.capacity(), usize::MAX);
    assert!(on_boundary(&v));
    assert_eq!(v.pop(), Some(()));
    assert_eq!(v.len(), 999);
    v.shrink_to_fit();
    assert_eq!(v.len(), 999);
    assert_eq!(v.capacity(), usize::MAX);
    assert_eq!(AlignedVec::<()>::with_capacity(5).capacity(), usize::MAX);
}

#[test]
fn drop_runs_once_per_element() {
    use std::rc::Rc;
    let tracker = Rc::new(());
    {
        let mut v: AlignedVec<Rc<()>> = AlignedVec::new();
        for _ in 0..100 {
            v.push(Rc::clone(&tracker));
        }
        v.truncate(40);
        assert_eq!(Rc::strong_count(&tracker), 41);
        let _ = v.pop();
        assert_eq!(Rc::strong_count(&tracker), 40);
        let w = v.clone();
        assert_eq!(Rc::strong_count(&tracker), 79);
        drop(w);
        v.clear();
        assert_eq!(Rc::strong_count(&tracker), 1);
        v.push(Rc::clone(&tracker));
        let back = v.into_vec();
        assert_eq!(Rc::strong_count(&tracker), 2);
        drop(back);
    }
    assert_eq!(Rc::strong_count(&tracker), 1);
}
