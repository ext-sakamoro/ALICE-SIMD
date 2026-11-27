//! `AlignedVec<T>` — a 32-byte aligned growable array for SIMD loads.
//!
//! The buffer always starts on a 32-byte boundary (or on `align_of::<T>()`
//! when the element needs more): it is allocated with a `Layout` of that
//! alignment and reallocated with the same layout, so every capacity and every
//! operation that moves the buffer keeps the boundary. AVX2 aligned loads and
//! stores (`_mm256_load_ps`) can read it directly.
//!
//! Zero-sized elements never allocate. Converting to or from a `Vec<T>` copies
//! the elements, because a `Vec` frees with the element's own alignment.
//!
//! Growth never panics: a capacity whose byte size cannot be laid out (more
//! than `isize::MAX` bytes once rounded to the boundary) is returned as
//! [`CapacityOverflow`]. An allocator that cannot supply a valid layout goes
//! to [`handle_alloc_error`], as `Vec` does.

use alloc::alloc::{alloc, dealloc, handle_alloc_error, realloc, Layout};
use alloc::vec::Vec;
use core::marker::PhantomData;
use core::mem::{align_of, size_of};
use core::ops::{Deref, DerefMut};
use core::ptr::{self, NonNull};

/// The boundary every `AlignedVec` buffer starts on (the AVX2 register width).
pub const ALIGNED_VEC_BOUNDARY: usize = 32;

/// A requested capacity is larger than any `AlignedVec<T>` can lay out.
///
/// Returned by every operation that grows the buffer
/// ([`AlignedVec::push`], [`AlignedVec::reserve`],
/// [`AlignedVec::with_capacity`], [`AlignedVec::extend_from_slice`] and the
/// `TryFrom` conversions) when the length would pass `usize::MAX` or the
/// byte size would pass `isize::MAX` once rounded to the boundary. The vector
/// is left unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CapacityOverflow;

impl core::fmt::Display for CapacityOverflow {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("AlignedVec capacity overflow")
    }
}

impl core::error::Error for CapacityOverflow {}

/// A growable, contiguous array whose buffer starts on a 32-byte boundary.
///
/// The boundary is `max(32, align_of::<T>())`. The empty vector's pointer is
/// a dangling pointer on the same boundary, so `as_ptr()` is aligned at every
/// length, including zero.
pub struct AlignedVec<T> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    _owns: PhantomData<T>,
}

// SAFETY: AlignedVec owns its elements like Vec<T>; sending or sharing it is
// sound exactly when sending or sharing T is.
unsafe impl<T: Send> Send for AlignedVec<T> {}
// SAFETY: see above; &AlignedVec<T> only hands out &T.
unsafe impl<T: Sync> Sync for AlignedVec<T> {}

impl<T> AlignedVec<T> {
    const ALIGN: usize = if align_of::<T>() > ALIGNED_VEC_BOUNDARY {
        align_of::<T>()
    } else {
        ALIGNED_VEC_BOUNDARY
    };
    const ZST: bool = size_of::<T>() == 0;

    /// A non-null pointer on the boundary, used while nothing is allocated.
    #[inline(always)]
    const fn dangling() -> NonNull<T> {
        // SAFETY: ALIGN is a non-zero power of two, so the address is non-null;
        // it is never dereferenced for a non-zero-sized T while cap is 0.
        unsafe { NonNull::new_unchecked(ptr::without_provenance_mut::<T>(Self::ALIGN)) }
    }

    /// The largest capacity whose byte size can be laid out on the boundary
    /// (`size * cap + (ALIGN - 1) <= isize::MAX`); `usize::MAX` for a
    /// zero-sized `T`.
    const MAX_CAP: usize = if Self::ZST {
        usize::MAX
    } else {
        (isize::MAX as usize - (Self::ALIGN - 1)) / size_of::<T>()
    };

    fn try_layout(cap: usize) -> Result<Layout, CapacityOverflow> {
        size_of::<T>()
            .checked_mul(cap)
            .and_then(|bytes| Layout::from_size_align(bytes, Self::ALIGN).ok())
            .ok_or(CapacityOverflow)
    }

    /// The layout of a capacity this vector already holds.
    fn held_layout(cap: usize) -> Layout {
        debug_assert!(cap <= Self::MAX_CAP);
        // SAFETY: only called with a capacity that was laid out before
        // (`self.cap`, or a length no greater than it), so cap <= MAX_CAP:
        // the size does not overflow and, rounded up to ALIGN (a power of two),
        // stays within isize::MAX.
        unsafe { Layout::from_size_align_unchecked(size_of::<T>() * cap, Self::ALIGN) }
    }

    /// The capacity to grow to so that `additional` more elements fit after
    /// `len` (amortised doubling, at least 4, never past `MAX_CAP`), or `None`
    /// when the current capacity already fits them.
    const fn next_capacity(
        len: usize,
        cap: usize,
        additional: usize,
    ) -> Result<Option<usize>, CapacityOverflow> {
        let Some(need) = len.checked_add(additional) else {
            return Err(CapacityOverflow);
        };
        if need <= cap {
            return Ok(None);
        }
        if need > Self::MAX_CAP {
            return Err(CapacityOverflow);
        }
        let mut grown = cap.saturating_mul(2);
        if grown < need {
            grown = need;
        }
        if grown < 4 {
            grown = 4;
        }
        if grown > Self::MAX_CAP {
            grown = Self::MAX_CAP;
        }
        Ok(Some(grown))
    }

    /// Grows the buffer to exactly `new_cap` slots (`new_cap > cap`), keeping
    /// the boundary. On `Err` nothing has changed.
    fn set_capacity(&mut self, new_cap: usize) -> Result<(), CapacityOverflow> {
        debug_assert!(new_cap > self.cap);
        if Self::ZST || new_cap == self.cap {
            return Ok(());
        }
        let new_layout = Self::try_layout(new_cap)?;
        let raw = if self.cap == 0 {
            // SAFETY: new_layout has a non-zero size (T is not zero-sized, new_cap > 0).
            unsafe { alloc(new_layout) }
        } else {
            // SAFETY: ptr came from alloc/realloc with layout(cap); realloc keeps
            // that layout's alignment, and the new size is non-zero.
            unsafe {
                realloc(
                    self.ptr.as_ptr().cast(),
                    Self::held_layout(self.cap),
                    new_layout.size(),
                )
            }
        };
        self.ptr = NonNull::new(raw.cast::<T>()).unwrap_or_else(|| handle_alloc_error(new_layout));
        self.cap = new_cap;
        Ok(())
    }

    /// A vector that claims `MAX_CAP` elements and capacity but owns no
    /// buffer, to reach the overflow paths without allocating `isize::MAX`
    /// bytes. Never drop, read or write it: only growth (which fails before
    /// touching memory) and `len` / `capacity` are valid. `mem::forget` it.
    #[cfg(test)]
    pub(crate) const fn full_without_buffer() -> Self {
        Self {
            ptr: Self::dangling(),
            len: Self::MAX_CAP,
            cap: Self::MAX_CAP,
            _owns: PhantomData,
        }
    }

    /// Creates a new, empty `AlignedVec<T>` (no allocation).
    #[inline(always)]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ptr: Self::dangling(),
            len: 0,
            cap: if Self::ZST { usize::MAX } else { 0 },
            _owns: PhantomData,
        }
    }

    /// Creates a new, empty `AlignedVec<T>` with at least `cap` capacity
    /// pre-allocated.
    ///
    /// # Errors
    ///
    /// [`CapacityOverflow`] when `cap` elements cannot be laid out.
    #[inline]
    pub fn with_capacity(cap: usize) -> Result<Self, CapacityOverflow> {
        let mut v = Self::new();
        v.reserve(cap)?;
        Ok(v)
    }

    /// Makes room for at least `additional` more elements without moving the
    /// buffer again.
    ///
    /// # Errors
    ///
    /// [`CapacityOverflow`] when `len + additional` elements cannot be laid
    /// out; the vector is unchanged.
    #[inline]
    pub fn reserve(&mut self, additional: usize) -> Result<(), CapacityOverflow> {
        Self::next_capacity(self.len, self.cap, additional)?
            .map_or(Ok(()), |new_cap| self.set_capacity(new_cap))
    }

    /// Shrinks the capacity to the length (frees the buffer when empty). The
    /// buffer stays on the boundary.
    #[inline]
    pub fn shrink_to_fit(&mut self) {
        if Self::ZST || self.len == self.cap {
            return;
        }
        let len = self.len;
        if len == 0 {
            // SAFETY: cap > 0 here, so ptr came from alloc/realloc with this layout.
            unsafe { dealloc(self.ptr.as_ptr().cast(), Self::held_layout(self.cap)) };
            self.ptr = Self::dangling();
            self.cap = 0;
            return;
        }
        let new_layout = Self::held_layout(len);
        // SAFETY: ptr came from alloc/realloc with held_layout(cap); the new
        // size is non-zero and smaller, and realloc keeps the alignment.
        let raw = unsafe {
            realloc(
                self.ptr.as_ptr().cast(),
                Self::held_layout(self.cap),
                new_layout.size(),
            )
        };
        self.ptr = NonNull::new(raw.cast::<T>()).unwrap_or_else(|| handle_alloc_error(new_layout));
        self.cap = len;
    }

    /// Appends `val` to the end of the vector.
    ///
    /// # Errors
    ///
    /// [`CapacityOverflow`] (with `val` dropped) when one more element cannot
    /// be laid out; the vector is unchanged.
    #[inline]
    pub fn push(&mut self, val: T) -> Result<(), CapacityOverflow> {
        if self.len == self.cap {
            self.reserve(1)?;
        }
        // SAFETY: len < cap after growing, so the slot is inside the buffer.
        unsafe { self.ptr.as_ptr().add(self.len).write(val) };
        self.len += 1;
        Ok(())
    }

    /// Returns the number of elements in the vector.
    #[inline(always)]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the vector contains no elements.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the number of elements the vector can hold without
    /// reallocating.
    #[inline(always)]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Returns a shared slice of the contents.
    #[inline(always)]
    #[must_use]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: the first len slots are initialised and ptr is aligned and non-null.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Returns a mutable slice of the contents.
    #[inline(always)]
    pub const fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as above, and &mut self gives exclusive access.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// Clears the vector, removing all elements.
    ///
    /// The allocated capacity is retained.
    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Removes and returns the last element, or `None` if empty.
    #[inline]
    pub const fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the slot at the old len - 1 was initialised and is no longer counted.
        Some(unsafe { self.ptr.as_ptr().add(self.len).read() })
    }

    /// Extends the vector from a slice, cloning each element.
    ///
    /// # Errors
    ///
    /// [`CapacityOverflow`] when `len + other.len()` elements cannot be laid
    /// out; nothing is appended.
    #[inline]
    pub fn extend_from_slice(&mut self, other: &[T]) -> Result<(), CapacityOverflow>
    where
        T: Clone,
    {
        self.reserve(other.len())?;
        self.append_cloned(other);
        Ok(())
    }

    /// Appends clones of `other`; the capacity must already fit them.
    fn append_cloned(&mut self, other: &[T])
    where
        T: Clone,
    {
        debug_assert!(self.cap - self.len >= other.len());
        for x in other {
            // SAFETY: the caller made room; len grows one element at a time, so
            // a panicking clone leaves only initialised elements counted.
            unsafe { self.ptr.as_ptr().add(self.len).write(x.clone()) };
            self.len += 1;
        }
    }

    /// An empty vector with exactly `cap` slots, for a capacity some vector
    /// already holds (so it can be laid out).
    fn with_held_capacity(cap: usize) -> Self {
        let mut v = Self::new();
        if Self::ZST || cap == 0 {
            return v;
        }
        let layout = Self::held_layout(cap);
        // SAFETY: layout has a non-zero size (T is not zero-sized, cap > 0).
        let raw = unsafe { alloc(layout) };
        v.ptr = NonNull::new(raw.cast::<T>()).unwrap_or_else(|| handle_alloc_error(layout));
        v.cap = cap;
        v
    }

    /// Truncates the vector to `len` elements.
    ///
    /// If `len` is greater than the current length this is a no-op.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        let tail = self.len - len;
        self.len = len;
        // SAFETY: the tail slots were initialised and are no longer counted.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr().add(len),
                tail,
            ));
        }
    }

    /// Returns a raw pointer to the first element (on the boundary, dangling if
    /// empty).
    #[inline(always)]
    #[must_use]
    pub const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    /// Returns a mutable raw pointer to the first element.
    #[inline(always)]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Moves the elements into a new `Vec<T>`.
    ///
    /// This copies the elements into a fresh allocation (O(n)): a `Vec` frees
    /// its buffer with `align_of::<T>()`, so it cannot take over a buffer
    /// allocated on the 32-byte boundary.
    #[inline]
    #[must_use]
    pub fn into_vec(mut self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        // SAFETY: the len initialised elements are moved bitwise into out's
        // buffer and stop being counted here, so each is dropped exactly once.
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.as_ptr(), out.as_mut_ptr(), self.len);
            out.set_len(self.len);
        }
        self.len = 0;
        out
    }
}

impl<T> Drop for AlignedVec<T> {
    fn drop(&mut self) {
        self.truncate(0);
        if !Self::ZST && self.cap != 0 {
            // SAFETY: ptr came from alloc/realloc with layout(cap).
            unsafe { dealloc(self.ptr.as_ptr().cast(), Self::held_layout(self.cap)) };
        }
    }
}

impl<T: Clone> Clone for AlignedVec<T> {
    fn clone(&self) -> Self {
        // self.len <= self.cap, a capacity this vector already holds.
        let mut v = Self::with_held_capacity(self.len);
        v.append_cloned(self.as_slice());
        v
    }
}

impl<T: core::fmt::Debug> core::fmt::Debug for AlignedVec<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl<T: PartialEq> PartialEq for AlignedVec<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl<T: Eq> Eq for AlignedVec<T> {}

impl<T> Default for AlignedVec<T> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Deref for AlignedVec<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for AlignedVec<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T> TryFrom<Vec<T>> for AlignedVec<T> {
    type Error = CapacityOverflow;

    /// Moves the elements of `v` onto a new buffer on the 32-byte boundary.
    ///
    /// This copies the elements (O(n)) and frees `v`'s buffer: a `Vec`'s
    /// allocation is aligned only to `align_of::<T>()`, so it cannot be kept.
    /// [`CapacityOverflow`] when `v.len()` elements cannot be laid out on the
    /// boundary (`v` is dropped).
    #[inline]
    fn try_from(mut v: Vec<T>) -> Result<Self, CapacityOverflow> {
        let mut out = Self::with_capacity(v.len())?;
        // SAFETY: the elements are moved bitwise and v forgets them (set_len(0)),
        // so each is dropped exactly once, by out.
        unsafe {
            ptr::copy_nonoverlapping(v.as_ptr(), out.ptr.as_ptr(), v.len());
            out.len = v.len();
            v.set_len(0);
        }
        Ok(out)
    }
}

impl<T: Clone> TryFrom<&[T]> for AlignedVec<T> {
    type Error = CapacityOverflow;

    /// Clones the elements of `s` onto a new buffer on the 32-byte boundary.
    #[inline]
    fn try_from(s: &[T]) -> Result<Self, CapacityOverflow> {
        let mut out = Self::with_capacity(s.len())?;
        out.append_cloned(s);
        Ok(out)
    }
}

impl<T> IntoIterator for AlignedVec<T> {
    type Item = T;
    type IntoIter = alloc::vec::IntoIter<T>;

    /// Consumes the vector into an iterator over its elements.
    ///
    /// This goes through [`AlignedVec::into_vec`], so it copies the elements
    /// once (O(n)) before iterating.
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.into_vec().into_iter()
    }
}

impl<'a, T> IntoIterator for &'a AlignedVec<T> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a, T> IntoIterator for &'a mut AlignedVec<T> {
    type Item = &'a mut T;
    type IntoIter = core::slice::IterMut<'a, T>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

// ── Index impls ────────────────────────────────────────────────────────────

impl<T> core::ops::Index<usize> for AlignedVec<T> {
    type Output = T;

    #[inline(always)]
    fn index(&self, idx: usize) -> &T {
        &self.as_slice()[idx]
    }
}

impl<T> core::ops::IndexMut<usize> for AlignedVec<T> {
    #[inline(always)]
    fn index_mut(&mut self, idx: usize) -> &mut T {
        &mut self.as_mut_slice()[idx]
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn test_new_is_empty() {
        let v: AlignedVec<f32> = AlignedVec::new();
        assert!(v.is_empty());
        assert_eq!(v.len(), 0);
    }

    #[test]
    fn test_with_capacity_reserves() {
        let v: AlignedVec<f32> = AlignedVec::with_capacity(64).unwrap();
        assert!(v.is_empty());
        assert!(v.capacity() >= 64);
    }

    #[test]
    fn test_push_increases_len() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        v.push(1.0_f32).unwrap();
        v.push(2.0_f32).unwrap();
        v.push(3.0_f32).unwrap();
        assert_eq!(v.len(), 3);
    }

    #[test]
    fn test_as_slice_values() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        v.push(10.0_f32).unwrap();
        v.push(20.0_f32).unwrap();
        assert_eq!(v.as_slice(), &[10.0_f32, 20.0_f32]);
    }

    #[test]
    fn test_as_mut_slice() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        v.push(1.0_f32).unwrap();
        v.as_mut_slice()[0] = 99.0_f32;
        assert_eq!(v[0], 99.0_f32);
    }

    #[test]
    fn test_clear_resets_len() {
        let mut v: AlignedVec<i32> = AlignedVec::new();
        v.push(1).unwrap();
        v.push(2).unwrap();
        let old_cap = v.capacity();
        v.clear();
        assert!(v.is_empty());
        assert!(v.capacity() >= old_cap); // capacity must not shrink
    }

    #[test]
    fn test_default_is_empty() {
        let v: AlignedVec<u8> = AlignedVec::default();
        assert!(v.is_empty());
    }

    #[test]
    fn test_i32_push_and_index() {
        let mut v: AlignedVec<i32> = AlignedVec::new();
        for i in 0..8_i32 {
            v.push(i).unwrap();
        }
        assert_eq!(v[4], 4);
        assert_eq!(v.len(), 8);
    }

    #[test]
    fn test_u8_type() {
        let mut v: AlignedVec<u8> = AlignedVec::new();
        v.push(255_u8).unwrap();
        assert_eq!(v[0], 255_u8);
    }

    #[test]
    fn test_pop_returns_last() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        v.push(1.0_f32).unwrap();
        v.push(2.0_f32).unwrap();
        assert_eq!(v.pop(), Some(2.0_f32));
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn test_pop_on_empty() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        assert_eq!(v.pop(), None);
    }

    #[test]
    fn test_extend_from_slice() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        v.extend_from_slice(&[1.0_f32, 2.0, 3.0]).unwrap();
        assert_eq!(v.len(), 3);
        assert_eq!(v.as_slice(), &[1.0_f32, 2.0, 3.0]);
    }

    #[test]
    fn test_truncate() {
        let mut v: AlignedVec<i32> = AlignedVec::try_from(vec![1, 2, 3, 4, 5]).unwrap();
        v.truncate(3);
        assert_eq!(v.len(), 3);
        assert_eq!(v[2], 3);
    }

    #[test]
    fn test_deref_iter() {
        let mut v: AlignedVec<i32> = AlignedVec::new();
        for i in 0..4_i32 {
            v.push(i).unwrap();
        }
        let sum: i32 = v.iter().sum();
        assert_eq!(sum, 6);
    }

    #[test]
    fn test_from_vec() {
        let src = alloc::vec![1.0_f32, 2.0, 3.0];
        let v: AlignedVec<f32> = AlignedVec::try_from(src).unwrap();
        assert_eq!(v.len(), 3);
    }

    #[test]
    fn test_into_vec() {
        let mut v: AlignedVec<u32> = AlignedVec::new();
        v.push(42_u32).unwrap();
        let inner = v.into_vec();
        assert_eq!(inner, alloc::vec![42_u32]);
    }
}

// ── Boundary oracle ────────────────────────────────────────────────────────
//
// The promise: the buffer starts on a 32-byte boundary (or on the element's own
// alignment when that is larger), at every capacity and after every operation
// that can move the buffer. The expected boundary comes from the documented
// contract, not from the implementation. Kept in the crate (not tests/) so the
// no_std + libm configuration, which builds the cdylib, compiles it too.

#[cfg(test)]
// the stored values are small integers, exact in f32: equality is the check
#[allow(clippy::float_cmp)]
mod boundary {
    use super::AlignedVec;
    use alloc::vec::Vec;

    const BOUNDARY: usize = 32;

    fn on_boundary<T>(v: &AlignedVec<T>) -> bool {
        let want = BOUNDARY.max(core::mem::align_of::<T>());
        (v.as_ptr() as usize).is_multiple_of(want)
    }

    #[test]
    fn with_capacity_is_on_the_boundary_for_every_capacity() {
        for cap in 0..=300usize {
            let v: AlignedVec<f32> = AlignedVec::with_capacity(cap).unwrap();
            assert!(on_boundary(&v), "f32 cap {cap}: {:p}", v.as_ptr());
            assert!(v.capacity() >= cap);
            let b: AlignedVec<u8> = AlignedVec::with_capacity(cap).unwrap();
            assert!(on_boundary(&b), "u8 cap {cap}: {:p}", b.as_ptr());
        }
    }

    #[test]
    fn every_push_keeps_the_boundary() {
        let mut v: AlignedVec<f32> = AlignedVec::new();
        assert!(on_boundary(&v), "empty");
        for i in 0..2000u16 {
            v.push(f32::from(i)).unwrap();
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
            v.reserve(extra).unwrap();
            assert!(on_boundary(&v), "reserve round {round}");
            assert!(v.capacity() >= v.len() + extra);
            v.extend_from_slice(&[round; 13]).unwrap();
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
        let a = AlignedVec::try_from(src.clone()).unwrap();
        assert!(on_boundary(&a));
        assert_eq!(a.as_slice(), src.as_slice());
        let b = AlignedVec::try_from(&src[..]).unwrap();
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
            v.push(Wide(i)).unwrap();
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
            v.push(()).unwrap();
        }
        assert_eq!(v.len(), 1000);
        assert_eq!(v.capacity(), usize::MAX);
        assert!(on_boundary(&v));
        assert_eq!(v.pop(), Some(()));
        assert_eq!(v.len(), 999);
        v.shrink_to_fit();
        assert_eq!(v.len(), 999);
        assert_eq!(v.capacity(), usize::MAX);
        assert_eq!(
            AlignedVec::<()>::with_capacity(5).unwrap().capacity(),
            usize::MAX
        );
    }

    #[test]
    fn drop_runs_once_per_element() {
        use alloc::rc::Rc;
        let tracker = Rc::new(());
        {
            let mut v: AlignedVec<Rc<()>> = AlignedVec::new();
            for _ in 0..100 {
                v.push(Rc::clone(&tracker)).unwrap();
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
            v.push(Rc::clone(&tracker)).unwrap();
            let back = v.into_vec();
            assert_eq!(Rc::strong_count(&tracker), 2);
            drop(back);
        }
        assert_eq!(Rc::strong_count(&tracker), 1);
    }
}

/// Every growth path returns `CapacityOverflow` instead of panicking, leaves
/// the vector unchanged, and the cap it grows to never passes the largest
/// layout `Layout::from_size_align` accepts on the boundary.
#[cfg(test)]
mod overflow {
    use super::{AlignedVec, CapacityOverflow, ALIGNED_VEC_BOUNDARY};
    use alloc::vec;
    use core::alloc::Layout;
    use core::mem::{forget, size_of};

    #[repr(align(64))]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Wide(u8);

    /// oracle: `Layout::from_size_align` itself (size rounded up to the
    /// alignment must not pass `isize::MAX`), not `MAX_CAP`'s formula.
    fn layout_ok<T>(cap: usize, align: usize) -> bool {
        size_of::<T>()
            .checked_mul(cap)
            .is_some_and(|bytes| Layout::from_size_align(bytes, align).is_ok())
    }

    #[test]
    fn max_cap_is_the_largest_capacity_the_layout_accepts() {
        let u8_max = AlignedVec::<u8>::MAX_CAP;
        assert!(layout_ok::<u8>(u8_max, ALIGNED_VEC_BOUNDARY));
        assert!(!layout_ok::<u8>(u8_max + 1, ALIGNED_VEC_BOUNDARY));
        let f32_max = AlignedVec::<f32>::MAX_CAP;
        assert!(layout_ok::<f32>(f32_max, ALIGNED_VEC_BOUNDARY));
        assert!(!layout_ok::<f32>(f32_max + 1, ALIGNED_VEC_BOUNDARY));
        let wide_max = AlignedVec::<Wide>::MAX_CAP;
        assert!(layout_ok::<Wide>(wide_max, 64));
        assert!(!layout_ok::<Wide>(wide_max + 1, 64));
        assert_eq!(AlignedVec::<()>::MAX_CAP, usize::MAX);
        assert!(AlignedVec::<u8>::try_layout(u8_max).is_ok());
        assert_eq!(
            AlignedVec::<u8>::try_layout(u8_max + 1),
            Err(CapacityOverflow)
        );
    }

    #[test]
    fn with_capacity_usize_max_is_an_error() {
        assert_eq!(
            AlignedVec::<f32>::with_capacity(usize::MAX),
            Err(CapacityOverflow)
        );
        assert_eq!(
            AlignedVec::<u8>::with_capacity(usize::MAX),
            Err(CapacityOverflow)
        );
        assert_eq!(
            AlignedVec::<Wide>::with_capacity(usize::MAX),
            Err(CapacityOverflow)
        );
        let one_past = AlignedVec::<u8>::MAX_CAP + 1;
        assert_eq!(
            AlignedVec::<u8>::with_capacity(one_past),
            Err(CapacityOverflow)
        );
        // zero-sized elements never lay out a buffer: any capacity fits
        assert_eq!(
            AlignedVec::<()>::with_capacity(usize::MAX).map(|v| v.capacity()),
            Ok(usize::MAX)
        );
    }

    #[test]
    fn reserve_huge_is_an_error_and_leaves_the_vector_unchanged() {
        let mut v = AlignedVec::<f32>::new();
        v.extend_from_slice(&[1.0, 2.0, 3.0]).unwrap();
        let (ptr, len, cap) = (v.as_ptr(), v.len(), v.capacity());
        for extra in [usize::MAX, usize::MAX - 2, AlignedVec::<f32>::MAX_CAP] {
            assert_eq!(v.reserve(extra), Err(CapacityOverflow), "reserve {extra}");
            assert_eq!((v.as_ptr(), v.len(), v.capacity()), (ptr, len, cap));
            assert_eq!(v.as_slice(), &[1.0, 2.0, 3.0]);
        }
        assert_eq!(v.extend_from_slice(&[4.0]), Ok(()));
    }

    /// The wasm32 case: a byte vector near `isize::MAX` (2 GiB there) is full;
    /// one more push cannot be laid out.
    #[test]
    fn push_past_the_largest_layout_is_an_error() {
        let mut v = AlignedVec::<u8>::full_without_buffer();
        assert_eq!(v.push(7), Err(CapacityOverflow));
        assert_eq!(v.extend_from_slice(&[7]), Err(CapacityOverflow));
        assert_eq!(v.reserve(1), Err(CapacityOverflow));
        assert_eq!(
            (v.len(), v.capacity()),
            (AlignedVec::<u8>::MAX_CAP, AlignedVec::<u8>::MAX_CAP)
        );
        forget(v);

        let mut w = AlignedVec::<Wide>::full_without_buffer();
        assert_eq!(w.push(Wide(1)), Err(CapacityOverflow));
        forget(w);
    }

    #[test]
    fn push_past_usize_max_zero_sized_elements_is_an_error() {
        let mut z = AlignedVec::<()>::full_without_buffer();
        assert_eq!(z.len(), usize::MAX);
        assert_eq!(z.push(()), Err(CapacityOverflow));
        assert_eq!(z.len(), usize::MAX);
        forget(z);
    }

    #[test]
    fn next_capacity_doubles_floors_at_four_and_clamps_to_max_cap() {
        type V = AlignedVec<u8>;
        let max = V::MAX_CAP;
        assert_eq!(V::next_capacity(0, 0, 1), Ok(Some(4)));
        assert_eq!(V::next_capacity(4, 4, 1), Ok(Some(8)));
        assert_eq!(V::next_capacity(4, 4, 100), Ok(Some(104)));
        assert_eq!(V::next_capacity(3, 8, 5), Ok(None));
        // doubling would pass the largest layout: clamp, do not fail
        assert_eq!(V::next_capacity(max / 2 + 1, max / 2 + 1, 1), Ok(Some(max)));
        assert_eq!(V::next_capacity(max - 1, max - 1, 1), Ok(Some(max)));
        assert_eq!(V::next_capacity(max, max, 1), Err(CapacityOverflow));
        assert_eq!(V::next_capacity(0, 0, max + 1), Err(CapacityOverflow));
        assert_eq!(
            V::next_capacity(usize::MAX, usize::MAX, 1),
            Err(CapacityOverflow)
        );
        assert_eq!(V::next_capacity(1, 4, usize::MAX), Err(CapacityOverflow));
    }

    #[test]
    fn conversions_and_clone_round_trip() {
        let src = vec![1_u32, 2, 3];
        let a = AlignedVec::try_from(src.clone()).unwrap();
        let b = AlignedVec::try_from(&src[..]).unwrap();
        let c = a.clone();
        assert_eq!(a.as_slice(), &src[..]);
        assert_eq!(b, a);
        assert_eq!(c, a);
        assert_eq!(c.capacity(), 3);
        assert_eq!(c.as_ptr() as usize % ALIGNED_VEC_BOUNDARY, 0);
        let e0 = AlignedVec::<u32>::new();
        let empty = e0.clone();
        assert_eq!((empty.len(), empty.capacity()), (0, 0));
        assert_eq!(empty, e0);
    }

    #[test]
    fn capacity_overflow_displays_and_is_an_error() {
        extern crate std;
        use std::string::ToString;
        assert_eq!(CapacityOverflow.to_string(), "AlignedVec capacity overflow");
        let e: &dyn core::error::Error = &CapacityOverflow;
        assert!(e.source().is_none());
    }
}
