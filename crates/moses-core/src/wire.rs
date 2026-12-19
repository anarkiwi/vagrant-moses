//! Fixed-layout little-endian bytes for device state: canonical forms and save/load.

/// A value with a fixed-size little-endian form.
pub trait Wire: Sized {
    const LEN: usize;
    fn put(&self, out: &mut Vec<u8>);
    fn take(r: &mut &[u8]) -> Self;
}

macro_rules! int_wire {
    ($($t:ty),*) => {$(
        impl Wire for $t {
            const LEN: usize = std::mem::size_of::<$t>();
            fn put(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn take(r: &mut &[u8]) -> Self {
                let (head, tail) = r.split_at(Self::LEN);
                *r = tail;
                <$t>::from_le_bytes(head.try_into().unwrap())
            }
        }
    )*};
}

int_wire!(u8, u16, u32, i32, u64, i64, u128);

impl Wire for bool {
    const LEN: usize = 1;
    fn put(&self, out: &mut Vec<u8>) {
        out.push(*self as u8);
    }
    fn take(r: &mut &[u8]) -> Self {
        u8::take(r) != 0
    }
}

impl<T: Wire + Copy + Default, const N: usize> Wire for [T; N] {
    const LEN: usize = T::LEN * N;
    fn put(&self, out: &mut Vec<u8>) {
        self.iter().for_each(|v| v.put(out));
    }
    fn take(r: &mut &[u8]) -> Self {
        let mut a = [T::default(); N];
        a.iter_mut().for_each(|v| *v = T::take(r));
        a
    }
}

/// Take `n` raw bytes.
pub fn take_bytes<'a>(r: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (head, tail) = r.split_at(n);
    *r = tail;
    head
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let mut out = Vec::new();
        (-5i64).put(&mut out);
        true.put(&mut out);
        [1u16, 2, 3].put(&mut out);
        assert_eq!(out.len(), i64::LEN + bool::LEN + <[u16; 3]>::LEN);
        let mut r = &out[..];
        assert_eq!(i64::take(&mut r), -5);
        assert!(bool::take(&mut r));
        assert_eq!(<[u16; 3]>::take(&mut r), [1, 2, 3]);
        assert_eq!(take_bytes(&mut r, 0), &[] as &[u8]);
    }
}
