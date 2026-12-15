//! Secure random bytes from the crypto provider's system generator.

/// `N` bytes from the operating system's secure generator.
pub fn bytes<const N: usize>() -> [u8; N] {
    let mut bytes = [0; N];
    crate::net::crypto_provider()
        .secure_random
        .fill(&mut bytes)
        .expect("the system's secure generator is available");
    bytes
}

/// `N` random bytes as lowercase hex.
pub fn hex<const N: usize>() -> String {
    june_core::hex(&bytes::<N>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_differ_and_render_as_hex() {
        let (a, b) = (hex::<16>(), hex::<16>());
        assert_eq!(a.len(), 32);
        assert!(
            a.bytes()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
        );
        assert_ne!(a, b);
    }
}
