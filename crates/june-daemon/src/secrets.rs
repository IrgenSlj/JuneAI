//! The secrets port: where API keys live.
//!
//! On macOS keys live in the login Keychain under the service `ai.june.app`,
//! the same service the retired app used. Elsewhere there is no store yet and
//! every call says so. Tests and `--memory-secrets` use a memory store that
//! forgets on exit.
//!
//! Keys are never read from environment variables: `ANTHROPIC_API_KEY` and its
//! kin are ignored on purpose, so a key cannot leak through a process
//! environment or a shell history.
//!
//! The calls are blocking and may wait on a macOS permission prompt. Async
//! callers go through `tokio::task::spawn_blocking`.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

/// The Keychain service June stores keys under.
pub const SERVICE: &str = "ai.june.app";

/// Where one value is kept: a route's key at `route:<id>`, the id of that
/// key at `key-id:<id>`, and the id given to a key saved before ids at
/// `key-id-adopted:<id>`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Account(String);

impl Account {
    /// The account for a route id. The whole account must be 1 to 128 bytes of
    /// `a-z0-9:._-`, starting with a letter or digit.
    pub fn for_route(id: &str) -> Result<Self, SecretsError> {
        Self::named("route", id)
    }

    pub fn key_id(id: &str) -> Result<Self, SecretsError> {
        Self::named("key-id", id)
    }

    pub fn adopted_key_id(id: &str) -> Result<Self, SecretsError> {
        Self::named("key-id-adopted", id)
    }

    fn named(kind: &str, id: &str) -> Result<Self, SecretsError> {
        let account = format!("{kind}:{id}");
        let valid = account.len() <= 128
            && account.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b':' | b'.' | b'_' | b'-')
            });
        if id.is_empty() || !valid {
            return Err(SecretsError::InvalidAccount);
        }
        Ok(Self(account))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// An API key. It has no `Display` and no `Serialize`, and its `Debug` hides it.
#[derive(Clone)]
pub struct Secret(String);

impl Secret {
    /// Trims surrounding ASCII whitespace, then requires 1..=1024 bytes of
    /// printable ASCII without spaces (0x21..=0x7E).
    pub fn parse(raw: &str) -> Result<Self, SecretsError> {
        let trimmed = raw.trim_matches(|c: char| c.is_ascii_whitespace());
        if trimmed.is_empty() {
            return Err(SecretsError::InvalidSecret("the key is empty"));
        }
        if trimmed.len() > 1024 {
            return Err(SecretsError::InvalidSecret(
                "the key is longer than 1024 characters",
            ));
        }
        if !trimmed.bytes().all(|byte| (0x21..=0x7E).contains(&byte)) {
            return Err(SecretsError::InvalidSecret(
                "the key must be one line of printable characters without spaces",
            ));
        }
        Ok(Self(trimmed.to_owned()))
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("Secret(..)")
    }
}

/// Why a secrets call failed. `Display` never includes a secret value.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SecretsError {
    InvalidAccount,
    InvalidSecret(&'static str),
    Unavailable(String),
    Store(String),
}

impl fmt::Display for SecretsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAccount => formatter.write_str("that is not a valid key account"),
            Self::InvalidSecret(reason) => formatter.write_str(reason),
            Self::Unavailable(message) | Self::Store(message) => formatter.write_str(message),
        }
    }
}

impl std::error::Error for SecretsError {}

/// A place that keeps keys.
pub trait Secrets: Send + Sync {
    fn get(&self, account: &Account) -> Result<Option<Secret>, SecretsError>;
    fn set(&self, account: &Account, secret: &Secret) -> Result<(), SecretsError>;
    /// Deletes the key without reading it, so a corrupt entry can still go.
    /// True when something was deleted; a missing key is `Ok(false)`.
    fn remove(&self, account: &Account) -> Result<bool, SecretsError>;
    /// Whether a key is stored. Stores that can answer without decrypting the
    /// key should: this is what readiness polling uses.
    fn contains(&self, account: &Account) -> Result<bool, SecretsError> {
        self.get(account).map(|secret| secret.is_some())
    }
    /// A phrase for messages: "the Keychain", "memory".
    fn place(&self) -> &'static str;
    /// False when the platform has no key store, so a caller can refuse
    /// before prompting for a key.
    fn available(&self) -> bool {
        true
    }
}

/// Keys held in memory only.
#[derive(Default)]
pub struct MemorySecrets {
    entries: Mutex<HashMap<String, String>>,
}

impl MemorySecrets {
    pub fn new() -> Self {
        Self::default()
    }

    fn entries(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.entries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Secrets for MemorySecrets {
    fn get(&self, account: &Account) -> Result<Option<Secret>, SecretsError> {
        Ok(self
            .entries()
            .get(account.as_str())
            .map(|value| Secret(value.clone())))
    }

    fn set(&self, account: &Account, secret: &Secret) -> Result<(), SecretsError> {
        self.entries()
            .insert(account.as_str().to_owned(), secret.expose().to_owned());
        Ok(())
    }

    fn remove(&self, account: &Account) -> Result<bool, SecretsError> {
        Ok(self.entries().remove(account.as_str()).is_some())
    }

    fn contains(&self, account: &Account) -> Result<bool, SecretsError> {
        Ok(self.entries().contains_key(account.as_str()))
    }

    fn place(&self) -> &'static str {
        "memory"
    }
}

/// errSecItemNotFound.
#[cfg(target_os = "macos")]
const NOT_FOUND: i32 = -25300;

/// The macOS login Keychain.
#[cfg(target_os = "macos")]
pub struct Keychain {
    service: &'static str,
}

#[cfg(target_os = "macos")]
impl Keychain {
    pub fn new() -> Self {
        Self::with_service(SERVICE)
    }

    pub fn with_service(service: &'static str) -> Self {
        Self { service }
    }
}

#[cfg(target_os = "macos")]
impl Default for Keychain {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(target_os = "macos")]
impl Secrets for Keychain {
    fn get(&self, account: &Account) -> Result<Option<Secret>, SecretsError> {
        use security_framework::passwords::{PasswordOptions, generic_password};
        let options = PasswordOptions::new_generic_password(self.service, account.as_str());
        match generic_password(options) {
            Ok(bytes) => {
                let parsed = String::from_utf8(bytes)
                    .ok()
                    .and_then(|text| Secret::parse(&text).ok());
                parsed.map(Some).ok_or_else(|| {
                    SecretsError::Store(format!(
                        "the stored key for {} is not a one-line key; set it again",
                        account.as_str()
                    ))
                })
            }
            Err(error) if error.code() == NOT_FOUND => Ok(None),
            Err(error) => Err(SecretsError::Store(format!(
                "the Keychain refused: {error}"
            ))),
        }
    }

    fn set(&self, account: &Account, secret: &Secret) -> Result<(), SecretsError> {
        use security_framework::passwords::set_generic_password;
        set_generic_password(self.service, account.as_str(), secret.expose().as_bytes())
            .map_err(|error| SecretsError::Store(format!("the Keychain refused: {error}")))?;
        match self.get(account)? {
            Some(stored) if stored.expose() == secret.expose() => Ok(()),
            _ => Err(SecretsError::Store(
                "the Keychain did not keep the key as written".to_owned(),
            )),
        }
    }

    fn remove(&self, account: &Account) -> Result<bool, SecretsError> {
        use security_framework::passwords::delete_generic_password;
        match delete_generic_password(self.service, account.as_str()) {
            Ok(()) => Ok(true),
            Err(error) if error.code() == NOT_FOUND => Ok(false),
            Err(error) => Err(SecretsError::Store(format!(
                "the Keychain refused: {error}"
            ))),
        }
    }

    /// An attributes-only search: the key itself is never loaded.
    fn contains(&self, account: &Account) -> Result<bool, SecretsError> {
        use security_framework::item::{ItemClass, ItemSearchOptions};
        let found = ItemSearchOptions::new()
            .class(ItemClass::generic_password())
            .service(self.service)
            .account(account.as_str())
            .load_attributes(true)
            .load_data(false)
            .limit(1)
            .search();
        match found {
            Ok(results) => Ok(!results.is_empty()),
            Err(error) if error.code() == NOT_FOUND => Ok(false),
            Err(error) => Err(SecretsError::Store(format!(
                "the Keychain refused: {error}"
            ))),
        }
    }

    fn place(&self) -> &'static str {
        "the Keychain"
    }
}

/// No key store on this platform yet.
#[cfg(not(target_os = "macos"))]
pub struct NoSecrets;

#[cfg(not(target_os = "macos"))]
impl NoSecrets {
    fn unavailable() -> SecretsError {
        SecretsError::Unavailable("key storage is not available on this platform yet".to_owned())
    }
}

#[cfg(not(target_os = "macos"))]
impl Secrets for NoSecrets {
    fn get(&self, _account: &Account) -> Result<Option<Secret>, SecretsError> {
        Err(Self::unavailable())
    }

    fn set(&self, _account: &Account, _secret: &Secret) -> Result<(), SecretsError> {
        Err(Self::unavailable())
    }

    fn remove(&self, _account: &Account) -> Result<bool, SecretsError> {
        Err(Self::unavailable())
    }

    fn place(&self) -> &'static str {
        "no key store"
    }

    fn available(&self) -> bool {
        false
    }
}

/// The store a normal run uses: the Keychain on macOS, nothing elsewhere.
pub fn platform_default() -> Arc<dyn Secrets> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(Keychain::new())
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(NoSecrets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn account(id: &str) -> Account {
        Account::for_route(id).unwrap()
    }

    fn secret(raw: &str) -> Secret {
        Secret::parse(raw).unwrap()
    }

    /// What every store must do. Cleans up after itself.
    fn contract(store: &dyn Secrets, first: &str, second: &str) {
        let one = account(first);
        let two = account(second);
        store.remove(&one).unwrap();
        store.remove(&two).unwrap();

        assert!(store.get(&one).unwrap().is_none());
        assert!(!store.contains(&one).unwrap());
        assert!(!store.remove(&one).unwrap());

        store.set(&one, &secret("key-one-0123")).unwrap();
        assert!(store.contains(&one).unwrap());
        assert!(!store.contains(&two).unwrap());
        assert_eq!(store.get(&one).unwrap().unwrap().expose(), "key-one-0123");

        store.set(&one, &secret("key-one-replaced")).unwrap();
        assert_eq!(
            store.get(&one).unwrap().unwrap().expose(),
            "key-one-replaced"
        );

        store.set(&two, &secret("key-two-9876")).unwrap();
        assert_eq!(
            store.get(&one).unwrap().unwrap().expose(),
            "key-one-replaced"
        );
        assert_eq!(store.get(&two).unwrap().unwrap().expose(), "key-two-9876");

        let awkward = r#"a"b\c$d'e`f$(x)%s"#;
        store.set(&two, &secret(awkward)).unwrap();
        assert_eq!(store.get(&two).unwrap().unwrap().expose(), awkward);

        assert!(store.remove(&one).unwrap());
        assert!(!store.remove(&one).unwrap());
        assert!(!store.contains(&one).unwrap());
        assert!(store.get(&one).unwrap().is_none());
        assert!(store.contains(&two).unwrap());
        assert!(store.remove(&two).unwrap());
        assert!(!store.contains(&two).unwrap());
        assert!(store.get(&two).unwrap().is_none());
    }

    #[test]
    fn memory_store_keeps_the_contract() {
        contract(&MemorySecrets::new(), "alpha", "beta");
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "uses the real login Keychain under the service ai.june.test"]
    fn keychain_keeps_the_contract() {
        contract(
            &Keychain::with_service("ai.june.test"),
            "contract-a",
            "contract-b",
        );
    }

    #[test]
    fn accounts_are_checked() {
        assert_eq!(account("anthropic").as_str(), "route:anthropic");
        assert_eq!(account("opencode-zen").as_str(), "route:opencode-zen");
        let long = "a".repeat(128 - "route:".len());
        assert!(Account::for_route(&long).is_ok());
        for bad in ["", "Upper", " space", "a b", "a/b", "é", &"a".repeat(123)] {
            assert_eq!(
                Account::for_route(bad),
                Err(SecretsError::InvalidAccount),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn secrets_are_checked() {
        assert_eq!(secret("  abc  \n").expose(), "abc");
        assert!(Secret::parse("").is_err());
        assert!(Secret::parse(" \t\r\n").is_err());
        assert!(Secret::parse("two words").is_err());
        assert!(Secret::parse("tab\tinside").is_err());
        assert!(Secret::parse("two\nlines").is_err());
        assert!(Secret::parse("caf\u{e9}").is_err());
        assert!(Secret::parse(&"k".repeat(1024)).is_ok());
        assert!(Secret::parse(&"k".repeat(1025)).is_err());
    }

    #[test]
    fn nothing_prints_a_secret() {
        let value = secret("super-secret-value");
        assert_eq!(format!("{value:?}"), "Secret(..)");
        for error in [
            SecretsError::InvalidAccount,
            SecretsError::InvalidSecret("the key is empty"),
            SecretsError::Unavailable("no".to_owned()),
            SecretsError::Store("the Keychain refused: x".to_owned()),
        ] {
            assert!(!error.to_string().contains("super-secret-value"));
        }
    }
}
