//! Every route under `/api/`, in one table. A new route is a line here and an
//! arm in `api.rs`; the compiler asks for the arm.

use percent_encoding::percent_decode_str;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Route {
    /// The only one that needs no token.
    Health,
    Vault,
    OpenVault,
    CloseFolders,
    Settings,
    PutSettings,
    Receipts,
    VerifyReceipts,
    Label,
    Readiness,
    Providers,
    Provider,
    Models,
    OpenProvider,
    /// How far a model is that June has the provider fetch.
    Fetched,
    Fetch,
    StopFetch,
    Threads,
    NewThread,
    /// What the window's bar tells at a glance.
    Today,
    News,
    NewsEvents,
    ReminderDone,
    Fact,
    Asked,
    Undo,
    /// The programs the person added.
    Tools,
    LookAtTools,
    AddTools,
    RemoveTools,
    AskAgain,
    /// The tools of June for a visiting program.
    VisitTools,
    /// What a `.june` file from here would hold.
    Carry,
    CarryFile,
    LockedFile,
    LookIntoFile,
    OpenFile,
    UndoFile,
    SwitchSkill,
    Erase,
    /// On one conversation, refused once that is fenced for erasure.
    Thread(OnThread),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OnThread {
    Detail,
    ErasurePreview,
    Events,
    StartTask,
    Seen,
    Run,
    Interrupt,
    Steer,
    Turn,
    Label,
    Branch,
    Decide,
    /// A program is in for as long as it reads the stream.
    Visit,
    VisitCall,
}

/// The method, the path after `/api/`, and what answers. `*` stands for one
/// part of the path, which the route gets decoded.
const TABLE: &[(&str, &str, Route)] = &[
    ("GET", "health", Route::Health),
    ("GET", "vault", Route::Vault),
    ("POST", "vault/open", Route::OpenVault),
    ("POST", "vault/close", Route::CloseFolders),
    ("GET", "settings", Route::Settings),
    ("PUT", "settings", Route::PutSettings),
    ("GET", "receipts", Route::Receipts),
    ("POST", "receipts/verify", Route::VerifyReceipts),
    ("POST", "label", Route::Label),
    ("POST", "readiness", Route::Readiness),
    ("GET", "providers", Route::Providers),
    ("GET", "providers/*", Route::Provider),
    ("GET", "providers/*/models", Route::Models),
    ("POST", "providers/*/open", Route::OpenProvider),
    ("GET", "providers/*/fetch", Route::Fetched),
    ("POST", "providers/*/fetch", Route::Fetch),
    ("POST", "providers/*/fetch/stop", Route::StopFetch),
    ("GET", "today", Route::Today),
    ("GET", "news", Route::News),
    ("GET", "news/events", Route::NewsEvents),
    ("POST", "reminders/done", Route::ReminderDone),
    ("POST", "facts", Route::Fact),
    ("POST", "asked/done", Route::Asked),
    ("POST", "undo", Route::Undo),
    ("GET", "tools", Route::Tools),
    ("POST", "tools/look", Route::LookAtTools),
    ("POST", "tools/add", Route::AddTools),
    ("POST", "tools/remove", Route::RemoveTools),
    ("POST", "tools/ask-again", Route::AskAgain),
    ("GET", "visits/tools", Route::VisitTools),
    ("GET", "carry", Route::Carry),
    ("GET", "carry/file", Route::CarryFile),
    ("POST", "carry/file", Route::LockedFile),
    ("POST", "carry/look", Route::LookIntoFile),
    ("POST", "carry/open", Route::OpenFile),
    ("POST", "carry/undo", Route::UndoFile),
    ("POST", "skills/switch", Route::SwitchSkill),
    ("GET", "threads", Route::Threads),
    ("POST", "threads", Route::NewThread),
    ("GET", "threads/*", Route::Thread(OnThread::Detail)),
    (
        "GET",
        "threads/*/erasure",
        Route::Thread(OnThread::ErasurePreview),
    ),
    ("POST", "threads/*/erasure", Route::Erase),
    ("GET", "threads/*/events", Route::Thread(OnThread::Events)),
    (
        "POST",
        "threads/*/tasks",
        Route::Thread(OnThread::StartTask),
    ),
    ("POST", "threads/*/seen", Route::Thread(OnThread::Seen)),
    ("POST", "threads/*/run", Route::Thread(OnThread::Run)),
    (
        "POST",
        "threads/*/interrupt",
        Route::Thread(OnThread::Interrupt),
    ),
    ("POST", "threads/*/steer", Route::Thread(OnThread::Steer)),
    ("POST", "threads/*/turns", Route::Thread(OnThread::Turn)),
    ("POST", "threads/*/label", Route::Thread(OnThread::Label)),
    ("POST", "threads/*/branch", Route::Thread(OnThread::Branch)),
    (
        "POST",
        "threads/*/outbox/*",
        Route::Thread(OnThread::Decide),
    ),
    ("POST", "threads/*/visit", Route::Thread(OnThread::Visit)),
    (
        "POST",
        "threads/*/visit/call",
        Route::Thread(OnThread::VisitCall),
    ),
];

/// The route for `method` on `path`, with the parts that `*` stood for.
pub(super) fn find(method: &str, path: &str) -> Option<(Route, Vec<String>)> {
    let asked: Vec<&str> = path.strip_prefix("/api/")?.split('/').collect();
    TABLE.iter().find_map(|(by, pattern, route)| {
        let parts: Vec<&str> = pattern.split('/').collect();
        let fits = *by == method
            && parts.len() == asked.len()
            && parts
                .iter()
                .zip(&asked)
                .all(|(part, asked)| *part == "*" || part == asked);
        let named = parts.iter().zip(&asked).filter(|(part, _)| **part == "*");
        fits.then(|| (*route, named.map(|(_, asked)| decoded(asked)).collect()))
    })
}

fn decoded(part: &str) -> String {
    percent_decode_str(part).decode_utf8_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_line_of_the_table_is_reached_by_its_own_path() {
        for (method, pattern, route) in TABLE {
            let path = format!("/api/{}", pattern.replace('*', "a%20b"));
            let parts = vec!["a b".to_owned(); pattern.matches('*').count()];
            assert_eq!(
                find(method, &path),
                Some((*route, parts)),
                "{method} {path}"
            );
        }
    }

    #[test]
    fn what_is_not_in_the_table_is_not_found() {
        for (method, path) in [
            ("GET", "/api"),
            ("GET", "/api/"),
            ("GET", "/api/vault/"),
            ("GET", "/api/vault/open"),
            ("DELETE", "/api/threads/x"),
            ("POST", "/api/threads/x/outbox"),
            ("POST", "/api/threads/x/outbox/y/z"),
            ("GET", "/api/%68ealth"),
            ("GET", "/apis/health"),
        ] {
            assert_eq!(find(method, path), None, "{method} {path}");
        }
    }
}
