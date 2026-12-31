//! The programs the person adds to June: a look first, which keeps nothing,
//! and then exactly what they saw.

use http::StatusCode;
use hyper::body::Incoming;
use serde_json::{Value, json};

use super::App;
use crate::added::{self, Around, CHANGING, Looked, Program};
use crate::web::{self, HttpError, Resp};

impl App {
    /// Every program added so far.
    pub(super) async fn added(&self) -> Result<Resp, HttpError> {
        let programs = added::read(&self.config_dir).await;
        Ok(told(&programs.map_err(HttpError::internal)?))
    }

    /// What a program is and may do, for the person to decide on.
    pub(super) async fn look_at_tools(&self, body: Incoming) -> Result<Resp, HttpError> {
        let asked = web::json(body).await?;
        let programs = added::read(&self.config_dir).await;
        let programs = programs.map_err(HttpError::internal)?;
        let looked = self.look(&asked, programs).await?;
        Ok(web::json_response(StatusCode::OK, &looked.told()))
    }

    /// Adds what the person saw: June looks once more, and if anything at all
    /// differs, adds nothing.
    pub(super) async fn add_tools(&self, body: Incoming) -> Result<Resp, HttpError> {
        let asked = web::json(body).await?;
        let _alone = CHANGING.lock().await;
        let programs = added::read(&self.config_dir).await;
        let programs = programs.map_err(HttpError::internal)?;
        let looked = self.look(&asked, programs.clone()).await?;
        if asked["seal"] != looked.seal().as_str() {
            let why = "this program is not what you looked at: look at it again";
            return Err(HttpError::new(409, why));
        }
        let chosen = asked.get("tools").map(|tools| {
            let named: Option<Vec<String>> = serde_json::from_value(tools.clone()).ok();
            named.ok_or_else(|| HttpError::new(400, "`tools` is a list of names"))
        });
        let mut program = looked.program;
        let wrong = |why| HttpError::new(400, why);
        program
            .choose(chosen.transpose()?.as_deref())
            .map_err(wrong)?;
        let programs = added::with(programs, program).map_err(wrong)?;
        self.keep(programs).await
    }

    pub(super) async fn remove_tools(&self, body: Incoming) -> Result<Resp, HttpError> {
        let asked = web::json(body).await?;
        let _alone = CHANGING.lock().await;
        let programs = added::read(&self.config_dir).await;
        let mut programs = programs.map_err(HttpError::internal)?;
        let before = programs.len();
        programs.retain(|program| asked["name"] != program.name.as_str());
        if programs.len() == before {
            return Err(HttpError::new(404, "no such program"));
        }
        self.keep(programs).await
    }

    /// Takes back every yes to an address that a program had.
    pub(super) async fn ask_again(&self, body: Incoming) -> Result<Resp, HttpError> {
        let asked = web::json(body).await?;
        let _alone = CHANGING.lock().await;
        let programs = added::read(&self.config_dir).await;
        let mut programs = programs.map_err(HttpError::internal)?;
        let mut all = programs.iter_mut();
        let program = all.find(|program| asked["name"] == program.name.as_str());
        let program = program.ok_or_else(|| HttpError::new(404, "no such program"))?;
        program.allowed.clear();
        self.keep(programs).await
    }

    async fn look(&self, asked: &Value, there: Vec<Program>) -> Result<Looked, HttpError> {
        let Some(line) = asked["line"].as_str().map(str::to_owned) else {
            return Err(HttpError::new(400, "`line` is required"));
        };
        let folder = asked["folder"].as_str().map(str::to_owned);
        let (home, config) = (self.home.clone(), self.config_dir.clone());
        let vault = self.vault.get();
        let looked = tokio::task::spawn_blocking(move || {
            let around = Around {
                home: &home,
                config: &config,
                vault: vault.as_deref(),
            };
            Program::look(&line, folder.as_deref(), &around, &there)
        });
        let looked = looked.await.map_err(HttpError::internal)?;
        looked.map_err(|why| HttpError::new(400, why))
    }

    /// Writes the list and offers it from the next message on.
    async fn keep(&self, programs: Vec<Program>) -> Result<Resp, HttpError> {
        let written = added::write(&self.config_dir, &programs).await;
        written.map_err(HttpError::internal)?;
        let answer = told(&programs);
        self.chat.catalog.add_all(programs);
        Ok(answer)
    }
}

fn told(programs: &[Program]) -> Resp {
    let programs: Vec<_> = programs.iter().map(Program::told).collect();
    web::json_response(StatusCode::OK, &json!({ "programs": programs }))
}
