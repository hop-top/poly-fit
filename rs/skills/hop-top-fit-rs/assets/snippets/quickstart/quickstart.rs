//! One fit session with an in-process adapter; prints one line.
//! Needs `tokio`, `async-trait` and `serde_yaml` in your own Cargo.toml.

use async_trait::async_trait;
use hop_top_fit::{Adapter, Advice, CompositeScorer, FitError, Session, StubAdvisor};
use std::collections::BTreeMap;

struct Echo;

#[async_trait]
impl Adapter for Echo {
    async fn call(
        &self,
        prompt: &str,
        _advice: &Advice,
    ) -> Result<(String, BTreeMap<String, serde_yaml::Value>), FitError> {
        Ok((format!("echo: {prompt}"), BTreeMap::new()))
    }
}

pub async fn demo() -> Result<String, FitError> {
    let scorer = CompositeScorer::from_dimensions(&["accuracy"])?;
    let mut session = Session::new(StubAdvisor::new("static"), Echo, scorer);
    let r = session.run("hello", BTreeMap::new()).await?;
    Ok(format!(
        "output={} score={:.1} domain={}\n",
        r.output,
        r.reward.score.unwrap_or(f64::NAN),
        r.trace.advice.domain
    ))
}

#[tokio::main]
async fn main() -> Result<(), FitError> {
    print!("{}", demo().await?);
    Ok(())
}
