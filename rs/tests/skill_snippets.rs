//! Runs the agent-skill snippets and compares their output with the
//! `.expected` file beside each.

#[allow(dead_code)]
#[path = "../skills/hop-top-fit-rs/assets/snippets/quickstart/quickstart.rs"]
mod quickstart;

#[tokio::test]
async fn quickstart_matches_expected() {
    let want =
        include_str!("../skills/hop-top-fit-rs/assets/snippets/quickstart/quickstart.expected");
    assert_eq!(quickstart::demo().await.unwrap(), want);
}
