fn main() -> anyhow::Result<()> {
    for text in std::env::args().skip(1) {
        let (embedding, codes) = mrt3_pipeline::compile_prompt(
            std::path::Path::new("models/resources/musiccoca"),
            &text,
        )?;
        println!("{:?}\n{:?}", embedding, codes);
    }
    Ok(())
}
