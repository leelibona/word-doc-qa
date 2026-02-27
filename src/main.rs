mod data;
mod model;
mod training;
mod inference;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        println!("Usage:");
        println!("  cargo run -- train");
        println!("  cargo run -- ask \"your question here\"");
        return;
    }

    match args[1].as_str() {
        "train" => {
            println!("Starting training...");
            training::run_training();
        }
        "ask" => {
            if args.len() < 3 {
                println!("Please provide a question: cargo run -- ask \"your question\"");
                return;
            }
            let question = &args[2];
            println!("Question: {}", question);
            inference::answer_question(question);
        }
        _ => {
            println!("Unknown command. Use 'train' or 'ask'");
        }
    }
}