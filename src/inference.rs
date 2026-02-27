use burn::backend::{NdArray, ndarray::NdArrayDevice};
use crate::data::{load_all_documents, create_qa_pairs};

pub fn answer_question(question: &str) {
    let _device = NdArrayDevice::default();

    println!("Loading documents...");
    let documents = load_all_documents("data");

    if documents.is_empty() {
        println!("No documents found in data/ folder!");
        return;
    }

    let qa_pairs = create_qa_pairs(&documents);

    let question_lower = question.to_lowercase();
    let best_pair = qa_pairs.iter().max_by_key(|pair| {
        let context_lower = pair.context.to_lowercase();
        question_lower
            .split_whitespace()
            .filter(|word| context_lower.contains(*word))
            .count()
    });

    match best_pair {
        Some(pair) => {
            println!("\nContext found: {}", &pair.context[..pair.context.len().min(200)]);
            println!("\nAnswer: {}", pair.answer);
        }
        None => {
            println!("Could not find a relevant answer in the documents.");
        }
    }
}