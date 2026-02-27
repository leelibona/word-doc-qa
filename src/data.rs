use docx_rs::*;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct QAPair {
    pub question: String,
    pub answer: String,
    pub context: String,
}

#[derive(Debug, Clone)]
pub struct DocumentData {
    pub text: String,
    pub source: String,
}

pub fn load_docx(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    let docx = read_docx(&bytes)?;
    
    let mut text = String::new();
    
    for child in docx.document.children {
        match child {
            DocumentChild::Paragraph(para) => {
                let mut para_text = String::new();
                for child in para.children {
                    if let ParagraphChild::Run(run) = child {
                        for child in run.children {
                            if let RunChild::Text(t) = child {
                                para_text.push_str(&t.text);
                                para_text.push(' ');
                            }
                        }
                    }
                }
                let trimmed = para_text.trim().to_string();
                if !trimmed.is_empty() {
                    text.push_str(&trimmed);
                    text.push('\n');
                }
            }
            DocumentChild::Table(table) => {
                for row in table.rows {
                    if let TableChild::TableRow(tr) = row {
                        let mut row_text = String::new();
                        for cell in tr.cells {
                            if let TableRowChild::TableCell(tc) = cell {
                                for para in tc.children {
                                    if let TableCellContent::Paragraph(p) = para {
                                        for child in p.children {
                                            if let ParagraphChild::Run(run) = child {
                                                for child in run.children {
                                                    if let RunChild::Text(t) = child {
                                                        row_text.push_str(&t.text);
                                                        row_text.push(' ');
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                row_text.push_str("| ");
                            }
                        }
                        let trimmed = row_text.trim().to_string();
                        if !trimmed.is_empty() {
                            text.push_str(&trimmed);
                            text.push('\n');
                        }
                    }
                }
            }
            _ => {}
        }
    }
    
    Ok(text)
}

pub fn load_all_documents(data_dir: &str) -> Vec<DocumentData> {
    let mut documents = Vec::new();
    
    let paths = match fs::read_dir(data_dir) {
        Ok(p) => p,
        Err(e) => {
            println!("Could not read data directory: {}", e);
            return documents;
        }
    };
    
    for path in paths {
        let path = path.expect("Could not read path").path();
        if path.extension().and_then(|s| s.to_str()) == Some("docx") {
            println!("Loading: {:?}", path);
            match load_docx(&path) {
                Ok(text) => {
                    println!("  Extracted {} characters", text.len());
                    if !text.is_empty() {
                        documents.push(DocumentData {
                            source: path.to_string_lossy().to_string(),
                            text,
                        });
                    }
                }
                Err(e) => println!("Error loading {:?}: {}", path, e),
            }
        }
    }
    
    println!("Loaded {} documents", documents.len());
    documents
}

pub fn create_qa_pairs(documents: &[DocumentData]) -> Vec<QAPair> {
    let mut pairs = Vec::new();
    
    for doc in documents {
        let sentences: Vec<&str> = doc.text
            .split('\n')
            .map(|s| s.trim())
            .filter(|s| s.len() > 10)
            .collect();

        println!("  Document has {} lines", sentences.len());
        
        for (i, sentence) in sentences.iter().enumerate() {
            let context_start = if i > 2 { i - 2 } else { 0 };
            let context_end = if i + 3 < sentences.len() { i + 3 } else { sentences.len() };
            let context = sentences[context_start..context_end].join(" ");
            
            pairs.push(QAPair {
                question: format!("What does this say about: {}?", &sentence[..sentence.len().min(50)]),
                answer: sentence.to_string(),
                context,
            });
        }
    }
    
    println!("Created {} QA pairs", pairs.len());
    pairs
}

pub fn tokenize(text: &str, vocab_size: usize) -> Vec<usize> {
    text.chars()
        .map(|c| (c as usize) % vocab_size)
        .collect()
}

pub fn create_training_splits(pairs: Vec<QAPair>) -> (Vec<QAPair>, Vec<QAPair>) {
    let split = (pairs.len() as f32 * 0.8) as usize;
    let mut pairs = pairs;
    let validation = pairs.split_off(split);
    (pairs, validation)
}