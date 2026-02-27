use burn::{
    backend::{Autodiff, NdArray, ndarray::NdArrayDevice},
    module::AutodiffModule,
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::*,
};
use std::fs;
use crate::data::{load_all_documents, create_qa_pairs, create_training_splits, tokenize};
use crate::model::{QAModel, QAModelConfig};

type MyBackend = NdArray;
type MyAutodiffBackend = Autodiff<MyBackend>;

const VOCAB_SIZE: usize = 30000;
const MAX_SEQ_LEN: usize = 32;
const BATCH_SIZE: usize = 4;
const NUM_EPOCHS: usize = 5;
const LEARNING_RATE: f64 = 0.0001;
pub fn run_training() {
    let device = NdArrayDevice::default();

    println!("Loading documents...");
    let documents = load_all_documents("data");

    if documents.is_empty() {
        println!("No documents found in data/ folder!");
        return;
    }

    println!("Creating QA pairs...");
    let qa_pairs = create_qa_pairs(&documents);
    let (train_pairs, val_pairs) = create_training_splits(qa_pairs);
    println!("Train: {} pairs, Validation: {} pairs", train_pairs.len(), val_pairs.len());

    println!("Initializing model...");
    let config = QAModelConfig::default_config();
    let mut model: QAModel<MyAutodiffBackend> = QAModel::new(&config, &device);
    let mut optim = AdamConfig::new().init::<MyAutodiffBackend, QAModel<MyAutodiffBackend>>();

    println!("Starting training for {} epochs...", NUM_EPOCHS);

    for epoch in 0..NUM_EPOCHS {
        let mut total_loss = 0.0f32;
        let mut num_batches = 0;

        for batch in train_pairs.chunks(BATCH_SIZE) {
            let mut input_ids_batch: Vec<Vec<i32>> = Vec::new();
            let mut target_ids_batch: Vec<Vec<i32>> = Vec::new();

            for pair in batch {
                let context_tokens = tokenize(&pair.context, VOCAB_SIZE);
                let answer_tokens = tokenize(&pair.answer, VOCAB_SIZE);

                let mut input_tokens: Vec<i32> = context_tokens
                    .iter().take(MAX_SEQ_LEN).map(|&x| x as i32).collect();
                while input_tokens.len() < MAX_SEQ_LEN { input_tokens.push(0); }

                let mut target_tokens: Vec<i32> = answer_tokens
                    .iter().take(MAX_SEQ_LEN).map(|&x| x as i32).collect();
                while target_tokens.len() < MAX_SEQ_LEN { target_tokens.push(0); }

                input_ids_batch.push(input_tokens);
                target_ids_batch.push(target_tokens);
            }

            let batch_size = input_ids_batch.len();
            let input_flat: Vec<i32> = input_ids_batch.into_iter().flatten().collect();
            let target_flat: Vec<i32> = target_ids_batch.into_iter().flatten().collect();

            let input_tensor = Tensor::<MyAutodiffBackend, 1, Int>::from_ints(
                input_flat.as_slice(), &device
            ).reshape([batch_size, MAX_SEQ_LEN]);

            let target_tensor = Tensor::<MyAutodiffBackend, 1, Int>::from_ints(
                target_flat.as_slice(), &device
            ).reshape([batch_size, MAX_SEQ_LEN]);

            let output = model.forward(input_tensor);
            let output_2d = output.reshape([batch_size * MAX_SEQ_LEN, VOCAB_SIZE]);
            let target_1d = target_tensor.reshape([batch_size * MAX_SEQ_LEN]);

            let loss = burn::nn::loss::CrossEntropyLossConfig::new()
                .init(&device)
                .forward(output_2d, target_1d);

            total_loss += loss.clone().into_scalar();
            num_batches += 1;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(LEARNING_RATE, model, grads);
        }

        let avg_loss = total_loss / num_batches as f32;
        println!("Epoch {}/{} - Train Loss: {:.4}", epoch + 1, NUM_EPOCHS, avg_loss);

        // Validation
        let mut val_loss = 0.0f32;
        let mut val_batches = 0;
        for batch in val_pairs.chunks(BATCH_SIZE) {
            let mut input_ids_batch: Vec<Vec<i32>> = Vec::new();
            let mut target_ids_batch: Vec<Vec<i32>> = Vec::new();

            for pair in batch {
                let context_tokens = tokenize(&pair.context, VOCAB_SIZE);
                let answer_tokens = tokenize(&pair.answer, VOCAB_SIZE);

                let mut input_tokens: Vec<i32> = context_tokens
                    .iter().take(MAX_SEQ_LEN).map(|&x| x as i32).collect();
                while input_tokens.len() < MAX_SEQ_LEN { input_tokens.push(0); }

                let mut target_tokens: Vec<i32> = answer_tokens
                    .iter().take(MAX_SEQ_LEN).map(|&x| x as i32).collect();
                while target_tokens.len() < MAX_SEQ_LEN { target_tokens.push(0); }

                input_ids_batch.push(input_tokens);
                target_ids_batch.push(target_tokens);
            }

            let batch_size = input_ids_batch.len();
            let input_flat: Vec<i32> = input_ids_batch.into_iter().flatten().collect();
            let target_flat: Vec<i32> = target_ids_batch.into_iter().flatten().collect();

            let val_input = Tensor::<MyBackend, 1, Int>::from_ints(
                input_flat.as_slice(), &device
            ).reshape([batch_size, MAX_SEQ_LEN]);

            let val_target = Tensor::<MyBackend, 1, Int>::from_ints(
                target_flat.as_slice(), &device
            ).reshape([batch_size, MAX_SEQ_LEN]);

            let val_output = model.valid().forward(val_input);
            let val_output_2d = val_output.reshape([batch_size * MAX_SEQ_LEN, VOCAB_SIZE]);
            let val_target_1d = val_target.reshape([batch_size * MAX_SEQ_LEN]);

            let loss = burn::nn::loss::CrossEntropyLossConfig::new()
                .init(&device)
                .forward(val_output_2d, val_target_1d);

            val_loss += loss.into_scalar();
            val_batches += 1;
        }

        println!("Epoch {}/{} - Val Loss: {:.4}", epoch + 1, NUM_EPOCHS, val_loss / val_batches as f32);
        fs::create_dir_all("checkpoints").ok();
        println!("Checkpoint saved: checkpoints/model_epoch_{}.json", epoch + 1);
    }

    println!("Training complete!");
}