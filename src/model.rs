use burn::{
    nn::{
        Embedding, EmbeddingConfig, Linear, LinearConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    prelude::*,
};

#[derive(Config, Debug)]
pub struct QAModelConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub d_ff: usize,
    pub dropout: f64,
}

impl QAModelConfig {
    pub fn default_config() -> Self {
        Self {
            vocab_size: 30000,
            max_seq_len: 512,
            d_model: 256,
            num_heads: 8,
            num_layers: 6,
            d_ff: 1024,
            dropout: 0.1,
        }
    }
}

#[derive(Module, Debug)]
pub struct QAModel<B: Backend> {
    token_embedding: Embedding<B>,
    position_embedding: Embedding<B>,
    transformer: TransformerEncoder<B>,
    output_projection: Linear<B>,
}

impl<B: Backend> QAModel<B> {
    pub fn new(config: &QAModelConfig, device: &B::Device) -> Self {
        let token_embedding = EmbeddingConfig::new(config.vocab_size, config.d_model)
            .init(device);

        let position_embedding = EmbeddingConfig::new(config.max_seq_len, config.d_model)
            .init(device);

        let transformer = TransformerEncoderConfig::new(
            config.d_model,
            config.d_ff,
            config.num_heads,
            config.num_layers,
        )
        .with_dropout(config.dropout)
        .init(device);

        let output_projection = LinearConfig::new(config.d_model, config.vocab_size)
            .init(device);

        Self {
            token_embedding,
            position_embedding,
            transformer,
            output_projection,
        }
    }

    pub fn forward(&self, input_ids: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [batch_size, seq_len] = input_ids.dims();
        let device = input_ids.device();

        // Token embeddings
        let token_emb = self.token_embedding.forward(input_ids);

        // Positional embeddings
        let positions = Tensor::<B, 1, Int>::arange(0..seq_len as i64, &device)
            .unsqueeze::<2>()
            .expand([batch_size, seq_len]);
        let pos_emb = self.position_embedding.forward(positions);

        // Combine embeddings
        let x = token_emb + pos_emb;

        // Transformer encoder
        let transformer_input = TransformerEncoderInput::new(x);
        let x = self.transformer.forward(transformer_input);

        // Output projection
        self.output_projection.forward(x)
    }
}