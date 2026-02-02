"""
PyTorch Lightning module for LLM training with PEFT.
"""
import torch
import pytorch_lightning as pl
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    TaskType,
    prepare_model_for_kbit_training
)
from typing import Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMFineTuner(pl.LightningModule):
    """PyTorch Lightning module for LLM fine-tuning with PEFT."""

    def __init__(
        self,
        model_name: str,
        peft_config: Dict,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.01,
        warmup_steps: int = 100,
        max_steps: int = 1000,
        use_8bit: bool = False,
        use_4bit: bool = False,
        gradient_checkpointing: bool = True,
    ):
        """
        Initialize LLM fine-tuner.

        Args:
            model_name: HuggingFace model name
            peft_config: PEFT configuration dictionary
            learning_rate: Learning rate
            weight_decay: Weight decay
            warmup_steps: Number of warmup steps
            max_steps: Total training steps
            use_8bit: Use 8-bit quantization
            use_4bit: Use 4-bit quantization
            gradient_checkpointing: Enable gradient checkpointing
        """
        super().__init__()
        self.save_hyperparameters()

        self.model_name = model_name
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

        # Load tokenizer
        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load base model
        logger.info(f"Loading model: {model_name}")
        model_kwargs = {
            "trust_remote_code": True,
        }

        if use_8bit:
            model_kwargs["load_in_8bit"] = True
            model_kwargs["device_map"] = "auto"
        elif use_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            model_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )

        # Enable gradient checkpointing
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Prepare model for k-bit training if quantized
        if use_8bit or use_4bit:
            self.model = prepare_model_for_kbit_training(self.model)

        # Apply PEFT
        logger.info(f"Applying PEFT method: {peft_config.get('method', 'lora')}")
        self.peft_config = self._create_peft_config(peft_config)
        self.model = get_peft_model(self.model, self.peft_config)

        # Print trainable parameters
        self.model.print_trainable_parameters()

    def _create_peft_config(self, config: Dict):
        """Create PEFT configuration from config dict."""
        method = config.get("method", "lora").lower()

        if method == "lora":
            return LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.get("lora_r", 8),
                lora_alpha=config.get("lora_alpha", 32),
                lora_dropout=config.get("lora_dropout", 0.1),
                target_modules=config.get("target_modules", ["q_proj", "v_proj"]),
                bias="none"
            )
        elif method == "prefix_tuning":
            from peft import PrefixTuningConfig
            return PrefixTuningConfig(
                task_type=TaskType.CAUSAL_LM,
                num_virtual_tokens=config.get("num_virtual_tokens", 20),
                prefix_projection=config.get("prefix_projection", False)
            )
        elif method == "p_tuning":
            from peft import PromptEncoderConfig
            return PromptEncoderConfig(
                task_type=TaskType.CAUSAL_LM,
                num_virtual_tokens=config.get("num_virtual_tokens", 20),
                encoder_hidden_size=config.get("encoder_hidden_size", 128)
            )
        elif method == "prompt_tuning":
            from peft import PromptTuningConfig
            return PromptTuningConfig(
                task_type=TaskType.CAUSAL_LM,
                num_virtual_tokens=config.get("num_virtual_tokens", 8),
                prompt_tuning_init="TEXT" if config.get("init_text") else "RANDOM"
            )
        else:
            raise ValueError(f"Unknown PEFT method: {method}")

    def forward(self, input_ids, attention_mask, labels=None):
        """Forward pass."""
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        return outputs

    def training_step(self, batch, batch_idx):
        """Training step."""
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"]
        )

        loss = outputs.loss

        # Log metrics
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_perplexity", torch.exp(loss), prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step."""
        outputs = self(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"]
        )

        loss = outputs.loss

        # Log metrics
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val_perplexity", torch.exp(loss), prog_bar=True)

        return loss

    def configure_optimizers(self):
        """Configure optimizer and scheduler."""
        # Filter parameters that require gradients
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        # Learning rate scheduler
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=self.max_steps
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1
            }
        }

    def save_model(self, output_dir: str):
        """
        Save the PEFT model and tokenizer.

        Args:
            output_dir: Directory to save model
        """
        logger.info(f"Saving model to {output_dir}")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info("Model saved successfully")

    def load_for_inference(self, peft_model_path: str):
        """
        Load PEFT model for inference.

        Args:
            peft_model_path: Path to saved PEFT model
        """
        logger.info(f"Loading PEFT model from {peft_model_path}")

        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            device_map="auto"
        )

        # Load PEFT weights
        self.model = PeftModel.from_pretrained(base_model, peft_model_path)
        self.model.eval()

        logger.info("Model loaded for inference")

    def generate(
        self,
        prompt: str,
        max_length: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        num_return_sequences: int = 1
    ) -> str:
        """
        Generate text from prompt.

        Args:
            prompt: Input prompt
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            num_return_sequences: Number of sequences to generate

        Returns:
            Generated text
        """
        self.model.eval()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return generated_text


class LLMTrainer:
    """High-level trainer class."""

    def __init__(self, config: Dict):
        """
        Initialize trainer with configuration.

        Args:
            config: Training configuration dictionary
        """
        self.config = config
        self.model = None
        self.trainer = None

    def setup_model(self):
        """Initialize the model."""
        model_config = self.config["training"]["model"]
        peft_config = self.config["training"]["peft"]
        optimizer_config = self.config["training"]["optimizer"]

        self.model = LLMFineTuner(
            model_name=model_config["name"],
            peft_config=peft_config,
            learning_rate=optimizer_config["learning_rate"],
            weight_decay=optimizer_config["weight_decay"],
            use_4bit=True,  # Enable 4-bit for efficiency
            gradient_checkpointing=True
        )

        logger.info("Model setup complete")

    def train(self, train_loader, val_loader):
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
        """
        from pytorch_lightning.callbacks import (
            ModelCheckpoint,
            EarlyStopping,
            LearningRateMonitor
        )
        from pytorch_lightning.loggers import MLFlowLogger

        lightning_config = self.config["training"]["lightning"]
        output_dir = self.config["training"]["output_dir"]

        # Setup callbacks
        checkpoint_callback = ModelCheckpoint(
            dirpath=output_dir,
            filename="llm-{epoch:02d}-{val_loss:.2f}",
            monitor="val_loss",
            mode="min",
            save_top_k=3,
            save_last=True
        )

        early_stop_callback = EarlyStopping(
            monitor="val_loss",
            patience=3,
            mode="min"
        )

        lr_monitor = LearningRateMonitor(logging_interval="step")

        # Setup logger
        mlflow_logger = MLFlowLogger(
            experiment_name=self.config["mlflow"]["experiment_name"],
            tracking_uri=self.config["mlflow"]["tracking_uri"]
        )

        # Create trainer
        self.trainer = pl.Trainer(
            accelerator=lightning_config["accelerator"],
            devices=lightning_config["devices"],
            precision=lightning_config["precision"],
            max_epochs=lightning_config["max_epochs"],
            accumulate_grad_batches=lightning_config["accumulate_grad_batches"],
            gradient_clip_val=lightning_config["gradient_clip_val"],
            callbacks=[checkpoint_callback, early_stop_callback, lr_monitor],
            logger=mlflow_logger,
            log_every_n_steps=10,
            enable_progress_bar=True
        )

        # Train
        logger.info("Starting training...")
        self.trainer.fit(self.model, train_loader, val_loader)
        logger.info("Training complete!")

        # Save final model
        final_output_dir = f"{output_dir}/final"
        self.model.save_model(final_output_dir)

        return final_output_dir
