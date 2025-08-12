"""
Bonus: Training script for custom sentiment classification model
This script demonstrates how to fine-tune a transformer model on the insurance feedback data
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import torch
from torch.utils.data import Dataset
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InsuranceFeedbackDataset(Dataset):
    """Custom dataset for insurance feedback sentiment classification"""

    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class SentimentModelTrainer:
    """Class to handle model training and evaluation"""

    def __init__(self, model_name="distilbert-base-uncased", max_length=512):
        self.model_name = model_name
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.trainer = None

    def load_data(self, csv_path="data.csv"):
        """Load and preprocess the insurance feedback data"""
        try:
            logger.info("Loading dataset...")

            # Load your actual CSV file here
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} samples")

            return df

        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise

    def preprocess_data(self, df):
        """Preprocess the data for training"""
        logger.info("Preprocessing data...")

        # Clean text data
        df['feedback'] = df['feedback'].astype(str)
        df['feedback'] = df['feedback'].str.strip()

        # Remove empty texts
        df = df[df['feedback'] != '']

        # Create proper label mapping for multi-class classification
        label_mapping = {'negative': 0, 'neutral': 1, 'positive': 2}
        df['sentiment_label'] = df['sentiment (text)'].map(label_mapping)
        
        # Remove any rows with unmapped labels
        df = df.dropna(subset=['sentiment_label'])
        df['sentiment_label'] = df['sentiment_label'].astype(int)

        # Balance the dataset if needed
        sentiment_counts = df['sentiment (text)'].value_counts()
        logger.info(f"Sentiment distribution: {sentiment_counts.to_dict()}")
        logger.info(f"Label distribution: {df['sentiment_label'].value_counts().to_dict()}")

        return df

    def prepare_model(self, num_labels=3):
        """Initialize tokenizer and model"""
        logger.info(f"Preparing model: {self.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=num_labels
        )

        # Add padding token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def create_datasets(self, df, test_size=0.2, val_size=0.1):
        """Create train, validation, and test datasets"""
        logger.info("Creating datasets...")

        # Split data
        texts = df['feedback'].tolist()
        labels = df['sentiment_label'].tolist()

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=test_size, random_state=42, stratify=labels
        )

        # Train/validation split
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
        )

        # Create datasets
        train_dataset = InsuranceFeedbackDataset(X_train, y_train, self.tokenizer, self.max_length)
        val_dataset = InsuranceFeedbackDataset(X_val, y_val, self.tokenizer, self.max_length)
        test_dataset = InsuranceFeedbackDataset(X_test, y_test, self.tokenizer, self.max_length)

        logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}, Test size: {len(test_dataset)}")

        return train_dataset, val_dataset, test_dataset

    def train_model(self, train_dataset, val_dataset, output_dir="./model_output"):
        """Train the sentiment classification model"""
        logger.info("Starting model training...")

        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=3,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            eval_strategy="steps",
            eval_steps=50,
            save_strategy="steps",
            save_steps=100,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to=None  # Disable wandb logging
        )

        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

        # Initialize trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            data_collator=data_collator,
        )

        # Train the model
        self.trainer.train()

        # Save the model
        self.trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)

        logger.info(f"Model saved to {output_dir}")

    def evaluate_model(self, test_dataset):
        """Evaluate the trained model"""
        logger.info("Evaluating model...")

        # Get predictions
        predictions = self.trainer.predict(test_dataset)
        y_pred = np.argmax(predictions.predictions, axis=1)
        y_true = [item['labels'].item() for item in test_dataset]

        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=['Negative', 'Neutral', 'Positive'])

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        logger.info(f"Test Accuracy: {accuracy:.4f}")
        logger.info(f"Classification Report:\n{report}")
        logger.info(f"Confusion Matrix:\n{cm}")

        return accuracy, report


def main():
    """Main training pipeline"""
    logger.info("Starting sentiment model training pipeline...")

    # Initialize trainer
    trainer = SentimentModelTrainer(model_name="distilbert-base-uncased")

    try:
        # Load and preprocess data
        df = trainer.load_data()
        df = trainer.preprocess_data(df)

        # Prepare model
        trainer.prepare_model(num_labels=3)

        # Create datasets
        train_dataset, val_dataset, test_dataset = trainer.create_datasets(df)

        # Train model
        trainer.train_model(train_dataset, val_dataset)

        # Evaluate model
        accuracy, report = trainer.evaluate_model(test_dataset)

        logger.info("Training pipeline completed successfully!")

    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise


if __name__ == "__main__":
    main()