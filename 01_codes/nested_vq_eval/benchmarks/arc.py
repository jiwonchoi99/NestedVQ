"""
ARC (AI2 Reasoning Challenge) Benchmark

Multiple choice reasoning benchmark.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ARCBenchmark:
    """
    ARC benchmark evaluation (AI2 Reasoning Challenge).

    Evaluates model on multiple choice question answering.
    """

    def __init__(self,
                 difficulty: str = 'challenge',
                 tokenizer=None,
                 max_length: int = 2048):
        """
        Args:
            difficulty: 'easy', 'challenge', or 'all'
            tokenizer: HuggingFace tokenizer
            max_length: Max sequence length
        """
        self.difficulty = difficulty
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Map user-friendly names to actual config names
        config_map = {
            'easy': 'ARC-Easy',
            'challenge': 'ARC-Challenge',
            'ARC-Easy': 'ARC-Easy',
            'ARC-Challenge': 'ARC-Challenge',
        }

        try:
            from datasets import load_dataset
            config_name = config_map.get(difficulty, 'ARC-Challenge')
            logger.info(f"Loading ARC ({config_name})...")
            self.dataset = load_dataset(
                'ai2_arc',
                config_name,
                trust_remote_code=True,
            )
            logger.info(f"Loaded ARC dataset with {len(self.dataset['test'])} test examples")
        except Exception as e:
            logger.error(f"Failed to load ARC: {e}")
            raise

    def format_example(self, example: Dict) -> Tuple[str, str]:
        """
        Format example into prompt and label.

        Args:
            example: Dataset example

        Returns:
            Tuple of (prompt, correct_answer)
        """
        question = example['question']
        choices = example['choices']['text']
        labels = example['choices']['label']

        # Find correct answer
        correct_label = example['answerKey']
        correct_idx = labels.index(correct_label)
        correct_answer = choices[correct_idx]

        # Format prompt
        prompt = f"Question: {question}\n"
        for label, choice in zip(labels, choices):
            prompt += f"{label}: {choice}\n"
        prompt += "Answer:"

        return prompt, correct_answer

    def evaluate(self,
                 model,
                 device: str = 'cuda',
                 batch_size: int = 4,
                 max_samples: Optional[int] = None) -> Dict:
        """
        Evaluate model on ARC.

        Args:
            model: Language model
            device: Device to run on
            batch_size: Batch size
            max_samples: Max samples to evaluate

        Returns:
            Dict with accuracy metrics
        """
        model.eval()

        correct = 0
        total = 0
        sample_count = 0

        with torch.no_grad():
            for example in self.dataset['test']:
                prompt, correct_answer = self.format_example(example)

                try:
                    # Tokenize
                    inputs = self.tokenizer(
                        prompt,
                        max_length=self.max_length,
                        truncation=True,
                        return_tensors='pt',
                    )

                    input_ids = inputs['input_ids'].to(device)

                    # Generate
                    outputs = model.generate(
                        input_ids,
                        max_length=input_ids.shape[1] + 20,
                        num_beams=1,
                        temperature=0.7,
                    )

                    # Decode
                    generated = self.tokenizer.decode(
                        outputs[0][input_ids.shape[1]:],
                        skip_special_tokens=True,
                    )

                    # Check if correct
                    if correct_answer.lower() in generated.lower():
                        correct += 1

                    total += 1
                    sample_count += 1

                    if max_samples and sample_count >= max_samples:
                        break

                except Exception as e:
                    logger.warning(f"Error processing example: {e}")
                    continue

                if total % 10 == 0:
                    logger.info(f"Evaluated {total} samples, accuracy: {correct/total:.2%}")

        accuracy = correct / total if total > 0 else 0.0

        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
        }
