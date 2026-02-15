"""
Inference runner that orchestrates the full accelerated inference workflow.

Handles configuration loading, pipeline creation, and batch inference execution.
"""

import logging
import time
from typing import Any, Dict, List, Optional, Union

from src.inference.pipeline_factory import create_pipeline

logger = logging.getLogger(__name__)


class InferenceRunner:
    """Runs the complete accelerated inference pipeline workflow.

    Encapsulates the five workflow steps:
      1. Backend detection
      2. Pipeline configuration
      3. Backend-specific pipeline instantiation
      4. Model loading and optimization
      5. Inference execution

    Steps 1-4 happen during :meth:`setup`, step 5 during :meth:`run`.

    Args:
        task: The inference task name.
        model: Hugging Face model identifier or local path.
        accelerator: Backend choice (``"ort"``, ``"ov"``, ``"ipex"``, or ``None``).
        device: Target device string.
        torch_dtype: Model precision.
        use_fast: Whether to use a fast tokenizer.
        trust_remote_code: Allow custom Hub model code.
        token: Hugging Face Hub token.
        pipeline_kwargs: Additional keyword arguments forwarded to the pipeline.

    Example::

        runner = InferenceRunner(
            task="text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            accelerator="ort",
        )
        runner.setup()
        results = runner.run(["Great movie!", "Terrible acting."])
        for r in results:
            print(r)
    """

    def __init__(
        self,
        task: str,
        model: Optional[str] = None,
        accelerator: Optional[str] = None,
        device: Optional[str] = "cpu",
        torch_dtype: Optional[str] = "auto",
        use_fast: bool = True,
        trust_remote_code: bool = False,
        token: Optional[str] = None,
        pipeline_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.task = task
        self.model = model
        self.accelerator = accelerator
        self.device = device
        self.torch_dtype = torch_dtype
        self.use_fast = use_fast
        self.trust_remote_code = trust_remote_code
        self.token = token
        self.pipeline_kwargs = pipeline_kwargs or {}
        self._pipeline = None

    def setup(self) -> None:
        """Create the accelerated inference pipeline (steps 1-4).

        This triggers backend detection, pipeline configuration,
        backend-specific instantiation, and model loading/optimization.
        """
        logger.info("Setting up accelerated inference pipeline...")
        start = time.monotonic()

        self._pipeline = create_pipeline(
            task=self.task,
            model=self.model,
            accelerator=self.accelerator,
            device=self.device,
            torch_dtype=self.torch_dtype,
            use_fast=self.use_fast,
            trust_remote_code=self.trust_remote_code,
            token=self.token,
            **self.pipeline_kwargs,
        )

        elapsed = time.monotonic() - start
        logger.info("Pipeline setup completed in %.2f seconds.", elapsed)

    def run(self, inputs: Union[str, List[str]], **kwargs: Any) -> List[Dict[str, Any]]:
        """Run inference on the given inputs (step 5).

        Args:
            inputs: A single input or list of inputs appropriate for the task
                (e.g. text strings for NLP tasks, file paths for audio/image tasks).
            **kwargs: Additional arguments forwarded to the pipeline call.

        Returns:
            List of prediction dictionaries from the pipeline.

        Raises:
            RuntimeError: If :meth:`setup` has not been called.
        """
        if self._pipeline is None:
            raise RuntimeError(
                "Pipeline not initialized. Call setup() before run()."
            )

        if isinstance(inputs, str):
            inputs = [inputs]

        logger.info("Running inference on %d input(s)...", len(inputs))
        start = time.monotonic()

        results = []
        for inp in inputs:
            result = self._pipeline(inp, **kwargs)
            results.append(result)

        elapsed = time.monotonic() - start
        logger.info(
            "Inference completed: %d input(s) in %.2f seconds (%.1f ms/input).",
            len(inputs),
            elapsed,
            (elapsed / len(inputs)) * 1000 if inputs else 0,
        )

        return results

    @property
    def pipeline(self) -> Any:
        """Access the underlying Transformers pipeline object."""
        return self._pipeline
