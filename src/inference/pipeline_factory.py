"""
Pipeline factory for accelerated inference.

Wraps ``optimum.pipelines.pipeline()`` to create an accelerated Transformers
pipeline backed by ONNX Runtime, OpenVINO, or Intel IPEX.
"""

import logging
from typing import Any, Dict, Optional, Union

from src.backends.detector import BackendDetector

logger = logging.getLogger(__name__)


def create_pipeline(
    task: str,
    model: Optional[Union[str, Any]] = None,
    accelerator: Optional[str] = None,
    device: Optional[Union[int, str]] = None,
    torch_dtype: Optional[Union[str, Any]] = "auto",
    tokenizer: Optional[Union[str, Any]] = None,
    feature_extractor: Optional[Union[str, Any]] = None,
    image_processor: Optional[Union[str, Any]] = None,
    processor: Optional[Union[str, Any]] = None,
    config: Optional[Union[str, Any]] = None,
    framework: Optional[str] = None,
    revision: Optional[str] = None,
    use_fast: bool = True,
    token: Optional[Union[str, bool]] = None,
    trust_remote_code: bool = False,
    model_kwargs: Optional[Dict[str, Any]] = None,
    pipeline_class: Optional[Any] = None,
    **kwargs: Any,
) -> Any:
    """Create an accelerated inference pipeline using Hugging Face Optimum.

    This function mirrors the standard ``transformers.pipeline()`` API but routes
    model loading and execution through a hardware-accelerated backend.

    Args:
        task: The NLP/vision/audio task (e.g. ``"text-classification"``,
            ``"question-answering"``, ``"text-generation"``).
        model: Hugging Face model identifier, local path, or pre-loaded model.
        accelerator: Backend to use: ``"ort"`` (ONNX Runtime), ``"ov"`` (OpenVINO),
            ``"ipex"`` (Intel IPEX). If ``None``, auto-detects based on installed packages.
        device: Device for inference (e.g. ``"cpu"``, ``"cuda:0"``).
        torch_dtype: Model precision (``"auto"``, ``"float32"``, ``"float16"``, etc.).
        tokenizer: Tokenizer identifier or instance.
        feature_extractor: Feature extractor identifier or instance.
        image_processor: Image processor identifier or instance.
        processor: Processor identifier or instance.
        config: Model configuration identifier or instance.
        framework: Framework to use (only ``"pt"`` supported).
        revision: Model version (branch, tag, or commit ID).
        use_fast: Whether to use a fast tokenizer.
        token: Hugging Face Hub authentication token.
        trust_remote_code: Allow custom model code from the Hub.
        model_kwargs: Additional keyword arguments for model loading.
        pipeline_class: Custom pipeline class to use.
        **kwargs: Additional arguments forwarded to the backend pipeline.

    Returns:
        A ``transformers.Pipeline`` instance backed by the selected accelerator.

    Raises:
        ImportError: If no backend is available or the selected backend is not installed.
        ValueError: If the accelerator name is not recognized.

    Example::

        pipe = create_pipeline(
            task="text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            accelerator="ort",
        )
        result = pipe("This movie was great!")
    """
    # Step 1: Detect / validate the backend
    detector = BackendDetector()
    selected = detector.select_backend(accelerator)
    logger.info("Selected accelerator backend: %s", selected)

    # Step 2 & 3: Import and delegate to optimum.pipelines.pipeline()
    from optimum.pipelines import pipeline as optimum_pipeline

    logger.info(
        "Creating pipeline: task=%s, model=%s, accelerator=%s, device=%s",
        task,
        model,
        selected,
        device,
    )

    pipe = optimum_pipeline(
        task=task,
        model=model,
        config=config,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        image_processor=image_processor,
        processor=processor,
        framework=framework,
        revision=revision,
        use_fast=use_fast,
        token=token,
        device=device,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        model_kwargs=model_kwargs,
        pipeline_class=pipeline_class,
        accelerator=selected,
        **kwargs,
    )

    logger.info("Pipeline created successfully.")
    return pipe
