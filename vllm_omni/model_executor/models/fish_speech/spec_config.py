# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculative method config for the Fish Speech S2 Pro INT8 drafter.

vLLM loads this in every process, so it must not import the speculator.
"""

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

FISH_SPEECH_SPEC_METHOD = "fish_speech_int8"


class FishSpeechSpeculatorConfig(SpeculatorConfig):
    speculator_class = "vllm_omni.model_executor.models.fish_speech.spec_decode.FishSpeechSpeculator"
