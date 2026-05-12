#    Copyright 2023 Haotian Liu
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.


from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn

from transformers import AutoConfig, AutoModelForCausalLM, \
                         LlamaConfig, LlamaModel, LlamaForCausalLM

from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.generation.utils import GenerateOutput

from llava.model.trustvl_arch import TRUSTVLMetaModel, TRUSTVLMetaForCausalLM


class TRUSTVLConfig(LlamaConfig):
    model_type = "trustvl_llama"


class TRUSTVLModel(TRUSTVLMetaModel, LlamaModel):
    config_class = TRUSTVLConfig

    def __init__(self, config: LlamaConfig):
        super(TRUSTVLModel, self).__init__(config)


class TRUSTVLForCausalLM(LlamaForCausalLM, TRUSTVLMetaForCausalLM):
    config_class = TRUSTVLConfig

    def __init__(self, config):
        super(LlamaForCausalLM, self).__init__(config)
        self.model = TRUSTVLModel(config)
        self.pretraining_tp = config.pretraining_tp
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_model(self):
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        source_ids: Optional[torch.LongTensor] = None,
        skip_qformer: bool = False,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if inputs_embeds is None:
            if skip_qformer and images is not None:
                (
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    inputs_embeds,
                    labels
                ) = self.prepare_inputs_labels_for_multimodal_skip_qformer(
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    labels,
                    images,
                    image_sizes,
                )
            else:
                (
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    inputs_embeds,
                    labels
                ) = self.prepare_inputs_labels_for_multimodal(
                    input_ids,
                    position_ids,
                    attention_mask,
                    past_key_values,
                    labels,
                    source_ids,
                    images,
                    image_sizes,
                )

        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict
        )

    @torch.no_grad()
    def generate(
        self,
        inputs: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        image_sizes: Optional[torch.Tensor] = None,
        source_ids: Optional[torch.Tensor] = None,
        skip_qformer: bool = False,
        **kwargs,
    ) -> Union[GenerateOutput, torch.LongTensor]:
        position_ids = kwargs.pop("position_ids", None)
        attention_mask = kwargs.pop("attention_mask", None)
        if "inputs_embeds" in kwargs:
            inputs_embeds = kwargs.pop("inputs_embeds")

        if images is not None:
            if skip_qformer:
                (
                    inputs,
                    position_ids,
                    attention_mask,
                    _,
                    inputs_embeds,
                    _
                ) = self.prepare_inputs_labels_for_multimodal_skip_qformer(
                    inputs,
                    position_ids,
                    attention_mask,
                    None,
                    None,
                    images,
                    image_sizes=image_sizes
                )
            else:
                (
                    inputs,
                    position_ids,
                    attention_mask,
                    _,
                    inputs_embeds,
                    _
                ) = self.prepare_inputs_labels_for_multimodal(
                    inputs,
                    position_ids,
                    attention_mask,
                    None,
                    None,
                    source_ids,
                    images,
                    image_sizes=image_sizes
                )
        else:
            inputs_embeds = self.get_model().embed_tokens(inputs)
        

        return super().generate(
            position_ids=position_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      inputs_embeds=None, **kwargs):
        images = kwargs.pop("images", None)
        image_sizes = kwargs.pop("image_sizes", None)
        inputs = super().prepare_inputs_for_generation(
            input_ids, past_key_values=past_key_values, inputs_embeds=inputs_embeds, **kwargs
        )
        if images is not None:
            inputs['images'] = images
        if image_sizes is not None:
            inputs['image_sizes'] = image_sizes
        return inputs

    @torch.no_grad()
    def generate_with_lookback(
        self,
        inputs: torch.LongTensor,
        tokenizer,
        images: torch.FloatTensor,
        image_sizes=None,
        source_ids=None,
        max_new_tokens: int = 1024,
        **kwargs,
    ):
        """Two-pass inference with conditional visual look-back.

        Pass 1: Lightweight reasoning without QFormer, outputs JSON with look_back field.
        Pass 2 (if look_back non-empty): Re-examines image with QFormer using the
        look_back question for deeper inspection.

        Returns (final_output_text, pass1_json, did_lookback).
        """
        import re
        import json

        # ── Pass 1: Lightweight inference (no QFormer) ──
        pass1_output_ids = self.generate(
            inputs=inputs,
            images=images,
            image_sizes=image_sizes,
            skip_qformer=True,
            max_new_tokens=max_new_tokens,
            do_sample=kwargs.get("do_sample", False),
            temperature=kwargs.get("temperature", 0),
            top_p=kwargs.get("top_p", None),
            num_beams=kwargs.get("num_beams", 1),
            use_cache=True,
        )
        pass1_text = tokenizer.batch_decode(pass1_output_ids, skip_special_tokens=True)[0].strip()

        # ── Parse JSON from Pass 1 output ──
        look_back_question = ""
        pass1_json = {}
        try:
            match = re.search(r'\{[^{}]*\}', pass1_text)
            if match:
                pass1_json = json.loads(match.group(0))
                look_back_question = pass1_json.get("look_back", "").strip()
        except (json.JSONDecodeError, AttributeError):
            pass

        # ── No look_back triggered: return Pass 1 result ──
        if not look_back_question:
            return pass1_text, pass1_json, False

        # ── Pass 2: Deep inspection with QFormer ──
        cached_features = getattr(self.model, '_cached_image_features_raw', None)
        if cached_features is None:
            _, cached_features = self.encode_images(images)

        lookback_misinfo = self.run_qformer(cached_features, [look_back_question])

        # Build Pass 2 prompt by appending to Pass 1 text
        pass2_prompt_text = pass1_text.rstrip() + (
            f"\n\nUSER: <image>\nBased on the previous analysis, {look_back_question}"
            f"\nPlease provide your final judgment as JSON.\nASSISTANT:"
        )

        # Tokenize Pass 2 prompt
        from llava.mm_utils import tokenizer_image_token
        from llava.constants import IMAGE_TOKEN_INDEX

        pass2_input_ids = tokenizer_image_token(
            pass2_prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
        ).unsqueeze(0).to(self.device)

        # Build Pass 2 embeddings with override question
        (
            _inputs,
            _pos_ids,
            _attn_mask,
            _,
            pass2_inputs_embeds,
            _labels,
        ) = self.prepare_inputs_labels_for_multimodal(
            pass2_input_ids,
            None,
            None,
            None,
            None,
            source_ids,
            images,
            image_sizes=image_sizes,
            override_question=[look_back_question],
        )

        pass2_output_ids = super().generate(
            position_ids=_pos_ids,
            attention_mask=_attn_mask,
            inputs_embeds=pass2_inputs_embeds,
            max_new_tokens=max_new_tokens,
            do_sample=kwargs.get("do_sample", False),
            temperature=kwargs.get("temperature", 0),
            top_p=kwargs.get("top_p", None),
            num_beams=kwargs.get("num_beams", 1),
            use_cache=True,
        )
        pass2_text = tokenizer.batch_decode(pass2_output_ids, skip_special_tokens=True)[0].strip()

        return pass2_text, pass1_json, True

AutoConfig.register("trustvl_llama", TRUSTVLConfig)
AutoModelForCausalLM.register(TRUSTVLConfig, TRUSTVLForCausalLM)
