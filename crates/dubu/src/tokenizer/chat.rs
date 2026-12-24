use super::*;

struct TemplateFlags {
    is_minimax_m3: bool,
    is_gemma4: bool,
    is_gemma: bool,
    is_llama3: bool,
    is_inkling2: bool,
    is_ernie55: bool,
    is_nemochonk: bool,
    is_muse_glimmer: bool,
    is_hy4: bool,
    is_deepseek_v41: bool,
    is_qwen4: bool,
}

impl Tokenizer {
    /// Detect model family for template formatting and reasoning markers.
    fn detect_template_flags(&self) -> TemplateFlags {
        let is_minimax_m3 = self.token_to_id.contains_key("]~b]")
            || self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("]~b]"));
        let is_gemma4 = !is_minimax_m3
            && (self.token_to_id.contains_key("<|turn>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|turn>")));
        let is_gemma = !is_minimax_m3
            && !is_gemma4
            && (self.token_to_id.contains_key("<start_of_turn>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<start_of_turn>")));
        let is_llama3 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && (self.token_to_id.contains_key("<|start_header_id|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("start_header_id")));
        let is_inkling2 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && (self.token_to_id.contains_key("<|message_user|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|message_user|>")));
        let is_ernie55 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && (self.token_to_id.contains_key("<|ernie:im_start|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|ernie:im_start|>")));
        let is_nemochonk = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && (self.token_to_id.contains_key("[MODEL_SETTINGS]")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("[MODEL_SETTINGS]")));
        let is_muse_glimmer = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && ((self.token_to_id.contains_key("<|start|>")
                && self.token_to_id.contains_key("<|message|>")
                && self.token_to_id.contains_key("<|eot|>"))
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<|start|>system<|message|>")));
        let is_hy4 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && (self.token_to_id.contains_key("<｜hy_start:opensource｜>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("<｜hy_start")));
        let is_deepseek_v41 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && !is_hy4
            && self.token_to_id.contains_key("<｜User｜>")
            && self.token_to_id.contains_key("<｜Assistant｜>");
        let is_qwen4 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && !is_hy4
            && !is_deepseek_v41
            && self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("Reasoning effort is set to ") || t.contains("Qwen4"));
        TemplateFlags {
            is_minimax_m3,
            is_gemma4,
            is_gemma,
            is_llama3,
            is_inkling2,
            is_ernie55,
            is_nemochonk,
            is_muse_glimmer,
            is_hy4,
            is_deepseek_v41,
            is_qwen4,
        }
    }

    /// Return the opening thinking tag emitted at the end of a reasoning-enabled generation prompt, if any.
    pub fn reasoning_open_tag(&self) -> Option<&'static str> {
        let flags = self.detect_template_flags();
        if flags.is_hy4 {
            Some("<think:opensource>")
        } else if flags.is_qwen4 || flags.is_deepseek_v41 {
            Some("<think>")
        } else {
            None
        }
    }

    /// Format OpenAI chat messages using MiniMax M3, Gemma 4, Gemma 2/3, Llama-3, Inkling 2, ERNIE 5.5, Mistral v15 (NemoChonk), Muse-Glimmer, Hy4.1, DeepSeek V4.1, or ChatML templates with reasoning disabled.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> String {
        self.apply_chat_template_with_reasoning(messages, add_generation_prompt, false)
    }

    /// Format OpenAI chat messages with optional upstream reasoning-ON prompting.
    pub fn apply_chat_template_with_reasoning(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        reasoning: bool,
    ) -> String {
        let TemplateFlags {
            is_minimax_m3,
            is_gemma4,
            is_gemma,
            is_llama3,
            is_inkling2,
            is_ernie55,
            is_nemochonk,
            is_muse_glimmer,
            is_hy4,
            is_deepseek_v41,
            is_qwen4,
        } = self.detect_template_flags();

        let mut out = String::new();
        if is_minimax_m3 {
            out.push_str("]~!b[");
            for msg in messages {
                out.push_str("]~b]");
                match msg.role.as_str() {
                    "assistant" | "ai" => {
                        out.push_str("ai\n</mm:think>");
                        out.push_str(&msg.content);
                        out.push_str("[e~[\n");
                    }
                    role => {
                        out.push_str(role);
                        out.push('\n');
                        out.push_str(&msg.content);
                        out.push_str("[e~[\n");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("]~b]ai\n</mm:think>");
            }
        } else if is_gemma4 {
            let has_leading_sys = reasoning
                && messages
                    .first()
                    .is_some_and(|m| m.role == "system" || m.role == "developer");
            if reasoning {
                out.push_str("<|turn>system\n<|think|>\n");
                if has_leading_sys {
                    out.push_str(&messages[0].content);
                }
                out.push_str("<turn|>\n");
            }
            for msg in messages.iter().skip(usize::from(has_leading_sys)) {
                let role = match msg.role.as_str() {
                    "assistant" => "model",
                    "developer" => "system",
                    other => other,
                };
                out.push_str("<|turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<turn|>\n");
            }
            if add_generation_prompt {
                out.push_str("<|turn>model\n");
                if !reasoning
                    && self.token_to_id.contains_key("<|channel>")
                    && self.token_to_id.contains_key("<channel|>")
                {
                    out.push_str("<|channel>thought\n<channel|>");
                }
            }
        } else if is_gemma {
            for msg in messages {
                let role = match msg.role.as_str() {
                    "assistant" => "model",
                    other => other,
                };
                out.push_str("<start_of_turn>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<end_of_turn>\n");
            }
            if add_generation_prompt {
                out.push_str("<start_of_turn>model\n");
            }
        } else if is_llama3 {
            if self.token_to_id.contains_key("<|begin_of_text|>") {
                out.push_str("<|begin_of_text|>");
            }
            for msg in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(&msg.role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(&msg.content);
                out.push_str("<|eot_id|>");
            }
            if add_generation_prompt {
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        } else if is_inkling2 {
            let mut effort_emitted = false;
            for msg in messages {
                if !effort_emitted && msg.role != "system" {
                    out.push_str(
                        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                    );
                    effort_emitted = true;
                }
                let rtok = match msg.role.as_str() {
                    "user" => "<|message_user|>",
                    "assistant" | "model" => "<|message_model|>",
                    "system" => "<|message_system|>",
                    "tool" => "<|message_tool|>",
                    _ => "<|message_user|>",
                };
                out.push_str(rtok);
                out.push_str("<|content_text|>");
                out.push_str(&msg.content);
                out.push_str("<|end_message|>");
                if msg.role == "assistant" || msg.role == "model" {
                    out.push_str("<|content_model_end_sampling|>");
                }
            }
            if !effort_emitted {
                out.push_str(
                    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                );
            }
            if add_generation_prompt {
                out.push_str("<|message_model|><|content_text|>");
            }
        } else if is_ernie55 {
            out.push_str("<|ernie:im_start|>system\n");
            let skip_first_sys = messages.first().is_some_and(|m| m.role == "system");
            if skip_first_sys {
                out.push_str("<ernie:system_setting>\n");
                out.push_str(&messages[0].content);
                out.push_str("\n</ernie:system_setting>\n");
            }
            out.push_str("<ernie:global_setting>\n</ernie:global_setting><|ernie:im_end|>\n");
            let mut first_turn = true;
            for msg in messages.iter().skip(usize::from(skip_first_sys)) {
                if !first_turn {
                    out.push('\n');
                }
                first_turn = false;
                match msg.role.as_str() {
                    "assistant" => {
                        out.push_str("<|ernie:im_start|>assistant\n<ernie:think></ernie:think>");
                        out.push_str(&msg.content);
                        out.push_str("<|ernie:im_end|>");
                    }
                    "tool" => {
                        out.push_str("<|ernie:im_start|>tool\n<ernie:tool_output>");
                        out.push_str(&msg.content);
                        out.push_str("</ernie:tool_output><|ernie:im_end|>");
                    }
                    role => {
                        out.push_str("<|ernie:im_start|>");
                        out.push_str(role);
                        out.push('\n');
                        out.push_str(&msg.content);
                        out.push_str("<|ernie:im_end|>");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str("\n<|ernie:im_start|>assistant\n<ernie:think></ernie:think>");
            }
        } else if is_nemochonk {
            let has_think = self.token_to_id.contains_key("[THINK]")
                && self.token_to_id.contains_key("[/THINK]");
            if self.token_to_id.contains_key("<s>") {
                out.push_str("<s>");
            }
            let mut first_user = true;
            let mut idx = 0usize;
            while idx < messages.len() {
                let role = messages[idx].role.as_str();
                match role {
                    "system" => {
                        out.push_str("[SYSTEM_PROMPT]");
                        out.push_str(&messages[idx].content);
                        out.push_str("[/SYSTEM_PROMPT]");
                        idx += 1;
                    }
                    "user" => {
                        if first_user {
                            first_user = false;
                            if reasoning {
                                out.push_str(
                                    "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]",
                                );
                            } else {
                                out.push_str(
                                    "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS]",
                                );
                            }
                        }
                        out.push_str("[INST]");
                        while idx < messages.len() && messages[idx].role == "user" {
                            if idx > 0 && messages[idx - 1].role == "user" {
                                out.push_str("\n\n");
                            }
                            out.push_str(&messages[idx].content);
                            idx += 1;
                        }
                        out.push_str("[/INST]");
                    }
                    "assistant" => {
                        if has_think && !reasoning {
                            out.push_str("[THINK][/THINK]");
                        }
                        while idx < messages.len() && messages[idx].role == "assistant" {
                            if idx > 0 && messages[idx - 1].role == "assistant" {
                                out.push_str("\n\n");
                            }
                            out.push_str(&messages[idx].content);
                            idx += 1;
                        }
                        out.push_str("</s>");
                    }
                    "tool" => {
                        while idx < messages.len() && messages[idx].role == "tool" {
                            out.push_str("[TOOL_RESULTS]");
                            out.push_str(&messages[idx].content);
                            out.push_str("[/TOOL_RESULTS]");
                            idx += 1;
                        }
                    }
                    _ => {
                        out.push_str(&messages[idx].content);
                        idx += 1;
                    }
                }
            }
            if add_generation_prompt && has_think && !reasoning {
                out.push_str("[THINK][/THINK]");
            }
        } else if is_muse_glimmer {
            let first_sys = messages
                .first()
                .filter(|m| m.role == "system")
                .map(|m| m.content.as_str());
            let rest = if first_sys.is_some() {
                &messages[1..]
            } else {
                messages
            };
            out.push_str("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.");
            if let Some(sys) = first_sys {
                out.push_str("\n\n");
                out.push_str(sys);
            }
            out.push_str(if reasoning {
                "\n\nReasoning strength: 512.\n\nValid recipients: self, user<|eot|>"
            } else {
                "\n\nReasoning strength: 8.\n\nValid recipients: self, user<|eot|>"
            });
            for msg in rest {
                match msg.role.as_str() {
                    "assistant" => {
                        out.push_str("<|start|>assistant to=user<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                    "tool" => {
                        out.push_str("<|start|>tool<|message|><tool_output>\n");
                        out.push_str(&msg.content);
                        out.push_str("\n</tool_output><|eot|>");
                    }
                    role => {
                        out.push_str("<|start|>");
                        out.push_str(role);
                        out.push_str("<|message|>");
                        out.push_str(&msg.content);
                        out.push_str("<|eot|>");
                    }
                }
            }
            if add_generation_prompt {
                out.push_str(if reasoning {
                    "<|start|>assistant"
                } else {
                    "<|start|>assistant to=user<|message|>"
                });
            }
        } else if is_hy4 {
            let hy_start = "<｜hy_start:opensource｜>";
            let hy_mid = "<｜hy_middle:opensource｜>";
            let hy_end = "<｜hy_end:opensource｜>";
            let rmode = "<｜reasoning_mode:opensource｜>";
            let effort = if reasoning { "high" } else { "no_think" };
            let has_leading_sys = messages.first().is_some_and(|m| m.role == "system");
            if !has_leading_sys {
                out.push_str(hy_start);
                out.push_str("system");
                out.push_str(hy_mid);
                out.push_str(rmode);
                out.push_str("reasoning_effort:");
                out.push_str(effort);
                out.push_str(hy_end);
            }
            let mut idx = 0usize;
            let mut last_is_assistant = false;
            while idx < messages.len() {
                let msg = &messages[idx];
                match msg.role.as_str() {
                    "system" => {
                        out.push_str(hy_start);
                        out.push_str("system");
                        out.push_str(hy_mid);
                        out.push_str(&msg.content);
                        if idx == 0 {
                            out.push_str(rmode);
                            out.push_str("reasoning_effort:");
                            out.push_str(effort);
                        }
                        out.push_str(hy_end);
                        last_is_assistant = false;
                        idx += 1;
                    }
                    "user" => {
                        out.push_str(hy_start);
                        out.push_str("user");
                        out.push_str(hy_mid);
                        out.push_str(&msg.content);
                        out.push_str(hy_end);
                        last_is_assistant = false;
                        idx += 1;
                    }
                    "assistant" => {
                        out.push_str(hy_start);
                        out.push_str("assistant");
                        out.push_str(hy_mid);
                        out.push_str("<think:opensource></think:opensource>");
                        out.push_str(&msg.content);
                        out.push_str(hy_end);
                        last_is_assistant = true;
                        idx += 1;
                    }
                    "tool" => {
                        out.push_str(hy_start);
                        out.push_str("tool");
                        out.push_str(hy_mid);
                        while idx < messages.len() && messages[idx].role == "tool" {
                            out.push_str("<tool_response:opensource>");
                            out.push_str(&messages[idx].content);
                            out.push_str("</tool_response:opensource>");
                            idx += 1;
                        }
                        out.push_str(hy_end);
                        last_is_assistant = false;
                    }
                    other => {
                        out.push_str(hy_start);
                        out.push_str(other);
                        out.push_str(hy_mid);
                        out.push_str(&msg.content);
                        out.push_str(hy_end);
                        last_is_assistant = false;
                        idx += 1;
                    }
                }
            }
            if add_generation_prompt && !last_is_assistant {
                out.push_str(hy_start);
                out.push_str("assistant");
                out.push_str(hy_mid);
                if reasoning {
                    out.push_str("<think:opensource>");
                } else {
                    out.push_str("<think:opensource></think:opensource>");
                }
            }
        } else if is_deepseek_v41 {
            if self.token_to_id.contains_key("<｜begin▁of▁sentence｜>") {
                out.push_str("<｜begin▁of▁sentence｜>");
            }
            let has_close_think = self.token_to_id.contains_key("</think>");
            let has_open_think = self.token_to_id.contains_key("<think>");
            let has_system = self.token_to_id.contains_key("<｜System｜>");
            let has_eos = self.token_to_id.contains_key("<｜end▁of▁sentence｜>");
            let first_is_sys = messages.first().is_some_and(|m| m.role == "system");
            if reasoning {
                if has_system {
                    out.push_str("<｜System｜>");
                }
                out.push_str("Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
                if first_is_sys {
                    out.push_str(&messages[0].content);
                }
            }
            let mut assistant_open = false;
            let skip_sys = usize::from(reasoning && first_is_sys);
            for (rel_idx, msg) in messages.iter().skip(skip_sys).enumerate() {
                let idx = rel_idx + skip_sys;
                let next_wants_assistant =
                    messages.get(idx + 1).is_some_and(|m| m.role == "assistant")
                        || (idx + 1 == messages.len() && add_generation_prompt);
                let think_prefix = if reasoning && has_open_think {
                    "<think>"
                } else if has_close_think {
                    "</think>"
                } else {
                    ""
                };
                match msg.role.as_str() {
                    "system" => {
                        if has_system {
                            out.push_str("<｜System｜>");
                        }
                        out.push_str(&msg.content);
                        if idx > 0 && next_wants_assistant {
                            out.push_str("<｜Assistant｜>");
                            out.push_str(think_prefix);
                            assistant_open = true;
                        }
                    }
                    "assistant" => {
                        if !assistant_open {
                            out.push_str("<｜Assistant｜>");
                            if !reasoning && has_close_think {
                                out.push_str("</think>");
                            }
                        }
                        out.push_str(&msg.content);
                        if has_eos {
                            out.push_str("<｜end▁of▁sentence｜>");
                        }
                        assistant_open = false;
                    }
                    "tool" => {
                        out.push_str("<｜User｜><tool_result>");
                        out.push_str(&msg.content);
                        out.push_str("</tool_result>");
                        if next_wants_assistant {
                            out.push_str("<｜Assistant｜>");
                            out.push_str(think_prefix);
                            assistant_open = true;
                        }
                    }
                    _ => {
                        out.push_str("<｜User｜>");
                        out.push_str(&msg.content);
                        if next_wants_assistant {
                            out.push_str("<｜Assistant｜>");
                            out.push_str(think_prefix);
                            assistant_open = true;
                        }
                    }
                }
            }
            if add_generation_prompt && !assistant_open {
                out.push_str("<｜Assistant｜>");
                if reasoning && has_open_think {
                    out.push_str("<think>");
                } else if has_close_think {
                    out.push_str("</think>");
                }
            }
        } else {
            // ChatML (Qwen2 / Qwen2.5 / Qwen3 / Qwen4 / Yi / Hermes)
            let has_think = self.token_to_id.contains_key("<think>")
                && self.token_to_id.contains_key("</think>");
            if is_qwen4 {
                out.push_str(if reasoning {
                    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                } else {
                    "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                });
            }
            for msg in messages {
                let role = if is_qwen4 && msg.role == "developer" {
                    "system"
                } else {
                    msg.role.as_str()
                };
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                if has_think && !reasoning && role == "assistant" {
                    out.push_str("<think></think>");
                }
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
                if has_think {
                    if is_qwen4 && reasoning {
                        out.push_str("<think>");
                    } else if !reasoning {
                        out.push_str("<think></think>");
                    }
                }
            }
        }
        out
    }
}
