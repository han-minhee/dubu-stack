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
    is_ling3: bool,
    is_deepseek_v41: bool,
    is_qwen4: bool,
    is_qwen3: bool,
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
        let is_ling3 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && !is_hy4
            && (self.token_to_id.contains_key("<|role_end|>")
                || self
                    .chat_template
                    .as_deref()
                    .is_some_and(|t| t.contains("Bailing V3") || t.contains("<|role_end|>")));
        let is_deepseek_v41 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && !is_hy4
            && !is_ling3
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
            && !is_ling3
            && !is_deepseek_v41
            && self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("Reasoning effort is set to ") || t.contains("Qwen4"));
        let is_qwen3 = !is_minimax_m3
            && !is_gemma4
            && !is_gemma
            && !is_llama3
            && !is_inkling2
            && !is_ernie55
            && !is_nemochonk
            && !is_muse_glimmer
            && !is_hy4
            && !is_ling3
            && !is_deepseek_v41
            && !is_qwen4
            && self
                .chat_template
                .as_deref()
                .is_some_and(|t| t.contains("enable_thinking") || t.contains("Qwen3"));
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
            is_ling3,
            is_deepseek_v41,
            is_qwen4,
            is_qwen3,
        }
    }

    /// Return the opening thinking tag emitted at the end of a reasoning-enabled generation prompt, if any.
    pub fn reasoning_open_tag(&self) -> Option<&'static str> {
        let flags = self.detect_template_flags();
        if flags.is_hy4 {
            Some("<think:opensource>")
        } else if flags.is_qwen3 || flags.is_qwen4 || flags.is_deepseek_v41 || flags.is_ling3 {
            Some("<think>")
        } else {
            None
        }
    }

    /// Whether this tokenizer's chat format emits channel header special tokens
    /// (for example Muse-Glimmer `<|start|>assistant to=user<|message|>`)
    /// that must remain decoded so server output parsing can strip them.
    pub fn has_channel_headers(&self) -> bool {
        self.detect_template_flags().is_muse_glimmer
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
            is_ling3,
            is_deepseek_v41,
            is_qwen4,
            is_qwen3,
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
                if reasoning {
                    out.push_str("<|start|>assistant");
                } else {
                    out.push_str("<|start|>assistant to=user<|message|>");
                }
            }
        } else if is_ling3 {
            let think_instr = if reasoning {
                "detailed thinking on"
            } else {
                "detailed thinking off"
            };
            out.push_str("<role>SYSTEM</role>");
            let mut has_instr = false;
            if let Some(sys) = messages.first().filter(|m| m.role == "system") {
                has_instr = sys.content.contains("detailed thinking on")
                    || sys.content.contains("detailed thinking off");
                out.push_str(&sys.content);
                if !has_instr && !sys.content.is_empty() && !sys.content.ends_with('\n') {
                    out.push('\n');
                }
            }
            if !has_instr {
                out.push_str(think_instr);
            }
            out.push_str("<|role_end|>");
            let mut idx = usize::from(messages.first().is_some_and(|m| m.role == "system"));
            while idx < messages.len() {
                let msg = &messages[idx];
                match msg.role.as_str() {
                    "user" => {
                        out.push_str("<role>HUMAN</role>");
                        out.push_str(&msg.content);
                        out.push_str("<|role_end|>");
                        idx += 1;
                    }
                    "system" => {
                        out.push_str("<role>SYSTEM</role>");
                        out.push_str(&msg.content);
                        out.push_str("<|role_end|>");
                        idx += 1;
                    }
                    "assistant" => {
                        out.push_str("<role>ASSISTANT</role>\n<think></think>");
                        out.push_str(&msg.content);
                        out.push_str("<|role_end|>");
                        idx += 1;
                    }
                    "tool" => {
                        out.push_str("<role>OBSERVATION</role>");
                        while idx < messages.len() && messages[idx].role == "tool" {
                            out.push_str("\n<tool_response>\n");
                            out.push_str(&messages[idx].content);
                            out.push_str("\n</tool_response>");
                            idx += 1;
                        }
                        out.push_str("<|role_end|>");
                    }
                    other => {
                        out.push_str("<role>");
                        out.push_str(other);
                        out.push_str("</role>");
                        out.push_str(&msg.content);
                        out.push_str("<|role_end|>");
                        idx += 1;
                    }
                }
            }
            if add_generation_prompt {
                out.push_str(if reasoning {
                    "<role>ASSISTANT</role>\n<think>"
                } else {
                    "<role>ASSISTANT</role>\n<think></think>"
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
                if has_think && !reasoning && role == "assistant" && !is_qwen3 {
                    out.push_str("<think></think>");
                }
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
                if has_think {
                    if is_qwen3 {
                        if reasoning {
                            out.push_str("<think>");
                        } else {
                            out.push_str("<think>\n\n</think>\n\n");
                        }
                    } else if is_qwen4 && reasoning {
                        out.push_str("<think>");
                    } else if !reasoning {
                        out.push_str("<think></think>");
                    }
                }
            }
        }
        out
    }

    /// Format a Fill-in-the-Middle (FIM) code completion prompt using the model's native markers.
    pub fn format_infill(&self, prefix: &str, suffix: &str) -> String {
        let (p, s, m) = if self.token_to_id.contains_key("<|fim_prefix|>")
            && self.token_to_id.contains_key("<|fim_suffix|>")
            && self.token_to_id.contains_key("<|fim_middle|>")
        {
            ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
        } else if self.token_to_id.contains_key("<｜fim▁begin｜>")
            && self.token_to_id.contains_key("<｜fim▁hole｜>")
            && self.token_to_id.contains_key("<｜fim▁end｜>")
        {
            ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>")
        } else if self.token_to_id.contains_key("<fim_prefix>")
            && self.token_to_id.contains_key("<fim_suffix>")
            && self.token_to_id.contains_key("<fim_middle>")
        {
            ("<fim_prefix>", "<fim_suffix>", "<fim_middle>")
        } else if self.token_to_id.contains_key("<PRE>")
            && self.token_to_id.contains_key("<SUF>")
            && self.token_to_id.contains_key("<MID>")
        {
            ("<PRE>", "<SUF>", "<MID>")
        } else {
            ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>")
        };
        format!("{p}{prefix}{s}{suffix}{m}")
    }

    /// Format rich chat messages with tool-definition injection, tool-call replay,
    /// multimodal text extraction, and effort-granular reasoning across all model families.
    pub fn format_rich_chat(
        &self,
        messages: &[RichChatMessage],
        opts: &ChatFormatOptions<'_>,
    ) -> String {
        let flags = self.detect_template_flags();
        let reasoning_on = opts.reasoning_effort.is_enabled();
        let inject_tools =
            !opts.tools.is_empty() && !matches!(opts.tool_choice, Some("none" | "NONE"));
        let tool_block = if inject_tools {
            Some(render_tool_definitions_block(
                opts.tools,
                opts.tool_choice,
                opts.parallel_tool_calls,
                flags.is_hy4,
                flags.is_ling3,
            ))
        } else {
            None
        };

        // Fold tool definitions and tool-call / tool-result blocks into canonical messages
        // while keeping every model family's exact turn framing intact.
        let mut flat: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
        let mut tools_injected = false;

        for msg in messages {
            let mut body = msg.plain_text();
            if msg.role == "assistant" && !msg.tool_calls.is_empty() {
                for call in &msg.tool_calls {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(&render_assistant_tool_call(
                        call,
                        flags.is_hy4,
                        flags.is_ling3,
                        flags.is_nemochonk,
                    ));
                }
            } else if msg.role == "tool"
                && !flags.is_hy4
                && !flags.is_ling3
                && !flags.is_ernie55
                && !flags.is_nemochonk
                && !flags.is_muse_glimmer
                && !flags.is_deepseek_v41
            {
                let label = msg
                    .name
                    .as_deref()
                    .or(msg.tool_call_id.as_deref())
                    .unwrap_or("tool");
                body = format!(
                    "<tool_response>\n{{\"name\":{},\"content\":{}}}\n</tool_response>",
                    serde_json::to_string(label).unwrap_or_else(|_| "\"tool\"".to_owned()),
                    serde_json::to_string(&body).unwrap_or_else(|_| "\"\"".to_owned()),
                );
            }

            if !tools_injected
                && matches!(msg.role.as_str(), "system" | "developer")
                && let Some(ref block) = tool_block
            {
                if !body.is_empty() {
                    body.push_str("\n\n");
                }
                body.push_str(block);
                tools_injected = true;
            }
            flat.push(ChatMessage {
                role: msg.role.clone(),
                content: body,
            });
        }

        if !tools_injected && let Some(block) = tool_block {
            flat.insert(
                0,
                ChatMessage {
                    role: "system".to_owned(),
                    content: block,
                },
            );
        }

        let mut rendered = self.apply_chat_template_with_reasoning(
            &flat,
            opts.add_generation_prompt,
            reasoning_on,
        );

        // Upgrade binary reasoning markers to exact effort levels when reasoning is enabled.
        if reasoning_on {
            let effort = opts.reasoning_effort;
            if flags.is_qwen4 {
                rendered = rendered.replacen(
                    "Reasoning effort is set to high.",
                    &format!("Reasoning effort is set to {}.", effort.as_str()),
                    1,
                );
            } else if flags.is_deepseek_v41 {
                rendered = rendered.replacen(
                    "Reasoning Effort: 75 ",
                    &format!("Reasoning Effort: {} ", effort.deepseek_effort_score()),
                    1,
                );
            } else if flags.is_nemochonk {
                rendered = rendered.replacen(
                    "\"reasoning_effort\": \"high\"",
                    &format!("\"reasoning_effort\": \"{}\"", effort.as_str()),
                    1,
                );
            } else if flags.is_muse_glimmer {
                rendered = rendered.replacen(
                    "Reasoning strength: 512.",
                    &format!("Reasoning strength: {}.", effort.reasoning_strength()),
                    1,
                );
            } else if flags.is_hy4 {
                rendered = rendered.replacen(
                    "reasoning_effort:high",
                    &format!("reasoning_effort:{}", effort.as_str()),
                    1,
                );
            } else if flags.is_inkling2 {
                rendered = rendered.replacen(
                    "Thinking effort level: 0",
                    &format!("Thinking effort level: {}", effort.thinking_level_num()),
                    1,
                );
            }
        }
        rendered
    }
}

fn render_tool_definitions_block(
    tools: &[ToolDefinition],
    tool_choice: Option<&str>,
    parallel_tool_calls: Option<bool>,
    is_hy4: bool,
    is_ling3: bool,
) -> String {
    let schemas: Vec<serde_json::Value> = tools
        .iter()
        .map(|t| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
            })
        })
        .collect();
    let json_lines = schemas
        .iter()
        .filter_map(|v| serde_json::to_string(v).ok())
        .collect::<Vec<_>>()
        .join("\n");

    let mut out = if is_hy4 {
        format!(
            "# Tools\nYou may call one or more functions using <tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>KEY</arg_key:opensource><arg_value:opensource>VAL</arg_value:opensource></tool_call:opensource></tool_calls:opensource>:\n{json_lines}"
        )
    } else if is_ling3 {
        format!(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n{json_lines}\n</tools>\n\n\
             If none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\n\
             If you need to use a function, for each function call, output the function name and arguments within the following XML format:\n\
             <tool_call>{{function-name}}\n<arg_key>{{arg-key-1}}</arg_key>\n<arg_value>{{arg-value-1}}</arg_value>\n...\n</tool_call>"
        )
    } else {
        format!(
            "# Tools\nYou may call one or more functions to assist with the user query.\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n{json_lines}\n</tools>\n\
             For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
        )
    };
    if let Some(choice) = tool_choice.map(str::trim).filter(|c| !c.is_empty()) {
        if choice.eq_ignore_ascii_case("required") {
            out.push_str("\nYou must call at least one tool in your response.");
        } else if !choice.eq_ignore_ascii_case("auto") && !choice.eq_ignore_ascii_case("none") {
            out.push_str(&format!("\nYou must call the tool named `{choice}`."));
        }
    }
    if parallel_tool_calls == Some(false) {
        out.push_str("\nCall at most one tool per turn.");
    }
    out
}

fn render_assistant_tool_call(
    call: &ToolCallMessage,
    is_hy4: bool,
    is_ling3: bool,
    is_nemochonk: bool,
) -> String {
    if is_ling3 {
        let mut out = format!("<tool_call>{}", call.function.name);
        if let Ok(serde_json::Value::Object(map)) =
            serde_json::from_str::<serde_json::Value>(&call.function.arguments)
        {
            for (k, v) in map {
                let val_str = match v {
                    serde_json::Value::String(s) => s,
                    other => other.to_string(),
                };
                out.push_str(&format!(
                    "\n<arg_key>{k}</arg_key>\n<arg_value>{val_str}</arg_value>"
                ));
            }
        }
        out.push_str("\n</tool_call>");
        return out;
    }
    if is_hy4 {
        let mut out = format!(
            "<tool_calls:opensource><tool_call:opensource>{}",
            call.function.name
        );
        if let Ok(serde_json::Value::Object(map)) =
            serde_json::from_str::<serde_json::Value>(&call.function.arguments)
        {
            for (k, v) in map {
                let val_str = match v {
                    serde_json::Value::String(s) => s,
                    other => other.to_string(),
                };
                out.push_str(&format!(
                    "<arg_key:opensource>{k}</arg_key:opensource><arg_value:opensource>{val_str}</arg_value:opensource>"
                ));
            }
        }
        out.push_str("</tool_call:opensource></tool_calls:opensource>");
        return out;
    }
    let args_val: serde_json::Value = serde_json::from_str(&call.function.arguments)
        .unwrap_or_else(|_| serde_json::Value::String(call.function.arguments.clone()));
    if is_nemochonk {
        let payload = serde_json::json!([{
            "name": call.function.name,
            "arguments": args_val,
        }]);
        return format!("[TOOL_CALLS]{}", payload);
    }
    let payload = serde_json::json!({
        "name": call.function.name,
        "arguments": args_val,
    });
    format!("<tool_call>\n{payload}\n</tool_call>")
}
