/// Stateful JSON object constraint used for tool-calling / structured outputs.
///
/// Tracks brace/bracket depth and string/escape state across emitted text so invalid
/// continuations can be masked out before sampling (GBNF-style structured decoding).
#[derive(Debug, Clone, Default)]
pub struct JsonConstraint {
    started: bool,
    completed: bool,
    in_string: bool,
    escaped: bool,
    stack: Vec<char>, // '{' or '['
    /// When set, whitespace is not accepted before the opening `{`. The lenient mode allows it,
    /// which lets a model stall emitting spaces/newlines forever under greedy sampling without
    /// ever producing a parseable object.
    strict_start: bool,
}

impl JsonConstraint {
    pub fn new() -> Self {
        Self::default()
    }

    /// Strict variant: the first sampled token must begin the object itself.
    pub fn new_strict() -> Self {
        Self {
            strict_start: true,
            ..Self::default()
        }
    }

    pub fn is_complete(&self) -> bool {
        self.completed
    }

    /// Check whether appending `piece` keeps the prefix a valid JSON object prefix.
    pub fn allows(&self, piece: &str) -> bool {
        let mut sim = self.clone();
        for ch in piece.chars() {
            if !sim.step_char(ch) {
                return false;
            }
        }
        true
    }

    /// Advance the state machine with an accepted token string.
    pub fn accept(&mut self, piece: &str) -> bool {
        for ch in piece.chars() {
            if !self.step_char(ch) {
                return false;
            }
        }
        true
    }

    fn step_char(&mut self, ch: char) -> bool {
        if self.completed {
            return ch.is_whitespace();
        }
        if !self.started {
            if ch.is_whitespace() {
                return !self.strict_start;
            }
            if ch == '{' {
                self.started = true;
                self.stack.push('{');
                return true;
            }
            return false;
        }
        if self.in_string {
            if self.escaped {
                self.escaped = false;
                return true;
            }
            match ch {
                '\\' => self.escaped = true,
                '"' => self.in_string = false,
                c if (c as u32) < 0x20 => return false,
                _ => {}
            }
            return true;
        }
        match ch {
            '"' => self.in_string = true,
            '{' | '[' => self.stack.push(ch),
            '}' => {
                if self.stack.last() != Some(&'{') {
                    return false;
                }
                self.stack.pop();
                if self.stack.is_empty() {
                    self.completed = true;
                }
            }
            ']' => {
                if self.stack.last() != Some(&'[') {
                    return false;
                }
                self.stack.pop();
            }
            _ => {}
        }
        true
    }

    /// Mask logits of candidate tokens that would violate JSON structure.
    pub fn mask_logits<F>(&self, logits: &mut [f32], decode: F)
    where
        F: Fn(u32) -> String,
    {
        for (idx, logit) in logits.iter_mut().enumerate() {
            if *logit == f32::NEG_INFINITY {
                continue;
            }
            let piece = decode(idx as u32);
            if !self.allows(&piece) {
                *logit = f32::NEG_INFINITY;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_json_object_and_rejects_broken_prefix() {
        let mut g = JsonConstraint::new();
        assert!(!g.allows("hello"));
        assert!(g.allows("{\"tool\":"));
        assert!(g.accept("{\"tool\": \"read_file\", \"args\": {\"path\": \"a.rs\"}}"));
        assert!(g.is_complete());
        assert!(!g.allows("extra"));
        assert!(g.allows("\n"));
    }

    #[test]
    fn handles_escaped_quotes_inside_strings() {
        let mut g = JsonConstraint::new();
        assert!(g.accept("{\"msg\": \"hi \\\"world\\\"\"}"));
        assert!(g.is_complete());
    }

    #[test]
    fn strict_start_forces_the_object_open() {
        let mut g = JsonConstraint::new_strict();
        assert!(
            !g.allows(" "),
            "strict mode must not accept leading whitespace"
        );
        assert!(!g.allows("\n"));
        assert!(g.allows("{\"k\": 1}"));
        assert!(g.accept("{\"k\": 1}"));
        assert!(g.is_complete());

        // The lenient mode keeps accepting leading whitespace (existing behavior).
        let mut lenient = JsonConstraint::new();
        assert!(lenient.allows("  "));
        assert!(lenient.accept("\n{\"a\": 1}"));
        assert!(lenient.is_complete());
    }
}
