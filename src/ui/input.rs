use std::ops::Range;

/// UTF-8 safe single/multi-line prompt text editor with cursor and selection support.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextEditor {
    text: String,
    cursor: usize,
    selection_anchor: Option<usize>,
}

impl TextEditor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_text(s: impl Into<String>) -> Self {
        let text = s.into();
        let cursor = text.len();
        Self {
            text,
            cursor,
            selection_anchor: None,
        }
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn selection_anchor(&self) -> Option<usize> {
        self.selection_anchor
    }

    pub fn selection_range(&self) -> Option<Range<usize>> {
        let anchor = self.selection_anchor?;
        if anchor == self.cursor {
            None
        } else if anchor < self.cursor {
            Some(anchor..self.cursor)
        } else {
            Some(self.cursor..anchor)
        }
    }

    pub fn selected_text(&self) -> Option<&str> {
        self.selection_range().map(|r| &self.text[r])
    }

    pub fn delete_selection(&mut self) -> bool {
        if let Some(range) = self.selection_range() {
            self.text.replace_range(range.clone(), "");
            self.cursor = range.start;
            self.selection_anchor = None;
            true
        } else {
            self.selection_anchor = None;
            false
        }
    }

    pub fn insert_str(&mut self, s: &str) {
        self.delete_selection();
        if s.is_empty() {
            return;
        }
        self.text.insert_str(self.cursor, s);
        self.cursor += s.len();
    }

    pub fn insert_char(&mut self, ch: char) {
        self.delete_selection();
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn backspace(&mut self) {
        if self.delete_selection() {
            return;
        }
        if self.cursor > 0 {
            let prev = prev_char_boundary(&self.text, self.cursor);
            self.text.replace_range(prev..self.cursor, "");
            self.cursor = prev;
        }
    }

    pub fn delete(&mut self) {
        if self.delete_selection() {
            return;
        }
        if self.cursor < self.text.len() {
            let next = next_char_boundary(&self.text, self.cursor);
            self.text.replace_range(self.cursor..next, "");
        }
    }

    pub fn delete_prev_word(&mut self) {
        if self.delete_selection() {
            return;
        }
        if self.cursor > 0 {
            let target = prev_word_boundary(&self.text, self.cursor);
            self.text.replace_range(target..self.cursor, "");
            self.cursor = target;
        }
    }

    pub fn move_left(&mut self, select: bool) {
        if select {
            let anchor = *self.selection_anchor.get_or_insert(self.cursor);
            self.cursor = prev_char_boundary(&self.text, self.cursor);
            if self.cursor == anchor {
                self.selection_anchor = None;
            }
        } else if let Some(range) = self.selection_range() {
            self.cursor = range.start;
            self.selection_anchor = None;
        } else {
            self.cursor = prev_char_boundary(&self.text, self.cursor);
            self.selection_anchor = None;
        }
    }

    pub fn move_right(&mut self, select: bool) {
        if select {
            let anchor = *self.selection_anchor.get_or_insert(self.cursor);
            self.cursor = next_char_boundary(&self.text, self.cursor);
            if self.cursor == anchor {
                self.selection_anchor = None;
            }
        } else if let Some(range) = self.selection_range() {
            self.cursor = range.end;
            self.selection_anchor = None;
        } else {
            self.cursor = next_char_boundary(&self.text, self.cursor);
            self.selection_anchor = None;
        }
    }

    pub fn move_word_left(&mut self, select: bool) {
        let target = prev_word_boundary(&self.text, self.cursor);
        self.apply_cursor_move(target, select);
    }

    pub fn move_word_right(&mut self, select: bool) {
        let target = next_word_boundary(&self.text, self.cursor);
        self.apply_cursor_move(target, select);
    }

    pub fn move_home(&mut self, select: bool) {
        let line_start = self.text[..self.cursor]
            .rfind('\n')
            .map(|idx| idx + 1)
            .unwrap_or(0);
        self.apply_cursor_move(line_start, select);
    }

    pub fn move_end(&mut self, select: bool) {
        let line_end = self.text[self.cursor..]
            .find('\n')
            .map(|rel| self.cursor + rel)
            .unwrap_or(self.text.len());
        self.apply_cursor_move(line_end, select);
    }

    pub fn select_all(&mut self) {
        if self.text.is_empty() {
            self.selection_anchor = None;
            self.cursor = 0;
        } else {
            self.selection_anchor = Some(0);
            self.cursor = self.text.len();
        }
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
        self.selection_anchor = None;
    }

    pub fn take_text(&mut self) -> String {
        self.cursor = 0;
        self.selection_anchor = None;
        std::mem::take(&mut self.text)
    }

    fn apply_cursor_move(&mut self, target: usize, select: bool) {
        if select {
            let anchor = *self.selection_anchor.get_or_insert(self.cursor);
            self.cursor = target;
            if self.cursor == anchor {
                self.selection_anchor = None;
            }
        } else {
            self.cursor = target;
            self.selection_anchor = None;
        }
    }
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    if idx == 0 {
        return 0;
    }
    s[..idx]
        .char_indices()
        .next_back()
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut iter = s[idx..].char_indices();
    let _ = iter.next();
    iter.next().map(|(rel, _)| idx + rel).unwrap_or(s.len())
}

fn prev_word_boundary(s: &str, idx: usize) -> usize {
    if idx == 0 {
        return 0;
    }
    let chars: Vec<(usize, char)> = s[..idx].char_indices().collect();
    let mut pos = chars.len();

    // Skip trailing whitespace first.
    while pos > 0 && chars[pos - 1].1.is_whitespace() {
        pos -= 1;
    }
    if pos == 0 {
        return 0;
    }

    let word_mode = is_word_char(chars[pos - 1].1);
    while pos > 0 {
        let ch = chars[pos - 1].1;
        if ch.is_whitespace() || is_word_char(ch) != word_mode {
            break;
        }
        pos -= 1;
    }
    chars[pos].0
}

fn next_word_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let chars: Vec<(usize, char)> = s[idx..]
        .char_indices()
        .map(|(rel, ch)| (idx + rel, ch))
        .collect();
    let mut pos = 0;

    // Skip leading whitespace.
    while pos < chars.len() && chars[pos].1.is_whitespace() {
        pos += 1;
    }
    if pos >= chars.len() {
        return s.len();
    }

    let word_mode = is_word_char(chars[pos].1);
    while pos < chars.len() {
        let ch = chars[pos].1;
        if ch.is_whitespace() || is_word_char(ch) != word_mode {
            break;
        }
        pos += 1;
    }

    if pos < chars.len() {
        chars[pos].0
    } else {
        s.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_multibyte_cursor_navigation_and_deletion() {
        let mut ed = TextEditor::new();
        ed.insert_str("伝令🦀AI");
        assert_eq!(ed.text(), "伝令🦀AI");
        assert_eq!(ed.cursor(), "伝令🦀AI".len());

        // Move left across 'I', 'A', '🦀' (4 bytes), '令' (3 bytes).
        ed.move_left(false);
        ed.move_left(false);
        assert_eq!(ed.cursor(), "伝令🦀".len());

        ed.backspace();
        assert_eq!(ed.text(), "伝令AI");
        assert_eq!(ed.cursor(), "伝令".len());

        ed.move_left(false);
        assert_eq!(ed.cursor(), "伝".len());
        ed.delete();
        assert_eq!(ed.text(), "伝AI");

        ed.insert_char('⚡');
        assert_eq!(ed.text(), "伝⚡AI");
        assert!(ed.text().is_char_boundary(ed.cursor()));
    }

    #[test]
    fn word_deletion_and_word_navigation() {
        let mut ed = TextEditor::with_text("cargo test --release   ");
        ed.delete_prev_word();
        assert_eq!(ed.text(), "cargo test --");

        ed.delete_prev_word();
        assert_eq!(ed.text(), "cargo test ");

        ed.delete_prev_word();
        assert_eq!(ed.text(), "cargo ");

        ed.move_home(false);
        assert_eq!(ed.cursor(), 0);
        ed.move_word_right(false);
        assert_eq!(ed.cursor(), 5);
        ed.move_end(false);
        assert_eq!(ed.cursor(), 6);
    }

    #[test]
    fn selection_replacement_and_take_text() {
        let mut ed = TextEditor::with_text("Hello world");
        ed.move_word_left(true);
        assert_eq!(ed.selected_text(), Some("world"));

        ed.insert_str("Denrei 伝令");
        assert_eq!(ed.text(), "Hello Denrei 伝令");
        assert_eq!(ed.selected_text(), None);

        ed.select_all();
        assert_eq!(ed.selected_text(), Some("Hello Denrei 伝令"));

        let taken = ed.take_text();
        assert_eq!(taken, "Hello Denrei 伝令");
        assert!(ed.is_empty());
        assert_eq!(ed.cursor(), 0);
        assert_eq!(ed.selection_anchor(), None);
    }
}
