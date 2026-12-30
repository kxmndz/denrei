use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StyledSpan {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub code: bool,
    pub strikethrough: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlock {
    Heading {
        level: u8,
        spans: Vec<StyledSpan>,
    },
    Paragraph {
        spans: Vec<StyledSpan>,
    },
    ListItem {
        ordered_index: Option<u64>,
        depth: usize,
        spans: Vec<StyledSpan>,
    },
    CodeBlock {
        lang: Option<String>,
        code: String,
    },
    Quote {
        spans: Vec<StyledSpan>,
    },
    ThematicBreak,
}

#[derive(Debug)]
struct ListState {
    next_ordered_index: Option<u64>,
}

#[derive(Debug)]
struct ItemState {
    ordered_index: Option<u64>,
    depth: usize,
    spans: Vec<StyledSpan>,
    emitted: bool,
}

#[derive(Debug)]
struct CodeBlockState {
    lang: Option<String>,
    code: String,
}

#[derive(Debug, Default)]
struct TableState {
    in_header: bool,
    cell_idx: usize,
    current_row: Vec<StyledSpan>,
    rows: Vec<Vec<StyledSpan>>,
}

/// Parses full or live-streaming Markdown into structured `MdBlock` elements for UI rendering.
/// Gracefully handles unclosed fenced code blocks and partial inline tokens during token streaming.
pub fn parse_markdown(input: &str) -> Vec<MdBlock> {
    let options = Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TABLES;
    let parser = Parser::new_ext(input, options);

    let mut blocks = Vec::new();
    let mut bold_depth: usize = 0;
    let mut italic_depth: usize = 0;
    let mut strike_depth: usize = 0;

    let mut active_heading: Option<(u8, Vec<StyledSpan>)> = None;
    let mut active_code_block: Option<CodeBlockState> = None;
    let mut active_table: Option<TableState> = None;

    let mut quote_depth: usize = 0;
    let mut quote_spans: Vec<StyledSpan> = Vec::new();

    let mut list_stack: Vec<ListState> = Vec::new();
    let mut item_stack: Vec<ItemState> = Vec::new();

    let mut in_paragraph = false;
    let mut paragraph_spans: Vec<StyledSpan> = Vec::new();

    let push_inline = |text: &str,
                       is_code: bool,
                       bold_d: usize,
                       italic_d: usize,
                       strike_d: usize,
                       heading: &mut Option<(u8, Vec<StyledSpan>)>,
                       table: &mut Option<TableState>,
                       q_depth: usize,
                       q_spans: &mut Vec<StyledSpan>,
                       items: &mut Vec<ItemState>,
                       p_spans: &mut Vec<StyledSpan>| {
        let bold = bold_d > 0;
        let italic = italic_d > 0;
        let strike = strike_d > 0;

        if let Some((_, spans)) = heading.as_mut() {
            push_span(spans, text, bold, italic, is_code, strike);
        } else if let Some(tbl) = table.as_mut() {
            push_span(
                &mut tbl.current_row,
                text,
                bold || tbl.in_header,
                italic,
                is_code,
                strike,
            );
        } else if q_depth > 0 {
            push_span(q_spans, text, bold, italic, is_code, strike);
        } else if let Some(item) = items.last_mut() {
            push_span(&mut item.spans, text, bold, italic, is_code, strike);
        } else {
            push_span(p_spans, text, bold, italic, is_code, strike);
        }
    };

    for event in parser {
        match event {
            Event::Start(tag) => match tag {
                Tag::Heading { level, .. } => {
                    flush_list_item_prefix(&mut item_stack, &mut blocks);
                    flush_quote_if_non_empty(&mut quote_spans, &mut blocks);
                    active_heading = Some((heading_level_to_u8(level), Vec::new()));
                }
                Tag::Paragraph => {
                    if quote_depth > 0 {
                        if !quote_spans.is_empty() && !spans_end_with_newline(&quote_spans) {
                            push_span(&mut quote_spans, "\n\n", false, false, false, false);
                        }
                    } else if let Some(item) = item_stack.last_mut() {
                        if !item.spans.is_empty() && !spans_end_with_newline(&item.spans) {
                            push_span(&mut item.spans, "\n", false, false, false, false);
                        }
                    } else {
                        in_paragraph = true;
                        paragraph_spans.clear();
                    }
                }
                Tag::CodeBlock(kind) => {
                    flush_list_item_prefix(&mut item_stack, &mut blocks);
                    flush_quote_if_non_empty(&mut quote_spans, &mut blocks);
                    let lang = match kind {
                        CodeBlockKind::Indented => None,
                        CodeBlockKind::Fenced(info) => {
                            let token = info
                                .split(|c: char| c.is_whitespace() || c == ',')
                                .next()
                                .unwrap_or("")
                                .trim();
                            if token.is_empty() {
                                None
                            } else {
                                Some(token.to_string())
                            }
                        }
                    };
                    active_code_block = Some(CodeBlockState {
                        lang,
                        code: String::new(),
                    });
                }
                Tag::BlockQuote(_) => {
                    if quote_depth == 0 {
                        flush_list_item_prefix(&mut item_stack, &mut blocks);
                        quote_spans.clear();
                    } else if !quote_spans.is_empty() && !spans_end_with_newline(&quote_spans) {
                        push_span(&mut quote_spans, "\n", false, false, false, false);
                    }
                    quote_depth += 1;
                }
                Tag::List(start_index) => {
                    flush_list_item_prefix(&mut item_stack, &mut blocks);
                    flush_quote_if_non_empty(&mut quote_spans, &mut blocks);
                    list_stack.push(ListState {
                        next_ordered_index: start_index,
                    });
                }
                Tag::Item => {
                    let depth = list_stack.len().saturating_sub(1);
                    let ordered_index = list_stack.last_mut().and_then(|list| {
                        list.next_ordered_index.as_mut().map(|idx| {
                            let current = *idx;
                            *idx = idx.saturating_add(1);
                            current
                        })
                    });
                    item_stack.push(ItemState {
                        ordered_index,
                        depth,
                        spans: Vec::new(),
                        emitted: false,
                    });
                }
                Tag::Table(_) => {
                    flush_list_item_prefix(&mut item_stack, &mut blocks);
                    flush_quote_if_non_empty(&mut quote_spans, &mut blocks);
                    active_table = Some(TableState::default());
                }
                Tag::TableHead => {
                    if let Some(tbl) = active_table.as_mut() {
                        tbl.in_header = true;
                        tbl.cell_idx = 0;
                        tbl.current_row.clear();
                    }
                }
                Tag::TableRow => {
                    if let Some(tbl) = active_table.as_mut() {
                        tbl.cell_idx = 0;
                        tbl.current_row.clear();
                    }
                }
                Tag::TableCell => {
                    if let Some(tbl) = active_table.as_mut() {
                        if tbl.cell_idx > 0 {
                            push_span(&mut tbl.current_row, " | ", false, false, false, false);
                        }
                        tbl.cell_idx += 1;
                    }
                }
                Tag::Strong => bold_depth += 1,
                Tag::Emphasis => italic_depth += 1,
                Tag::Strikethrough => strike_depth += 1,
                _ => {}
            },

            Event::End(tag_end) => match tag_end {
                TagEnd::Heading(_) => {
                    if let Some((level, spans)) = active_heading.take() {
                        blocks.push(MdBlock::Heading { level, spans });
                    }
                }
                TagEnd::Paragraph => {
                    if quote_depth == 0 && item_stack.is_empty() {
                        in_paragraph = false;
                        if !paragraph_spans.is_empty() {
                            blocks.push(MdBlock::Paragraph {
                                spans: std::mem::take(&mut paragraph_spans),
                            });
                        }
                    }
                }
                TagEnd::CodeBlock => {
                    if let Some(mut cb) = active_code_block.take() {
                        if cb.code.ends_with('\n') {
                            cb.code.pop();
                            if cb.code.ends_with('\r') {
                                cb.code.pop();
                            }
                        }
                        blocks.push(MdBlock::CodeBlock {
                            lang: cb.lang,
                            code: cb.code,
                        });
                    }
                }
                TagEnd::BlockQuote(_) => {
                    quote_depth = quote_depth.saturating_sub(1);
                    if quote_depth == 0 {
                        flush_quote_if_non_empty(&mut quote_spans, &mut blocks);
                    }
                }
                TagEnd::Item => {
                    if let Some(item) = item_stack.pop() {
                        if !item.spans.is_empty() {
                            let ordered_index = if item.emitted {
                                None
                            } else {
                                item.ordered_index
                            };
                            blocks.push(MdBlock::ListItem {
                                ordered_index,
                                depth: item.depth,
                                spans: item.spans,
                            });
                        }
                    }
                }
                TagEnd::List(_) => {
                    list_stack.pop();
                }
                TagEnd::TableHead => {
                    if let Some(tbl) = active_table.as_mut() {
                        tbl.in_header = false;
                        if !tbl.current_row.is_empty() {
                            tbl.rows.push(std::mem::take(&mut tbl.current_row));
                        }
                    }
                }
                TagEnd::TableRow => {
                    if let Some(tbl) = active_table.as_mut() {
                        if !tbl.current_row.is_empty() {
                            tbl.rows.push(std::mem::take(&mut tbl.current_row));
                        }
                    }
                }
                TagEnd::Table => {
                    if let Some(tbl) = active_table.take() {
                        let mut combined = Vec::new();
                        for (idx, row) in tbl.rows.into_iter().enumerate() {
                            if idx > 0 {
                                push_span(&mut combined, "\n", false, false, false, false);
                            }
                            for span in row {
                                push_span(
                                    &mut combined,
                                    &span.text,
                                    span.bold,
                                    span.italic,
                                    span.code,
                                    span.strikethrough,
                                );
                            }
                        }
                        if !combined.is_empty() {
                            blocks.push(MdBlock::Paragraph { spans: combined });
                        }
                    }
                }
                TagEnd::Strong => bold_depth = bold_depth.saturating_sub(1),
                TagEnd::Emphasis => italic_depth = italic_depth.saturating_sub(1),
                TagEnd::Strikethrough => strike_depth = strike_depth.saturating_sub(1),
                _ => {}
            },

            Event::Text(text) => {
                if let Some(cb) = active_code_block.as_mut() {
                    cb.code.push_str(&text);
                } else {
                    push_inline(
                        &text,
                        false,
                        bold_depth,
                        italic_depth,
                        strike_depth,
                        &mut active_heading,
                        &mut active_table,
                        quote_depth,
                        &mut quote_spans,
                        &mut item_stack,
                        &mut paragraph_spans,
                    );
                }
            }

            Event::Code(code_text) => {
                if let Some(cb) = active_code_block.as_mut() {
                    cb.code.push_str(&code_text);
                } else {
                    push_inline(
                        &code_text,
                        true,
                        bold_depth,
                        italic_depth,
                        strike_depth,
                        &mut active_heading,
                        &mut active_table,
                        quote_depth,
                        &mut quote_spans,
                        &mut item_stack,
                        &mut paragraph_spans,
                    );
                }
            }

            Event::InlineHtml(html) => {
                if let Some(cb) = active_code_block.as_mut() {
                    cb.code.push_str(&html);
                } else {
                    push_inline(
                        &html,
                        false,
                        bold_depth,
                        italic_depth,
                        strike_depth,
                        &mut active_heading,
                        &mut active_table,
                        quote_depth,
                        &mut quote_spans,
                        &mut item_stack,
                        &mut paragraph_spans,
                    );
                }
            }

            Event::Html(html) => {
                if let Some(cb) = active_code_block.as_mut() {
                    cb.code.push_str(&html);
                } else {
                    let trimmed = html.trim_end_matches(['\r', '\n']);
                    if !trimmed.is_empty() {
                        if active_heading.is_some()
                            || active_table.is_some()
                            || quote_depth > 0
                            || !item_stack.is_empty()
                            || in_paragraph
                        {
                            push_inline(
                                trimmed,
                                false,
                                bold_depth,
                                italic_depth,
                                strike_depth,
                                &mut active_heading,
                                &mut active_table,
                                quote_depth,
                                &mut quote_spans,
                                &mut item_stack,
                                &mut paragraph_spans,
                            );
                        } else {
                            blocks.push(MdBlock::Paragraph {
                                spans: vec![StyledSpan {
                                    text: trimmed.to_string(),
                                    ..StyledSpan::default()
                                }],
                            });
                        }
                    }
                }
            }

            Event::SoftBreak => {
                if let Some(cb) = active_code_block.as_mut() {
                    cb.code.push('\n');
                } else {
                    push_inline(
                        " ",
                        false,
                        bold_depth,
                        italic_depth,
                        strike_depth,
                        &mut active_heading,
                        &mut active_table,
                        quote_depth,
                        &mut quote_spans,
                        &mut item_stack,
                        &mut paragraph_spans,
                    );
                }
            }

            Event::HardBreak => {
                if let Some(cb) = active_code_block.as_mut() {
                    cb.code.push('\n');
                } else {
                    push_inline(
                        "\n",
                        false,
                        bold_depth,
                        italic_depth,
                        strike_depth,
                        &mut active_heading,
                        &mut active_table,
                        quote_depth,
                        &mut quote_spans,
                        &mut item_stack,
                        &mut paragraph_spans,
                    );
                }
            }

            Event::Rule => {
                flush_list_item_prefix(&mut item_stack, &mut blocks);
                flush_quote_if_non_empty(&mut quote_spans, &mut blocks);
                blocks.push(MdBlock::ThematicBreak);
            }

            Event::TaskListMarker(checked) => {
                let marker = if checked { "[x] " } else { "[ ] " };
                push_inline(
                    marker,
                    false,
                    bold_depth,
                    italic_depth,
                    strike_depth,
                    &mut active_heading,
                    &mut active_table,
                    quote_depth,
                    &mut quote_spans,
                    &mut item_stack,
                    &mut paragraph_spans,
                );
            }

            Event::FootnoteReference(label) => {
                let formatted = format!("[^{label}]");
                push_inline(
                    &formatted,
                    false,
                    bold_depth,
                    italic_depth,
                    strike_depth,
                    &mut active_heading,
                    &mut active_table,
                    quote_depth,
                    &mut quote_spans,
                    &mut item_stack,
                    &mut paragraph_spans,
                );
            }

            Event::InlineMath(math) | Event::DisplayMath(math) => {
                push_inline(
                    &math,
                    true,
                    bold_depth,
                    italic_depth,
                    strike_depth,
                    &mut active_heading,
                    &mut active_table,
                    quote_depth,
                    &mut quote_spans,
                    &mut item_stack,
                    &mut paragraph_spans,
                );
            }
        }
    }

    if !paragraph_spans.is_empty() {
        blocks.push(MdBlock::Paragraph {
            spans: paragraph_spans,
        });
    }

    blocks
}

/// Extracts `(lang, code)` for every `MdBlock::CodeBlock` in `input` in appearance order,
/// enabling shortcuts like `Alt+Y` to grab the latest fenced/indented code block even mid-stream.
pub fn extract_code_blocks(input: &str) -> Vec<(Option<String>, String)> {
    parse_markdown(input)
        .into_iter()
        .filter_map(|block| match block {
            MdBlock::CodeBlock { lang, code } => Some((lang, code)),
            _ => None,
        })
        .collect()
}

fn heading_level_to_u8(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

fn push_span(
    spans: &mut Vec<StyledSpan>,
    text: &str,
    bold: bool,
    italic: bool,
    code: bool,
    strikethrough: bool,
) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = spans.last_mut() {
        if last.bold == bold
            && last.italic == italic
            && last.code == code
            && last.strikethrough == strikethrough
        {
            last.text.push_str(text);
            return;
        }
    }
    spans.push(StyledSpan {
        text: text.to_string(),
        bold,
        italic,
        code,
        strikethrough,
    });
}

fn spans_end_with_newline(spans: &[StyledSpan]) -> bool {
    spans
        .last()
        .map(|s| s.text.ends_with('\n'))
        .unwrap_or(false)
}

fn flush_list_item_prefix(item_stack: &mut [ItemState], blocks: &mut Vec<MdBlock>) {
    if let Some(item) = item_stack.last_mut() {
        if !item.spans.is_empty() {
            let spans = std::mem::take(&mut item.spans);
            let ordered_index = if item.emitted {
                None
            } else {
                item.ordered_index
            };
            blocks.push(MdBlock::ListItem {
                ordered_index,
                depth: item.depth,
                spans,
            });
            item.emitted = true;
        }
    }
}

fn flush_quote_if_non_empty(quote_spans: &mut Vec<StyledSpan>, blocks: &mut Vec<MdBlock>) {
    if !quote_spans.is_empty() {
        blocks.push(MdBlock::Quote {
            spans: std::mem::take(quote_spans),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_headings_inline_styles_quotes_and_breaks() {
        let md = "# Overview\n\nUse **bold**, *italic*, ***both***, `cargo test`, and ~~old~~ with Option<String>.\n\n> Tip: **fast** Wayland overlay\n\n---";
        let blocks = parse_markdown(md);

        assert_eq!(
            blocks,
            vec![
                MdBlock::Heading {
                    level: 1,
                    spans: vec![StyledSpan {
                        text: "Overview".to_string(),
                        ..StyledSpan::default()
                    }],
                },
                MdBlock::Paragraph {
                    spans: vec![
                        StyledSpan {
                            text: "Use ".to_string(),
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: "bold".to_string(),
                            bold: true,
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: ", ".to_string(),
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: "italic".to_string(),
                            italic: true,
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: ", ".to_string(),
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: "both".to_string(),
                            bold: true,
                            italic: true,
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: ", ".to_string(),
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: "cargo test".to_string(),
                            code: true,
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: ", and ".to_string(),
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: "old".to_string(),
                            strikethrough: true,
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: " with Option<String>.".to_string(),
                            ..StyledSpan::default()
                        },
                    ],
                },
                MdBlock::Quote {
                    spans: vec![
                        StyledSpan {
                            text: "Tip: ".to_string(),
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: "fast".to_string(),
                            bold: true,
                            ..StyledSpan::default()
                        },
                        StyledSpan {
                            text: " Wayland overlay".to_string(),
                            ..StyledSpan::default()
                        },
                    ],
                },
                MdBlock::ThematicBreak,
            ]
        );
    }

    #[test]
    fn parses_nested_ordered_and_unordered_lists_in_reading_order() {
        let md = "1. First step\n   - Sub bullet A\n   - Sub bullet B\n2. Second step";
        let blocks = parse_markdown(md);

        assert_eq!(
            blocks,
            vec![
                MdBlock::ListItem {
                    ordered_index: Some(1),
                    depth: 0,
                    spans: vec![StyledSpan {
                        text: "First step".to_string(),
                        ..StyledSpan::default()
                    }],
                },
                MdBlock::ListItem {
                    ordered_index: None,
                    depth: 1,
                    spans: vec![StyledSpan {
                        text: "Sub bullet A".to_string(),
                        ..StyledSpan::default()
                    }],
                },
                MdBlock::ListItem {
                    ordered_index: None,
                    depth: 1,
                    spans: vec![StyledSpan {
                        text: "Sub bullet B".to_string(),
                        ..StyledSpan::default()
                    }],
                },
                MdBlock::ListItem {
                    ordered_index: Some(2),
                    depth: 0,
                    spans: vec![StyledSpan {
                        text: "Second step".to_string(),
                        ..StyledSpan::default()
                    }],
                },
            ]
        );
    }

    #[test]
    fn extracts_code_blocks_and_handles_unclosed_streaming_fence() {
        let streaming_md = concat!(
            "First snippet:\n\n",
            "```bash\n",
            "umbriel focused-window\n",
            "```\n\n",
            "Streaming second snippet:\n\n",
            "```rust\n",
            "fn main() {\n",
            "    println!(\"hello denrei\");"
        );

        let blocks = parse_markdown(streaming_md);
        assert!(matches!(
            blocks.last(),
            Some(MdBlock::CodeBlock {
                lang: Some(l),
                code
            }) if l == "rust" && code == "fn main() {\n    println!(\"hello denrei\");"
        ));

        let extracted = extract_code_blocks(streaming_md);
        assert_eq!(
            extracted,
            vec![
                (
                    Some("bash".to_string()),
                    "umbriel focused-window".to_string()
                ),
                (
                    Some("rust".to_string()),
                    "fn main() {\n    println!(\"hello denrei\");".to_string()
                ),
            ]
        );
    }

    #[test]
    fn renders_tables_cleanly_into_styled_spans() {
        let md = "| Key | Action |\n| --- | --- |\n| `Esc` | **Cancel** |";
        let blocks = parse_markdown(md);
        assert_eq!(blocks.len(), 1);
        match &blocks[0] {
            MdBlock::Paragraph { spans } => {
                let joined: String = spans.iter().map(|s| s.text.as_str()).collect();
                assert_eq!(joined, "Key | Action\nEsc | Cancel");
                assert!(spans.iter().any(|s| s.text == "Esc" && s.code));
                assert!(spans.iter().any(|s| s.text == "Cancel" && s.bold));
            }
            other => panic!("expected table paragraph, got {other:?}"),
        }
    }
}
