/// Scholarly annotation system for papyrologists and classicists.
///
/// Supports text-level and glyph-level annotations on flattened scroll surfaces,
/// with TEI XML export for interoperability with standard scholarly tools.

use crate::error::{Result, Vc4dError};

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/// Confidence level for an annotation or reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Confidence {
    Certain,
    Probable,
    Possible,
    Illegible,
}

impl Confidence {
    /// Ordinal rank: higher = more confident.
    fn rank(self) -> u8 {
        match self {
            Confidence::Illegible => 0,
            Confidence::Possible  => 1,
            Confidence::Probable  => 2,
            Confidence::Certain   => 3,
        }
    }

    /// Returns true if `self` is at least as confident as `min`.
    pub fn at_least(self, min: Confidence) -> bool {
        self.rank() >= min.rank()
    }
}

/// A text annotation on a flattened surface region.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct TextAnnotation {
    pub id: String,
    pub segment_id: String,
    pub author: String,
    pub created_at: u64,
    pub updated_at: u64,

    // Region (bounding box on the surface grid)
    pub row_start: u32,
    pub col_start: u32,
    pub row_end: u32,
    pub col_end: u32,

    // Content
    pub transcription: Option<String>,
    pub translation: Option<String>,
    pub commentary: Option<String>,
    pub confidence: Confidence,
    pub references: Vec<String>,
    pub tags: Vec<String>,
}

/// A character-level annotation (glyph identification).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GlyphAnnotation {
    pub id: String,
    pub annotation_id: String,
    pub author: String,
    pub character: String,
    pub alternatives: Vec<String>,
    pub confidence: Confidence,
    pub row: u32,
    pub col: u32,
    pub note: Option<String>,
}

/// Collection of annotations for a segment.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct AnnotationSet {
    pub text_annotations: Vec<TextAnnotation>,
    pub glyph_annotations: Vec<GlyphAnnotation>,
}

// ---------------------------------------------------------------------------
// AnnotationSet impl
// ---------------------------------------------------------------------------

impl AnnotationSet {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a text annotation and return a reference to its id.
    pub fn add_text(&mut self, ann: TextAnnotation) -> &str {
        self.text_annotations.push(ann);
        &self.text_annotations.last().unwrap().id
    }

    /// Add a glyph annotation and return a reference to its id.
    pub fn add_glyph(&mut self, glyph: GlyphAnnotation) -> &str {
        self.glyph_annotations.push(glyph);
        &self.glyph_annotations.last().unwrap().id
    }

    /// Remove the text annotation with the given id. Returns `true` if found.
    pub fn remove_text(&mut self, id: &str) -> bool {
        if let Some(pos) = self.text_annotations.iter().position(|a| a.id == id) {
            self.text_annotations.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Find all text annotations whose bounding box contains (row, col).
    pub fn find_in_region(&self, row: u32, col: u32) -> Vec<&TextAnnotation> {
        self.text_annotations
            .iter()
            .filter(|a| {
                row >= a.row_start && row <= a.row_end
                    && col >= a.col_start && col <= a.col_end
            })
            .collect()
    }

    /// Find all text annotations by a given author.
    pub fn by_author(&self, author: &str) -> Vec<&TextAnnotation> {
        self.text_annotations
            .iter()
            .filter(|a| a.author == author)
            .collect()
    }

    /// Find all text annotations with at least `min` confidence.
    pub fn by_confidence(&self, min: Confidence) -> Vec<&TextAnnotation> {
        self.text_annotations
            .iter()
            .filter(|a| a.confidence.at_least(min))
            .collect()
    }

    /// Serialize to JSON bytes.
    pub fn to_json(&self) -> Result<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Deserialize from JSON bytes.
    pub fn from_json(data: &[u8]) -> Result<Self> {
        serde_json::from_slice(data).map_err(|e| Vc4dError::Serialization(e.to_string()))
    }

    /// Export to TEI XML (Text Encoding Initiative, standard for scholarly corpora).
    ///
    /// Produces a minimal but well-formed TEI document with one `<div>` per
    /// annotation and `<ab>` elements for transcription/translation/commentary.
    pub fn to_tei_xml(&self, segment_name: &str) -> String {
        let mut out = String::new();
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        out.push_str("<TEI xmlns=\"http://www.tei-c.org/ns/1.0\">\n");
        out.push_str("  <teiHeader>\n");
        out.push_str("    <fileDesc>\n");
        out.push_str("      <titleStmt>\n");
        out.push_str(&format!("        <title>{}</title>\n", xml_escape(segment_name)));
        out.push_str("      </titleStmt>\n");
        out.push_str("      <publicationStmt><p>Generated by vc4d</p></publicationStmt>\n");
        out.push_str("      <sourceDesc><p>Herculaneum scroll segment</p></sourceDesc>\n");
        out.push_str("    </fileDesc>\n");
        out.push_str("  </teiHeader>\n");
        out.push_str("  <text>\n");
        out.push_str("    <body>\n");

        for ann in &self.text_annotations {
            let cert = confidence_to_tei(ann.confidence);
            out.push_str(&format!(
                "      <div xml:id=\"{}\" resp=\"{}\" cert=\"{}\">\n",
                xml_escape(&ann.id),
                xml_escape(&ann.author),
                cert,
            ));
            out.push_str(&format!(
                "        <!-- region: rows {}-{}, cols {}-{} -->\n",
                ann.row_start, ann.row_end, ann.col_start, ann.col_end,
            ));

            if let Some(t) = &ann.transcription {
                out.push_str(&format!("        <ab type=\"transcription\">{}</ab>\n", xml_escape(t)));
            }
            if let Some(t) = &ann.translation {
                out.push_str(&format!("        <ab type=\"translation\">{}</ab>\n", xml_escape(t)));
            }
            if let Some(c) = &ann.commentary {
                out.push_str(&format!("        <note>{}</note>\n", xml_escape(c)));
            }

            if !ann.references.is_empty() {
                out.push_str("        <listBibl>\n");
                for r in &ann.references {
                    out.push_str(&format!("          <bibl>{}</bibl>\n", xml_escape(r)));
                }
                out.push_str("        </listBibl>\n");
            }

            if !ann.tags.is_empty() {
                out.push_str("        <keywords>\n");
                for tag in &ann.tags {
                    out.push_str(&format!("          <term>{}</term>\n", xml_escape(tag)));
                }
                out.push_str("        </keywords>\n");
            }

            // Glyph annotations belonging to this text annotation
            let glyphs: Vec<_> = self.glyph_annotations.iter()
                .filter(|g| g.annotation_id == ann.id)
                .collect();
            if !glyphs.is_empty() {
                out.push_str("        <charDecl>\n");
                for g in glyphs {
                    let gcert = confidence_to_tei(g.confidence);
                    out.push_str(&format!(
                        "          <glyph xml:id=\"{}\" cert=\"{}\"><charName>{}</charName></glyph>\n",
                        xml_escape(&g.id),
                        gcert,
                        xml_escape(&g.character),
                    ));
                }
                out.push_str("        </charDecl>\n");
            }

            out.push_str("      </div>\n");
        }

        out.push_str("    </body>\n");
        out.push_str("  </text>\n");
        out.push_str("</TEI>\n");
        out
    }
}

// ---------------------------------------------------------------------------
// XML helpers
// ---------------------------------------------------------------------------

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn confidence_to_tei(c: Confidence) -> &'static str {
    match c {
        Confidence::Certain   => "high",
        Confidence::Probable  => "medium",
        Confidence::Possible  => "low",
        Confidence::Illegible => "unknown",
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ann(id: &str, author: &str, r0: u32, c0: u32, r1: u32, c1: u32) -> TextAnnotation {
        TextAnnotation {
            id: id.into(),
            segment_id: "seg-1".into(),
            author: author.into(),
            created_at: 1000,
            updated_at: 1000,
            row_start: r0,
            col_start: c0,
            row_end: r1,
            col_end: c1,
            transcription: Some("αβγ".into()),
            translation: Some("abc".into()),
            commentary: None,
            confidence: Confidence::Probable,
            references: vec![],
            tags: vec![],
        }
    }

    fn make_glyph(id: &str, ann_id: &str, ch: &str, row: u32, col: u32) -> GlyphAnnotation {
        GlyphAnnotation {
            id: id.into(),
            annotation_id: ann_id.into(),
            author: "scholar".into(),
            character: ch.into(),
            alternatives: vec![],
            confidence: Confidence::Certain,
            row,
            col,
            note: None,
        }
    }

    #[test]
    fn add_remove_text_annotations() {
        let mut set = AnnotationSet::new();
        let ann = make_ann("ann-1", "alice", 0, 0, 10, 10);
        let id = set.add_text(ann).to_owned();
        assert_eq!(id, "ann-1");
        assert_eq!(set.text_annotations.len(), 1);

        assert!(set.remove_text("ann-1"));
        assert!(set.text_annotations.is_empty());
        assert!(!set.remove_text("ann-1")); // already removed
    }

    #[test]
    fn add_glyph_links_to_parent() {
        let mut set = AnnotationSet::new();
        set.add_text(make_ann("ann-1", "alice", 0, 0, 5, 5));
        let glyph = make_glyph("glyph-1", "ann-1", "α", 2, 3);
        let gid = set.add_glyph(glyph).to_owned();
        assert_eq!(gid, "glyph-1");
        assert_eq!(set.glyph_annotations[0].annotation_id, "ann-1");
    }

    #[test]
    fn find_in_region_overlapping() {
        let mut set = AnnotationSet::new();
        set.add_text(make_ann("ann-1", "alice", 5, 5, 15, 15));
        set.add_text(make_ann("ann-2", "bob",   0, 0, 4, 4));   // no overlap

        let found = set.find_in_region(10, 10);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "ann-1");
    }

    #[test]
    fn find_in_region_on_boundary() {
        let mut set = AnnotationSet::new();
        set.add_text(make_ann("ann-1", "alice", 5, 5, 10, 10));

        // On boundary — should be found
        assert_eq!(set.find_in_region(5, 5).len(), 1);
        assert_eq!(set.find_in_region(10, 10).len(), 1);
        // Just outside — not found
        assert_eq!(set.find_in_region(4, 5).len(), 0);
        assert_eq!(set.find_in_region(5, 11).len(), 0);
    }

    #[test]
    fn find_in_region_multiple_overlaps() {
        let mut set = AnnotationSet::new();
        set.add_text(make_ann("ann-1", "alice", 0, 0, 20, 20));
        set.add_text(make_ann("ann-2", "bob",   5, 5, 15, 15));
        set.add_text(make_ann("ann-3", "carol", 30, 30, 40, 40));

        let found = set.find_in_region(10, 10);
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn by_author_filters() {
        let mut set = AnnotationSet::new();
        set.add_text(make_ann("a1", "alice", 0, 0, 5, 5));
        set.add_text(make_ann("a2", "alice", 10, 10, 15, 15));
        set.add_text(make_ann("a3", "bob",   20, 20, 25, 25));

        let alice = set.by_author("alice");
        assert_eq!(alice.len(), 2);
        let bob = set.by_author("bob");
        assert_eq!(bob.len(), 1);
        let nobody = set.by_author("carol");
        assert_eq!(nobody.len(), 0);
    }

    #[test]
    fn by_confidence_certain_includes_all() {
        let mut set = AnnotationSet::new();
        let mut a = make_ann("a1", "alice", 0, 0, 5, 5);
        a.confidence = Confidence::Certain;
        set.add_text(a);
        let mut b = make_ann("a2", "alice", 0, 0, 5, 5);
        b.confidence = Confidence::Probable;
        set.add_text(b);
        let mut c = make_ann("a3", "alice", 0, 0, 5, 5);
        c.confidence = Confidence::Possible;
        set.add_text(c);
        let mut d = make_ann("a4", "alice", 0, 0, 5, 5);
        d.confidence = Confidence::Illegible;
        set.add_text(d);

        // Filtering with Illegible as minimum includes everything
        assert_eq!(set.by_confidence(Confidence::Illegible).len(), 4);
        // Filtering with Possible includes Certain, Probable, Possible (not Illegible)
        assert_eq!(set.by_confidence(Confidence::Possible).len(), 3);
        // Filtering with Probable includes Certain and Probable
        assert_eq!(set.by_confidence(Confidence::Probable).len(), 2);
        // Filtering with Certain includes only Certain
        assert_eq!(set.by_confidence(Confidence::Certain).len(), 1);
    }

    #[test]
    fn by_confidence_illegible_only() {
        let mut set = AnnotationSet::new();
        let mut a = make_ann("a1", "alice", 0, 0, 5, 5);
        a.confidence = Confidence::Illegible;
        set.add_text(a);

        // Only Illegible: Certain filter returns nothing
        assert_eq!(set.by_confidence(Confidence::Certain).len(), 0);
        // Illegible filter returns the one annotation
        assert_eq!(set.by_confidence(Confidence::Illegible).len(), 1);
    }

    #[test]
    fn json_roundtrip() {
        let mut set = AnnotationSet::new();
        let mut ann = make_ann("ann-1", "alice", 1, 2, 10, 20);
        ann.commentary = Some("interesting lacuna".into());
        ann.references = vec!["PHerc 1234".into()];
        ann.tags = vec!["chapter".into(), "lacuna".into()];
        set.add_text(ann);
        set.add_glyph(make_glyph("g-1", "ann-1", "α", 5, 5));

        let json = set.to_json().unwrap();
        let recovered = AnnotationSet::from_json(&json).unwrap();

        assert_eq!(recovered.text_annotations.len(), 1);
        assert_eq!(recovered.text_annotations[0].id, "ann-1");
        assert_eq!(recovered.text_annotations[0].references, vec!["PHerc 1234"]);
        assert_eq!(recovered.glyph_annotations.len(), 1);
        assert_eq!(recovered.glyph_annotations[0].character, "α");
    }

    #[test]
    fn empty_set_json_roundtrip() {
        let set = AnnotationSet::new();
        let json = set.to_json().unwrap();
        let recovered = AnnotationSet::from_json(&json).unwrap();
        assert!(recovered.text_annotations.is_empty());
        assert!(recovered.glyph_annotations.is_empty());
    }

    #[test]
    fn from_json_invalid_returns_error() {
        let result = AnnotationSet::from_json(b"not json");
        assert!(result.is_err());
    }

    #[test]
    fn tei_xml_well_formed_structure() {
        let mut set = AnnotationSet::new();
        let mut ann = make_ann("ann-1", "alice", 0, 0, 10, 10);
        ann.commentary = Some("scholarly note".into());
        ann.references = vec!["Cavallo 1983".into()];
        ann.tags = vec!["letter".into()];
        set.add_text(ann);
        set.add_glyph(make_glyph("g-1", "ann-1", "α", 2, 3));

        let xml = set.to_tei_xml("PHerc 1234 Col. 5");

        // Must start with XML declaration
        assert!(xml.starts_with("<?xml"));
        // Must have TEI root element
        assert!(xml.contains("<TEI"));
        assert!(xml.contains("</TEI>"));
        // Must have required TEI sections
        assert!(xml.contains("<teiHeader>"));
        assert!(xml.contains("</teiHeader>"));
        assert!(xml.contains("<text>"));
        assert!(xml.contains("</text>"));
        assert!(xml.contains("<body>"));
        assert!(xml.contains("</body>"));
        // Annotation content
        assert!(xml.contains("ann-1"));
        assert!(xml.contains("transcription"));
        assert!(xml.contains("αβγ"));
        assert!(xml.contains("scholarly note"));
        assert!(xml.contains("Cavallo 1983"));
        assert!(xml.contains("letter"));
        // Glyph
        assert!(xml.contains("g-1"));
        assert!(xml.contains("charName"));
    }

    #[test]
    fn tei_xml_empty_set() {
        let set = AnnotationSet::new();
        let xml = set.to_tei_xml("empty segment");
        assert!(xml.contains("<TEI"));
        assert!(xml.contains("</TEI>"));
        assert!(xml.contains("empty segment"));
    }

    #[test]
    fn tei_xml_escapes_special_chars() {
        let mut set = AnnotationSet::new();
        let mut ann = make_ann("ann-<1>", "alice & bob", 0, 0, 5, 5);
        ann.transcription = Some("a < b & c".into());
        set.add_text(ann);

        let xml = set.to_tei_xml("test & segment");
        // Special characters must be escaped
        assert!(xml.contains("&amp;"));
        assert!(xml.contains("&lt;"));
    }

    #[test]
    fn confidence_ordering() {
        assert!(Confidence::Certain.at_least(Confidence::Certain));
        assert!(Confidence::Certain.at_least(Confidence::Probable));
        assert!(Confidence::Certain.at_least(Confidence::Possible));
        assert!(Confidence::Certain.at_least(Confidence::Illegible));

        assert!(!Confidence::Illegible.at_least(Confidence::Possible));
        assert!(!Confidence::Possible.at_least(Confidence::Probable));
        assert!(!Confidence::Probable.at_least(Confidence::Certain));
    }
}
