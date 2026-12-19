import XCTest
@testable import oMLX

final class ReleaseNotesHTMLTests: XCTestCase {

    func testBareImageLineBecomesImageGroup() {
        let notes = """
            Intro text.

            <img width="2400" height="1350" alt="image-1797598331584" src="https://github.com/user-attachments/assets/5fc6eec1-b608-47b3-9ba2-1ec41629fcbe" />

            After text.
            """
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("Intro text."),
                .imageGroup([
                    ReleaseNotesImage(
                        url: URL(string: "https://github.com/user-attachments/assets/5fc6eec1-b608-47b3-9ba2-1ec41629fcbe")!,
                        alt: "image-1797598331584"
                    ),
                ]),
                .markdown("After text."),
            ]
        )
    }

    func testParagraphWrappedImagesFormOneGroup() {
        let notes = #"<p><img src="https://example.com/a.png" alt="a"><img src="https://example.com/b.png" alt="b"></p>"#
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                    ReleaseNotesImage(url: URL(string: "https://example.com/b.png")!, alt: "b"),
                ]),
            ]
        )
    }

    func testConsecutiveBareImageLinesFormOneGroup() {
        let notes = """
            Pre

            <img src="https://example.com/a.png" alt="a" />
            <img src="https://example.com/b.png" alt="b" />

            Post
            """
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("Pre"),
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                    ReleaseNotesImage(url: URL(string: "https://example.com/b.png")!, alt: "b"),
                ]),
                .markdown("Post"),
            ]
        )
    }

    func testImageInsideTextParagraphStaysMarkdown() {
        let notes = #"See <img src="https://example.com/a.png" alt="a"> inline."#
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testBareImageInsideParagraphStaysMarkdown() {
        let notes = "<p>Intro\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\nOutro</p>"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testBareImageInsideFenceStaysMarkdown() {
        let notes = "```\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\n```"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testQuotedAndUnquotedAttributesBecomeImageGroup() {
        let notes = "<img alt=\"2 > 1\n2\" src=\"https://example.com/a.png\">\n<img src=https://example.com/b.png alt=b>"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "2 > 1 2"),
                    ReleaseNotesImage(url: URL(string: "https://example.com/b.png")!, alt: "b"),
                ]),
            ]
        )
    }

    func testInvalidImageTagStaysMarkdown() {
        let notes = "<img src=\"https://example.com/a.png\" alt=\"a\">\n<img alt=\"missing\">"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testUnclosedImageTagStaysMarkdown() {
        let notes = "Pre\n\n<img src=\"https://example.com/a.png\"\n\nPost >"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testUnclosedParagraphImageStaysMarkdown() {
        let notes = "<p><img src=\"https://example.com/a.png\"\n\nPost ></p>"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testQuotedParagraphAttributesBecomeImageGroup() {
        let notes = "<p title=\"a > b\"><img src=\"https://example.com/a.png\" alt=\"a\"></p>"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
            ]
        )
    }

    func testUnclosedFenceStaysMarkdown() {
        let notes = "```\n\n<img src=\"https://example.com/a.png\">"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testMarkdownStructurePreserved() {
        let notes = "- first\n\n<p>Intro <img src=\"https://example.com/a.png\"> Outro</p>\n\n- second"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testImageAfterFenceBecomesImageGroup() {
        let notes = "```\n\ncode\n```\n\n<img src=\"https://example.com/a.png\" alt=\"a\">"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("```\n\ncode\n```"),
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
            ]
        )
    }

    func testSameLineFenceDoesNotBlockImages() {
        let notes = "```code```\n\n<img src=\"https://example.com/a.png\" alt=\"a\">"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("```code```"),
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
            ]
        )
    }

    func testIndentedFenceStaysMarkdown() {
        let notes = "  ```\ncode\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\n  ```"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [.markdown("```\ncode\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\n  ```")]
        )
    }

    func testUppercaseParagraphStaysMarkdown() {
        let notes = "<P>Intro\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\nOutro</P>"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testWhitespaceAroundParagraphImageBecomesImageGroup() {
        let notes = "  <p><img src=\"https://example.com/a.png\" alt=\"a\"></p>  "
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
            ]
        )
    }

    func testBlankLinesPreserved() {
        let notes = "Intro\n\n\n\n- item\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\nAfter"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("Intro\n\n\n\n- item"),
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
                .markdown("After"),
            ]
        )
    }

    func testUnclosedParagraphBlankLineImageStaysMarkdown() {
        let notes = "<p>Intro\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\nPost"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }
}
