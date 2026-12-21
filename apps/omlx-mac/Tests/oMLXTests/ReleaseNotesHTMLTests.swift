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

    func testBareImageInsideFenceStaysMarkdown() {
        let notes = "```\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\n```\n\n~~~\n\n<img src=\"https://example.com/b.png\" alt=\"b\">\n\n~~~"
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

    func testUnclosedParagraphImageStaysMarkdown() {
        let notes = "<p><img src=\"https://example.com/a.png\"\n\nPost ></p>"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }

    func testUnclosedFenceStaysMarkdown() {
        let notes = "Intro\r\n\r\n```\r\n\r\n<img src=\"https://example.com/a.png\">"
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

    func testImageBetweenCodeBlocksBecomesImageGroup() {
        let notes = "```bash\npip install omlx\n```\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\n```bash\nomlx serve\n```"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("```bash\npip install omlx\n```"),
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
                .markdown("```bash\nomlx serve\n```"),
            ]
        )
    }

    func testInlineParagraphTagDoesNotHideLaterImage() {
        let notes = "- Fixed `<p>` handling\n\n<p align=\"center\"><img src=\"https://example.com/a.png\" alt=\"a\"></p>\n\nEnd"
        XCTAssertEqual(
            ReleaseNotesHTML.blocks(from: notes),
            [
                .markdown("- Fixed `<p>` handling"),
                .imageGroup([
                    ReleaseNotesImage(url: URL(string: "https://example.com/a.png")!, alt: "a"),
                ]),
                .markdown("End"),
            ]
        )
    }

    func testUnclosedParagraphBlankLineImageStaysMarkdown() {
        let notes = "<p>Intro\n\n<img src=\"https://example.com/a.png\" alt=\"a\">\n\nPost"
        XCTAssertEqual(ReleaseNotesHTML.blocks(from: notes), [.markdown(notes)])
    }
}
