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
}