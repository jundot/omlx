/* SPDX-License-Identifier: Apache-2.0 */
// marked extension that passes TeX through unchanged, so KaTeX auto-render
// later sees the same delimiters and backslashes the model wrote.
(() => {
    const DISPLAY = /^ {0,3}(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])[ \t]*(?:\n+|$)/;
    const INLINE = /^(?:\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$(?:\\[\s\S]|[^\\$\n])+?\$)/;

    const escapeHtml = text => text.replace(/[&<>"]/g, ch => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[ch]);

    const api = {
        extensions: [
            {
                name: 'displayMath',
                level: 'block',
                tokenizer(src) {
                    const match = DISPLAY.exec(src);
                    if (match) return {type: 'displayMath', raw: match[0], text: match[1]};
                },
                renderer: token => `<p>${escapeHtml(token.text)}</p>\n`,
            },
            {
                name: 'inlineMath',
                level: 'inline',
                start: src => src.match(/[$\\]/)?.index,
                tokenizer(src) {
                    const match = INLINE.exec(src);
                    if (match) return {type: 'inlineMath', raw: match[0]};
                },
                renderer: token => escapeHtml(token.raw),
            },
        ],
    };
    if (typeof window !== 'undefined') window.OmlxMarkdownMath = api;
    if (typeof module !== 'undefined') module.exports = api;
})();
