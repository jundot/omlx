/* SPDX-License-Identifier: Apache-2.0 */
(() => {
    const RENDERED_TAGS = new Set((
        'a abbr address article aside audio b bdi bdo big blockquote br caption center cite code col colgroup dd del ' +
        'details dfn div dl dt em figcaption figure font footer h1 h2 h3 h4 h5 h6 header hr i img ins kbd li main ' +
        'mark nav ol p picture pre q rp rt ruby s samp section small source span strike strong sub summary sup ' +
        'table tbody td tfoot th thead time tr tt u ul var video wbr'
    ).split(' '));
    const DRAWING = /<(svg|math)[\s>](?:<\1[\s>](?:(?!<\/?\1[\s>])[\s\S])*<\/\1>|(?!<\/?\1[\s>])[\s\S])*<\/\1>/gi;
    const LEADING_DRAWING = new RegExp(`^ {0,3}${DRAWING.source}`, 'i');
    const KEPT_OR_TAG = new RegExp(`<!--[\\s\\S]*?(?:-->|$)|${DRAWING.source}|<[/!?]?([a-z][\\w-]*)`, 'gi');

    const escapeUnrendered = html => html.replace(KEPT_OR_TAG, (match, drawing, name) =>
        name && !RENDERED_TAGS.has(name.toLowerCase()) ? `&lt;${match.slice(1)}` : match);

    const joinDrawingLines = src => src.replace(DRAWING, drawing =>
        drawing.replace(/^[^>]+|\n(?=[ \t]*\n)/g, part => part.replace(/\n/g, ' ')));

    const drawingToken = (src, block) => {
        const drawing = LEADING_DRAWING.exec(src);
        return drawing && {type: 'html', raw: drawing[0], text: drawing[0], block};
    };

    const api = {
        tokenizer: {
            html(src) {
                const match = /^ {0,3}</.test(src) && this.rules.block.html.exec(joinDrawingLines(src));
                if (!match) return;
                const raw = src.slice(0, match[0].length);
                const text = escapeUnrendered(raw);
                if (/^ *</.test(text)) return drawingToken(src, true) || {type: 'html', block: true, raw, text};
            },
            tag(src) {
                const match = this.rules.inline.tag.exec(src);
                if (!match) return;
                const [raw] = match;
                // marked: false runs its own tokenizer, which tracks open <a>, <code> and <pre> tags.
                return drawingToken(src, false) || (escapeUnrendered(raw)[0] === '<' ? false :
                    {type: 'text', raw, text: raw.replace(/</g, '&lt;').replace(/>/g, '&gt;')});
            },
        },
    };
    if (typeof window !== 'undefined') window.OmlxMarkdownHtml = api;
    if (typeof module !== 'undefined') module.exports = api;
})();
