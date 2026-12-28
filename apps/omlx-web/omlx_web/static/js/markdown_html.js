/* SPDX-License-Identifier: Apache-2.0 */
(() => {
    const RENDERED_TAGS = new Set((
        'a abbr address article aside audio b bdi bdo big blockquote br caption center cite code col colgroup dd del ' +
        'details dfn div dl dt em figcaption figure font footer h1 h2 h3 h4 h5 h6 header hr i img ins kbd li main ' +
        'mark nav ol p picture pre q rp rt ruby s samp section small source span strike strong sub summary sup ' +
        'table tbody td tfoot th thead time tr tt u ul var video wbr'
    ).split(' '));
    const TAG_NAME = /<[/!?]?([a-z][\w-]*)/gi;
    const DRAWING = /<(svg|math)[\s>][\s\S]*?<\/\1>/gi;
    const LEADING_DRAWING = /^ {0,3}<(svg|math)[\s>][\s\S]*?<\/\1>/i;

    // For marked, undefined leaves the source as text and false runs its own HTML tokenizer.
    const htmlOrText = html => {
        const names = [...html.replace(DRAWING, '').matchAll(TAG_NAME)].map(match => match[1].toLowerCase());
        return names.every(name => RENDERED_TAGS.has(name)) ? false : undefined;
    };

    const drawingToken = (src, block) => {
        const drawing = LEADING_DRAWING.exec(src);
        return drawing && {type: 'html', raw: drawing[0], text: drawing[0], block};
    };

    const api = {
        tokenizer: {
            html(src) {
                const match = this.rules.block.html.exec(src);
                if (match) return drawingToken(src, true) || htmlOrText(match[0]);
            },
            tag(src) {
                const match = this.rules.inline.tag.exec(src);
                if (match) return drawingToken(src, false) || htmlOrText(match[0]);
            },
        },
    };
    if (typeof window !== 'undefined') window.OmlxMarkdownHtml = api;
    if (typeof module !== 'undefined') module.exports = api;
})();
