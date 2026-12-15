// SPDX-License-Identifier: Apache-2.0
// Run with: node --test apps/omlx-web/tests/markdown_math.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const {Marked} = require(path.join(__dirname, '..', 'omlx_web', 'static/js/marked.umd.js'));
const math = require(path.join(__dirname, '..', 'omlx_web', 'static/js/markdown_math.js'));

// Same options as the chat page.
const render = src => new Marked({breaks: true, gfm: true}, math).parse(src);

test('a multi-line display block keeps its backslashes and gets no <br>', () => {
    assert.equal(
        render('$$\n\\boxed{u\\,\\partial_u}\\\\\na<b\n$$'),
        '<p>$$\n\\boxed{u\\,\\partial_u}\\\\\na&lt;b\n$$</p>\n',
    );
    assert.equal(render('Text:\n$$\nx\\;y\n$$\nafter'), '<p>Text:<br>$$\nx\\;y\n$$<br>after</p>\n');
    assert.equal(render('\\[ a_{b} = c_{d} \\]'), '<p>\\[ a_{b} = c_{d} \\]</p>\n');
});

test('inline math keeps its backslashes and underscores', () => {
    assert.equal(
        render('Then $u\\,\\partial_u$ and \\(a_{b}\\,c_{d}\\) hold.'),
        '<p>Then $u\\,\\partial_u$ and \\(a_{b}\\,c_{d}\\) hold.</p>\n',
    );
});

test('markdown outside math is unchanged', () => {
    assert.equal(
        render('Price \\$5, code `$x\\,y$`, *em* and $a_1$'),
        '<p>Price $5, code <code>$x\\,y$</code>, <em>em</em> and $a_1$</p>\n',
    );
});
