// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const {Marked} = require(path.join(WEB, 'static/js/marked.umd.js'));
const html = require(path.join(WEB, 'static/js/markdown_html.js'));
const math = require(path.join(WEB, 'static/js/markdown_math.js'));

const chat = fs.readFileSync(path.join(WEB, 'templates/chat.html'), 'utf8');
const [, options] = /marked\.use\((\{[\s\S]*?\n    \})\);/.exec(chat);
const render = src => new Marked(vm.runInNewContext(`(${options})`), html, math).parse(src);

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
    assert.equal(render('From $10 to **$20** a month'), '<p>From $10 to <strong>$20</strong> a month</p>\n');
    assert.equal(
        render('$$a$$ is short.\n\n## Next\n\n$$\nb\n$$'),
        '<p>$$a$$ is short.</p>\n<h2>Next</h2>\n<p>$$\nb\n$$</p>\n',
    );
});

test('only a double tilde strikes text through', () => {
    assert.equal(
        render('3~5 people, 10~20 dollars, ~~old~~ new'),
        '<p>3~5 people, 10~20 dollars, <del>old</del> new</p>\n',
    );
});

test('a tag the page cannot render is shown as text', () => {
    assert.equal(
        render('Set <title> in cd <folder>.\n\n<script>\nlet a = 1;\n\n## Next'),
        '<p>Set &lt;title&gt; in cd &lt;folder&gt;.</p>\n<p>&lt;script&gt;<br>let a = 1;</p>\n<h2>Next</h2>\n',
    );
});

test('formatting tags and drawings still render', () => {
    assert.equal(render('a<br>b<sub>2</sub>'), '<p>a<br>b<sub>2</sub></p>\n');
    assert.equal(
        render('Dot: <svg width="9"><circle r="4"/></svg>'),
        '<p>Dot: <svg width="9"><circle r="4"/></svg></p>\n',
    );
    assert.equal(
        render('<svg>\n<circle r="4"/>\n\n<circle r="2"/>\n</svg>\n\nTwo dots'),
        '<svg>\n<circle r="4"/>\n\n<circle r="2"/>\n</svg><p>Two dots</p>\n',
    );
});

test('an unknown tag inside code or an HTML block is text and the rest stays HTML', () => {
    assert.equal(render('Use <code><title></code>.'), '<p>Use <code>&lt;title&gt;</code>.</p>\n');
    assert.equal(
        render('<table>\n<tr><td>vector<int></td></tr>\n</table>'),
        '<table>\n<tr><td>vector&lt;int></td></tr>\n</table>',
    );
    const unchanged = '<!-- <repo-url> -->\n<div>\n<svg>\n<svg><circle r="4"/></svg>\n\n<rect/>\n</svg>\n</div>';
    assert.equal(render(unchanged), unchanged);
});
