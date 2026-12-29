// SPDX-License-Identifier: Apache-2.0
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'omlx_web');
const {Marked} = require(path.join(WEB, 'static/js/marked.umd.js'));
const math = require(path.join(WEB, 'static/js/markdown_math.js'));

const chat = fs.readFileSync(path.join(WEB, 'templates/chat.html'), 'utf8');
const [, options] = /marked\.use\((\{[\s\S]*?\n    \})\);/.exec(chat);
const render = src => new Marked(vm.runInNewContext(`(${options})`), math).parse(src);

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
