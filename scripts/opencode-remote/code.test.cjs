"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "mobile", "render.js"), "utf8");

function renderFixture() {
  function createElement(tagName) {
    return {
      tagName, children: [], attributes: {},
      append(...children) { this.children.push(...children); },
      replaceChildren(fragment) { this.children = fragment.children; },
      setAttribute(key, value) { this.attributes[key] = value; },
      addEventListener() {},
      set textContent(text) { this.children = [{ textContent: text }]; },
      get textContent() { return this.children.map(item => item.textContent).join(""); },
    };
  }
  const document = {
    createElement, createElementNS: (_, tagName) => createElement(tagName),
    createTextNode: textContent => ({ textContent }), createDocumentFragment: () => createElement("fragment"),
  };
  const window = {};
  vm.runInNewContext(source, { document, window });
  const { codeBlock, markdown } = window.MobileRender;
  function message(text) {
    const result = createElement("div");
    markdown(result, text);
    return result;
  }
  return { codeBlock, message };
}

function read(block) {
  const [header, pre] = block.children;
  const [code] = pre.children;
  return {
    label: header.children[0].textContent,
    actions: header.children.slice(2).map(node => node.attributes["aria-label"]),
    tokens: code.children.filter(node => node.tagName).map(node => [node.className, node.textContent]),
    text: code.textContent,
  };
}

test("Markdown preserves fenced source and labels each independent code control", () => {
  const { message } = renderFixture();
  const snippet = 'const output = "<script>alert(1)</script>"; // static';
  const [js, python] = message("~~~js title\n" + snippet + "\n~~~\n~~~py\nprint(42)").children;
  const first = read(js);
  assert.equal(first.label, "JavaScript");
  assert.deepEqual(first.actions, ["Copy code", "Expand code"]);
  assert.equal(first.text, snippet);
  assert.deepEqual(first.tokens, [
    ["syntax-keyword", "const"], ["syntax-name", "output"],
    ["syntax-string", '"<script>alert(1)</script>"'], ["syntax-comment", "// static"],
  ]);
  assert.equal(read(python).label, "Python");
  assert.equal(read(python).text, "print(42)");
});

test("project files, patches and code labels never become executable markup", () => {
  const { codeBlock } = renderFixture();
  const content = '  "x": "<img src=x>"\r\n';
  const json = read(codeBlock(content, "folder.with.dots/settings.JSON"));
  assert.equal(json.label, "JSON");
  assert.equal(json.text, content);
  assert.equal(read(codeBlock("ok", '<img>')).label, "Code");
  const patch = "--- a/name\n+++ b/name\n@@ -1 +1 @@\n-old\n+<img src=x>\n unchanged";
  const diff = read(codeBlock(patch, "diff"));
  assert.equal(diff.text, patch);
  assert.deepEqual(diff.tokens.slice(-2), [["syntax-deletion", "-old"], ["syntax-addition", "+<img src=x>"]]);
});

test("bounded highlighting keeps all source text for a large or unfinished block", () => {
  const { codeBlock } = renderFixture();
  const text = "return 42;\n".repeat(5500) + '"unterminated';
  const result = read(codeBlock(text, "typescript"));
  assert.equal(result.text, text);
  assert.ok(result.tokens.length <= 4000);
});
