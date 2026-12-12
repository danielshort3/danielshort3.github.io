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
  vm.runInNewContext(source, { document, window, URL });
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

test("a calculus summary renders as a semantic table with formatted cells and dividers", () => {
  const { message } = renderFixture();
  const reply = message([
    "Integrals answer: *What's the total?*",
    "---",
    "### Quick summary",
    "| Concept | Question it answers | Symbol | Example |",
    "|---|---|---|---|",
    "| **Derivative** | How fast is it changing *right now*? | `f′(x)` | Speed from position |",
    "| **Integral** | How much has accumulated *in total*? | `∫ f(x) dx` | Distance from speed |",
    "| **Fundamental Thm** | They undo each other | — | The bridge between them |",
    "---",
    "Want to go deeper?",
  ].join("\r\n"));
  assert.deepEqual(reply.children.map(node => node.tagName), ["p", "hr", "h3", "div", "hr", "p"]);
  assert.equal(reply.children[0].children[1].tagName, "em");
  assert.equal(reply.children[0].textContent, "Integrals answer: What's the total?");
  const wrapper = reply.children[3];
  assert.equal(wrapper.tabIndex, 0);
  assert.equal(wrapper.attributes.role, "region");
  assert.ok(wrapper.attributes["aria-label"]);
  const [table] = wrapper.children;
  assert.equal(table.tagName, "table");
  const [head, body] = table.children;
  assert.equal(head.tagName, "thead");
  assert.equal(body.tagName, "tbody");
  const headers = head.children[0].children;
  assert.deepEqual(headers.map(node => node.textContent), ["Concept", "Question it answers", "Symbol", "Example"]);
  assert.ok(headers.every(node => node.tagName === "th" && node.attributes.scope === "col"));
  assert.equal(body.children.length, 3);
  const row = body.children[0].children;
  assert.deepEqual(row.map(node => node.textContent), ["Derivative", "How fast is it changing right now?", "f′(x)", "Speed from position"]);
  assert.equal(row[0].children[0].tagName, "strong");
  assert.equal(row[1].children[1].tagName, "em");
  assert.equal(row[2].children[0].tagName, "code");
});

test("tables support optional outer pipes, alignment, inert content and escaped delimiters", () => {
  const { message } = renderFixture();
  const [wrapper] = message([
    "Name | Syntax | Link",
    ":--- | :---: | ---:",
    "_A_ \\| B | `a | b` | [Read](https://example.test/doc)",
    "<img src=x onerror=alert(1)> | | [Unsafe](javascript:alert(1))",
  ].join("\n")).children;
  const [head, body] = wrapper.children[0].children;
  const [first, second] = body.children;
  assert.equal(head.children[0].children[1].className, "align-center");
  assert.equal(first.children[2].className, "align-right");
  assert.equal(first.children[0].textContent, "A | B");
  assert.equal(first.children[0].children[0].tagName, "em");
  assert.equal(first.children[1].textContent, "a | b");
  assert.equal(first.children[2].children[0].href, "https://example.test/doc");
  assert.equal(second.children[1].textContent, "");
  assert.equal(second.children[0].textContent, "<img src=x onerror=alert(1)>");
  assert.ok(second.children.every(cell => cell.children.every(child => !child.tagName)));
});

test("incomplete tables, multiplication, identifiers and fenced Markdown stay literal", () => {
  const { message } = renderFixture();
  const source = "A | B\n---|---\n*value* | 5\n---";
  const [block, text, partial, rule] = message([
    "~~~md", source, "~~~", "2 * x * 4, a*b*c, total_per_row", "",
    "| A | B |", "|---|", "***",
  ].join("\n")).children;
  assert.equal(read(block).text, source);
  assert.equal(text.textContent, "2 * x * 4, a*b*c, total_per_row");
  assert.equal(partial.textContent, "| A | B |\n|---|");
  assert.equal(rule.tagName, "hr");
});
