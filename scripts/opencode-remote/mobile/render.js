"use strict";

(() => {
  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function safeLink(text, href) {
    try {
      const url = new URL(href);
      if (!["https:", "http:"].includes(url.protocol))
        return element("span", text);
      const link = element("a", text);
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      return link;
    } catch {
      return element("span", text);
    }
  }

  // Require word boundaries around emphasis so multiplication and identifiers stay literal.
  const inlineTokens = new RegExp([
    /\\([*_|\\])/, /`([^`\n]+)`/, /\*\*([^*\n]+)\*\*/,
    /(?<![\w*])\*(?!\s)([^*\n]+)(?<!\s)\*(?![\w*])/,
    /(?<!\w)_(?!\s)([^_\n]+)(?<!\s)_(?!\w)/,
    /\[([^\[\]\n]+)\]\((https?:\/\/[^\s)]+)\)/,
  ].map(pattern => pattern.source).join("|"), "g");

  function inline(container, text) {
    let position = 0;
    for (const match of text.matchAll(inlineTokens)) {
      if (match.index > position) container.append(document.createTextNode(text.slice(position, match.index)));
      const [, literal, code, bold, stars, underscores, label, href] = match;
      if (literal) container.append(document.createTextNode(literal));
      else if (code) container.append(element("code", code));
      else if (bold) container.append(element("strong", bold));
      else if (stars || underscores) container.append(element("em", stars || underscores));
      else container.append(safeLink(label, href));
      position = match.index + match[0].length;
    }
    if (position < text.length) container.append(document.createTextNode(text.slice(position)));
  }

  function tableCells(line) {
    const text = line.trim();
    const cells = [];
    let start = 0;
    // Only unescaped pipes outside code spans separate cells. Outer pipes are optional.
    for (const match of text.matchAll(/\\.|`[^`]*`|\|/g)) {
      if (match[0] !== "|") continue;
      if (match.index > 0) cells.push(text.slice(start, match.index).trim());
      start = match.index + 1;
    }
    if (!start) return null;
    if (start < text.length) cells.push(text.slice(start).trim());
    return cells;
  }

  function replyTable(lines, index) {
    const markers = tableCells(lines[index + 1]);
    if (!markers?.length || !markers.every(marker => /^:?-+:?$/.test(marker))) return;
    const headers = tableCells(lines[index]);
    if (headers?.length !== markers.length) return;
    const wrapper = element("div", undefined, "reply-table");
    wrapper.tabIndex = 0;
    wrapper.setAttribute("role", "region");
    wrapper.setAttribute("aria-label", "Response table");
    const table = element("table");
    const head = element("thead");
    const body = element("tbody");
    wrapper.append(table);
    table.append(head, body);
    function row(cells, header) {
      const tr = element("tr");
      cells.forEach((value, column) => {
        const marker = markers[column];
        const cell = element(header ? "th" : "td");
        if (header) cell.setAttribute("scope", "col");
        if (marker.endsWith(":")) cell.className = marker.startsWith(":") ? "align-center" : "align-right";
        inline(cell, value);
        tr.append(cell);
      });
      return tr;
    }
    head.append(row(headers, true));
    let last = index + 1;
    while (lines[last + 1]?.includes("|")) {
      const cells = tableCells(lines[last + 1]);
      if (!cells?.length || cells.length > headers.length) break;
      body.append(row(cells, false));
      last++;
    }
    return { wrapper, last };
  }

  const languageNames = new Map([
    ["JavaScript", "js jsx mjs cjs javascript"], ["TypeScript", "ts tsx mts cts typescript"],
    ["Python", "python py pyw"], ["Shell", "bash sh zsh shell console"], ["PowerShell", "ps1 powershell pwsh"],
    ["JSON", "json jsonc jsonl"], ["HTML", "html htm"], ["XML", "xml svg"], ["CSS", "css scss sass"],
    ["Markdown", "md markdown mdx"], ["YAML", "yml yaml"], ["SQL", "sql"], ["C", "c h"],
    ["C++", "cpp cc hpp c++"], ["C#", "cs csharp c#"], ["Java", "java"], ["Kotlin", "kt kts kotlin"],
    ["Ruby", "rb ruby"], ["PHP", "php"], ["Rust", "rs rust"], ["Go", "go golang"], ["Swift", "swift"],
    ["Diff", "patch diff"], ["Plain text", "txt text plaintext"]
  ].flatMap(([label, names]) => names.split(" ").map(name => [name, label])));

  const keywords = new Set(("and as async await break case catch class const continue def default do " +
    "else elif end enum export extends finally fn for from func function if implements import in interface " +
    "is let match module mut new not of or package private protected public raise return static struct " +
    "switch this throw try type use var void while with yield select where join insert update delete " +
    "group by order limit into values create table null true false undefined none").split(" "));

  const codeTokens = new RegExp([
    /<!--[\s\S]*?(?:-->|$)/, /\/\*[\s\S]*?(?:\*\/|$)/, /\/\/[^\r\n]*/,
    /"(?:\\[\s\S]?|[^"\\\r\n])*(?:"|(?=[\r\n]|$))/,
    /'(?:\\[\s\S]?|[^'\\\r\n])*(?:'|(?=[\r\n]|$))/,
    /\x60(?:\\[\s\S]?|[^\x60\\])*(?:\x60|$)/,
    /\b(?:0x[\da-f]+|\d+(?:\.\d+)?)\b/, /<\/?[a-z][\w:-]*/, /[$\w]+/
  ].map(pattern => pattern.source).join("|"), "gi");

  function tokenPattern(language) {
    if (language === "Diff") return /^(?:@@|diff |index |[-+])[^\r\n]*/gm;
    if (["Python", "Ruby", "Shell", "PowerShell", "YAML"].includes(language))
      return new RegExp(/#[^\r\n]*/.source + "|" + codeTokens.source, "gi");
    if (language === "SQL") return new RegExp(/--[^\r\n]*/.source + "|" + codeTokens.source, "gi");
    if (language === "Markdown") return new RegExp(/^#{1,6} .*/.source + "|" + codeTokens.source, "gim");
    return codeTokens;
  }

  // Tokens and all intervening text stay inert, including malformed or unfinished
  // fences. Bound the number of spans for large files and minified bundles.
  function highlightedCode(text, language) {
    const code = element("code");
    if (language === "Plain text" || text.length > 205000) {
      code.textContent = text;
      return code;
    }
    let start = 0;
    let count = 0;
    for (const match of text.matchAll(tokenPattern(language))) {
      const token = match[0];
      const end = match.index + token.length;
      let kind;
      if (language === "Diff") {
        if (/^(?:--- |\+\+\+ |@@|diff |index )/.test(token)) kind = "hunk";
        else kind = token.startsWith("+") ? "addition" : "deletion";
      } else if (/^(?:\/\/|\/\*|<!--|--|#)/.test(token)) kind = "comment";
      else if (/^['"\x60]/.test(token)) kind = /^\s*:/.test(text.slice(end, end + 32)) ? "name" : "string";
      else if (/^\d/.test(token)) kind = "number";
      else if (token[0] === "<" || keywords.has(token.toLowerCase())) kind = "keyword";
      else if (token[0] === "$" || /^\s*[:(=]/.test(text.slice(end, end + 32))) kind = "name";
      if (!kind) continue;
      if (match.index > start) code.append(document.createTextNode(text.slice(start, match.index)));
      code.append(element("span", token, "syntax-" + kind));
      start = end;
      if (++count >= 4000) break;
    }
    if (start < text.length) code.append(document.createTextNode(text.slice(start)));
    return code;
  }

  async function copyText(text, trigger) {
    if (navigator.clipboard?.writeText && document.featurePolicy?.allowsFeature("clipboard-write") !== false) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch { /* Cross-origin frames may require selection-based copying. */ }
    }
    const selection = element("textarea", undefined, "visually-hidden");
    selection.readOnly = true;
    selection.value = text;
    // Controls outside the active modal are inert and cannot receive focus.
    (trigger.closest("dialog[open]") || document.body).append(selection);
    try {
      selection.focus({ preventScroll: true });
      selection.select();
      selection.setSelectionRange(0, text.length);
      return document.execCommand("copy");
    } catch { return false; }
    finally {
      selection.remove();
      trigger.focus({ preventScroll: true });
    }
  }

  function codeAction(name, label) {
    const control = button();
    control.className = "code-action";
    control.title = label;
    control.setAttribute("aria-label", label);
    const ns = "http://www.w3.org/2000/svg";
    const icon = document.createElementNS(ns, "svg");
    icon.setAttribute("class", "icon");
    icon.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(ns, "use");
    use.setAttribute("href", "#icon-" + name);
    icon.append(use);
    control.append(icon);
    return control;
  }

  function codeBlock(value, hint = "", viewer = null) {
    const text = String(value ?? "");
    const extension = String(hint).toLowerCase().split(/[./\\]/).pop();
    const language = languageNames.get(extension) || (/^[a-z][a-z0-9+#-]{0,18}$/.test(extension) ? extension : "Code");
    const pre = element("pre", undefined, "code-source");
    pre.tabIndex = 0;
    pre.setAttribute("aria-label", language);
    // Number short snippets without including the gutter in selections or copies.
    if (language !== "Diff" && text.length < 64000 && text.includes("\n")) {
      const lines = text.split("\n", 401).length;
      if (lines <= 400) pre.setAttribute("data-lines", Array.from({ length: lines }, (_, i) => i + 1).join("\n"));
    }
    pre.append(highlightedCode(text, language));
    if (!document.createElementNS) return pre;
    const block = element("div", undefined, "code-block");
    const actions = element("div", undefined, "code-toolbar");
    const note = element("span", "", "code-feedback");
    note.setAttribute("role", "status");
    const copy = codeAction("copy", "Copy code");
    const expand = viewer ? codeAction("close", "Close code viewer") : codeAction("expand", "Expand code");
    let reset;
    copy.addEventListener("click", async () => {
      const copied = await copyText(text, copy);
      if (!copy.isConnected) return;
      clearTimeout(reset);
      note.textContent = copied ? "Copied" : "Select text to copy";
      copy.classList.toggle("is-copied", copied);
      copy.querySelector("use").setAttribute("href", copied ? "#icon-check" : "#icon-copy");
      reset = setTimeout(() => {
        note.textContent = "";
        copy.classList.remove("is-copied");
        copy.querySelector("use").setAttribute("href", "#icon-copy");
      }, copied ? 1600 : 4000);
    });
    if (viewer) {
      expand.autofocus = true;
      expand.addEventListener("click", () => viewer.close());
    } else {
      expand.setAttribute("aria-haspopup", "dialog");
      expand.addEventListener("click", () => {
        const dialog = element("dialog", undefined, "code-viewer");
        dialog.setAttribute("aria-label", language + " viewer");
        dialog.append(codeBlock(text, hint, dialog));
        document.body.append(dialog);
        const preview = dialog.querySelector("pre");
        const hide = () => dialog.close();
        window.addEventListener("pagehide", hide, { once: true });
        dialog.addEventListener("close", () => {
          window.removeEventListener("pagehide", hide);
          pre.scrollTop = preview.scrollTop;
          pre.scrollLeft = preview.scrollLeft;
          dialog.remove();
          if (expand.isConnected) expand.focus({ preventScroll: true });
        }, { once: true });
        dialog.showModal();
        preview.scrollTop = pre.scrollTop;
        preview.scrollLeft = pre.scrollLeft;
      });
    }
    actions.append(element("span", language, "code-language"), note, copy, expand);
    block.append(actions, pre);
    return block;
  }

  function markdown(container, text) {
    const fragment = document.createDocumentFragment();
    const lines = String(text ?? "")
      .replace(/\r\n?/g, "\n")
      .split("\n");
    let paragraph = [],
      list,
      fence,
      language,
      code = [];
    function flush() {
      if (paragraph.length) {
        const p = element("p");
        inline(p, paragraph.join("\n"));
        fragment.append(p);
        paragraph = [];
      }
    }
    function flushCode() {
      fragment.append(codeBlock(code.join("\n"), language));
      code = [];
    }
    for (let index = 0; index < lines.length; index++) {
      const line = lines[index];
      const marker = /^\s*(`{3,}|~{3,})/.exec(line);
      if (fence) {
        if (
          marker &&
          marker[1][0] === fence[0] &&
          marker[1].length >= fence.length &&
          !line.slice(marker[0].length).trim()
        ) {
          flushCode();
          fence = undefined;
        } else code.push(line);
        continue;
      }
      if (marker) {
        flush();
        list = undefined;
        fence = marker[1];
        language = line.slice(marker[0].length).trim().split(/\s+/, 1)[0];
        continue;
      }
      if (!line.trim()) {
        flush();
        list = undefined;
        continue;
      }
      if (/^\s*(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})$/.test(line)) {
        flush();
        list = undefined;
        fragment.append(element("hr"));
        continue;
      }
      if (line.includes("|") && lines[index + 1]?.includes("|")) {
        const table = replyTable(lines, index);
        if (table) {
          flush();
          list = undefined;
          fragment.append(table.wrapper);
          index = table.last;
          continue;
        }
      }
      const heading = /^(#{1,6})\s+(.+)$/.exec(line);
      const item = /^\s*(?:([-*+])|(\d+)\.)\s+(.+)$/.exec(line);
      if (heading) {
        flush();
        list = undefined;
        const h = element("h" + heading[1].length);
        inline(h, heading[2]);
        fragment.append(h);
      } else if (item) {
        flush();
        const kind = item[1] ? "UL" : "OL";
        if (list?.tagName !== kind) {
          list = element(kind.toLowerCase());
          if (kind === "OL") list.start = Number(item[2]);
          fragment.append(list);
        }
        const li = element("li");
        inline(li, item[3]);
        list.append(li);
      } else {
        list = undefined;
        paragraph.push(line);
      }
    }
    flush();
    if (fence) flushCode();
    container.replaceChildren(fragment);
  }

  function button(text) {
    const node = element("button", text);
    node.type = "button";
    return node;
  }

  async function run(card, error, task, restore = () => {}) {
    if (card.dataset.pending) return;
    card.dataset.pending = "true";
    error.textContent = "";
    const controls = [...card.querySelectorAll("button,input,select,textarea")];
    controls.forEach((control) => {
      control.disabled = true;
    });
    try {
      await task();
      card.remove();
    } catch (failure) {
      error.textContent =
        failure?.message || "The response could not be sent. Please try again.";
      controls.forEach((control) => {
        control.disabled = false;
      });
      restore();
    } finally {
      delete card.dataset.pending;
    }
  }

  function permissionCard(request, handlers) {
    const card = element("section", undefined, "approval-card");
    card.append(
      element("h3", "Permission requested"),
      element("p", request.action),
    );
    if (request.message) card.append(element("p", request.message));
    if (request.resources?.length)
      card.append(element("pre", request.resources.join("\n")));
    const actions = element("div", undefined, "approval-actions");
    const error = element("p", "", "approval-error");
    error.setAttribute("role", "alert");
    for (const [label, decision] of [
      ["Allow once", "once"],
      ["Reject", "reject"],
    ]) {
      const control = button(label);
      control.addEventListener("click", () =>
        run(card, error, () => handlers.permission(request, decision)),
      );
      actions.append(control);
    }
    card.append(actions, error);
    return card;
  }

  let fieldNumber = 0;
  function question(field) {
    const group = element("div", undefined, "question-field");
    const id = "mobile-question-" + ++fieldNumber;
    const label = element("label", field.title || field.key);
    label.htmlFor = id;
    group.append(label);
    if (field.description)
      group.append(element("p", field.description, "question-help"));
    let input, read;
    if (field.type === "multiselect") {
      const options = element("fieldset", undefined, "question-options");
      options.id = id;
      options.append(element("legend", field.title || field.key));
      label.remove();
      const checks = (field.options || []).map((option) => {
        const choice = element("label");
        const check = element("input");
        check.type = "checkbox";
        check.value = option.value;
        check.checked = field.default?.includes(option.value) || false;
        choice.append(check, document.createTextNode(option.label));
        if (option.description)
          choice.append(element("small", option.description));
        options.append(choice);
        return check;
      });
      group.append(options);
      let custom;
      if (field.custom) {
        custom = element("textarea");
        custom.placeholder = "Additional answers, one per line";
        custom.setAttribute(
          "aria-label",
          (field.title || field.key) + ", additional answers",
        );
        custom.value = (field.default || [])
          .filter((value) => !checks.some((check) => check.value === value))
          .join("\n");
        group.append(custom);
      }
      read = () => [
        ...new Set([
          ...checks
            .filter((check) => check.checked)
            .map((check) => check.value),
          ...(custom?.value
            .split("\n")
            .map((value) => value.trim())
            .filter(Boolean) || []),
        ]),
      ];
    } else if (field.type === "external") {
      label.remove();
      group.append(safeLink(field.title || "Open requested page", field.url));
      read = () => undefined;
    } else {
      const choices =
        field.type === "boolean"
          ? [
              { value: "true", label: "Yes" },
              { value: "false", label: "No" },
            ]
          : field.options;
      if (choices?.length && !field.custom) {
        input = element("select");
        input.append(new Option("Choose an answer", ""));
        choices.forEach((option) =>
          input.append(new Option(option.label, option.value)),
        );
      } else {
        input = element("input");
        const types = { number: "number", integer: "number", string: "text" };
        input.type = types[field.type] || "text";
        if (field.type === "string") {
          input.type =
            {
              email: "email",
              uri: "url",
              date: "date",
              "date-time": "datetime-local",
            }[field.format] || "text";
          for (const key of [
            "minLength",
            "maxLength",
            "pattern",
            "placeholder",
          ])
            if (field[key] !== undefined) input[key] = field[key];
        }
        if (input.type === "number") {
          input.step = field.type === "integer" ? "1" : "any";
          if (Number.isFinite(field.minimum)) input.min = field.minimum;
          if (Number.isFinite(field.maximum)) input.max = field.maximum;
        }
        if (choices?.length) {
          const suggestions = element("datalist");
          suggestions.id = id + "-options";
          choices.forEach((option) =>
            suggestions.append(new Option(option.label, option.value)),
          );
          input.setAttribute("list", suggestions.id);
          group.append(suggestions);
        }
      }
      input.id = id;
      input.required = Boolean(field.required);
      if (field.default !== undefined) input.value = String(field.default);
      group.append(input);
      read = () => {
        if (input.value === "") return undefined;
        if (field.type === "boolean") return input.value === "true";
        if (["number", "integer"].includes(field.type))
          return Number(input.value);
        if (field.format === "date-time")
          return new Date(input.value).toISOString();
        return input.value;
      };
    }
    return { field, group, read: field.hidden ? () => field.default : read };
  }

  function formCard(request, handlers) {
    const card = element("form", undefined, "approval-card");
    card.append(element("h3", request.title || "Answer a question"));
    const questions = request.fields.map(question);
    questions.forEach((item) => card.append(item.group));
    const error = element("p", "", "approval-error");
    error.setAttribute("role", "alert");
    function values() {
      return Object.fromEntries(
        questions.map((item) => [item.field.key, item.read()]),
      );
    }
    function enabled(field, answers) {
      return (field.when || []).every((condition) =>
        condition.op === "eq"
          ? answers[condition.key] === condition.value
          : answers[condition.key] !== condition.value,
      );
    }
    function visibility() {
      const answers = values();
      questions.forEach(({ field, group }) => {
        group.hidden = Boolean(field.hidden) || !enabled(field, answers);
        group.querySelectorAll("input,select,textarea").forEach((control) => {
          control.disabled = group.hidden;
        });
      });
    }
    card.addEventListener("input", visibility);
    card.addEventListener("change", visibility);
    const actions = element("div", undefined, "approval-actions");
    const submit = button("Send answers");
    submit.type = "submit";
    const cancel = button("Cancel");
    cancel.addEventListener("click", () =>
      run(card, error, () => handlers.cancelForm(request), visibility),
    );
    actions.append(submit, cancel);
    card.append(actions, error);
    card.addEventListener("submit", (event) => {
      event.preventDefault();
      const answers = values(),
        answer = {};
      for (const { field } of questions) {
        if (!enabled(field, answers)) continue;
        const value = answers[field.key];
        if (
          field.type === "multiselect" &&
          ((field.required && !value.length) ||
            value.length < (field.minItems || 0) ||
            value.length > (field.maxItems ?? Infinity))
        ) {
          error.textContent =
            "Check the number of answers for " +
            (field.title || field.key) +
            ".";
          return;
        }
        if (value !== undefined) answer[field.key] = value;
      }
      run(card, error, () => handlers.form(request, answer), visibility);
    });
    visibility();
    return card;
  }

  function approvals(container, { permissions = [], forms = [] }, handlers) {
    container.replaceChildren(
      ...permissions.map((request) => permissionCard(request, handlers)),
      ...forms.map((request) => formCard(request, handlers)),
    );
  }

  window.MobileRender = Object.freeze({ markdown, approvals, codeBlock, copyText });
})();
