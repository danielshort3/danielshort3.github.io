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

  function inline(container, text) {
    const tokens =
      /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g;
    let position = 0;
    for (const match of text.matchAll(tokens)) {
      container.append(
        document.createTextNode(text.slice(position, match.index)),
      );
      container.append(
        match[1] !== undefined
          ? element("code", match[1])
          : match[2] !== undefined
            ? element("strong", match[2])
            : safeLink(match[3], match[4]),
      );
      position = match.index + match[0].length;
    }
    container.append(document.createTextNode(text.slice(position)));
  }

  function markdown(container, text) {
    const fragment = document.createDocumentFragment();
    const lines = String(text ?? "")
      .replace(/\r\n?/g, "\n")
      .split("\n");
    let paragraph = [],
      list,
      fence,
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
      const pre = element("pre");
      pre.append(element("code", code.join("\n")));
      fragment.append(pre);
      code = [];
    }
    for (const line of lines) {
      const marker = /^\s*(`{3,}|~{3,})/.exec(line);
      if (fence) {
        if (
          marker &&
          marker[1][0] === fence[0] &&
          marker[1].length >= fence.length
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
        continue;
      }
      if (!line.trim()) {
        flush();
        list = undefined;
        continue;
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

  window.MobileRender = Object.freeze({ markdown, approvals });
})();
