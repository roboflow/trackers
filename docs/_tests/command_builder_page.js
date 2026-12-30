// Runs the command builder in node, for test_command_builder.py.
//
// It gives the two widget scripts only the parts of a browser page they use, applies the user actions read as JSON
// from stdin, and prints what the page shows. Usage: node command_builder_page.js <docs/javascripts>
const fs = require("fs");
const path = require("path");
const vm = require("vm");
const { pathToFileURL } = require("url");

class PageElement {
  constructor(tagName) {
    Object.assign(this, { tagName, parent: null, children: [], listeners: {}, className: "", hidden: false });
    this.style = { setProperty() {} };
    // Like in a browser, data attributes hold text.
    this.dataset = new Proxy({}, { set: (data, key, value) => Reflect.set(data, key, String(value)) });
  }

  get classList() {
    const names = () => new Set(this.className.split(/\s+/).filter(Boolean));
    const toggle = (name, isOn) => {
      const next = names();
      if (isOn) next.add(name);
      else next.delete(name);
      this.className = [...next].join(" ");
    };
    return { add: (name) => toggle(name, true), contains: (name) => names().has(name), toggle };
  }

  setAttribute() {}

  addEventListener(type, listener) {
    this.listeners[type] = listener;
  }

  appendChild(child) {
    child.parent = this;
    this.children.push(child);
  }

  // Supports what the scripts use: tag, .class, #id and [attribute] or [attribute="value"], without spaces.
  matches(selector) {
    const parts = selector.match(/\[[^\]]+\]|[.#]?[\w-]+/g);
    return parts.every((part) => {
      if (part[0] === ".") return this.classList.contains(part.slice(1));
      if (part[0] === "#") return this.id === part.slice(1);
      if (part[0] !== "[") return this.tagName === part;
      const [, name, value] = part.match(/^\[([\w-]+)(?:="(.*)")?\]$/);
      const key = name.replace(/^data-/, "").replace(/-(\w)/g, (_, letter) => letter.toUpperCase());
      const actual = name.startsWith("data-") ? this.dataset[key] : this[name];
      return value === undefined ? actual !== undefined : actual === value;
    });
  }

  closest(selector) {
    return this.matches(selector) ? this : this.parent && this.parent.closest(selector);
  }

  querySelectorAll(selector) {
    return this.children.flatMap((child) => [
      ...(child.matches(selector) ? [child] : []),
      ...child.querySelectorAll(selector),
    ]);
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] || null;
  }
}

const scripts = path.resolve(process.argv[2]);
const root = new PageElement("div");
const pageListeners = {};

globalThis.window = { addEventListener() {}, setTimeout() {} };
globalThis.document = {
  currentScript: { src: pathToFileURL(path.join(scripts, "command_builder.js")).href },
  addEventListener: (type, listener) => (pageListeners[type] = listener),
  createElement: (tagName) => new PageElement(tagName),
  getElementById: () => root,
  querySelector: () => null,
};
globalThis.fetch = async (url) => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(url, "utf8")) });
// The widget reports a failed start here and then shows a fallback text. A test has to fail instead.
console.error = (message, error) => {
  throw error;
};

function control(selector) {
  const element = root.querySelector(selector);
  for (let parent = element; parent !== root; parent = parent.parent) {
    if (parent.hidden || parent.style.display === "none") throw new Error(`A user cannot reach ${selector}`);
  }
  return element;
}

const actions = {
  pick(group, value) {
    root.listeners.click({ target: control(`.cb-selector[data-group="${group}"][data-value="${value}"]`) });
  },
  toggle(key) {
    const target = control(`input[data-key="${key}"]`);
    target.checked = !target.checked;
    root.listeners.change({ target });
  },
  type(key, text) {
    const target = control(`input[data-key="${key}"]`);
    target.value = text;
    root.listeners.input({ target });
    root.listeners.change({ target });
  },
  step(key, action) {
    // Detail 0 is a click from the keyboard.
    root.listeners.click({ target: control(`.cb-num-btn[data-key="${key}"][data-action="${action}"]`), detail: 0 });
  },
};

(async () => {
  for (const name of ["cli_builder_framework.js", "command_builder.js"]) {
    vm.runInThisContext(fs.readFileSync(path.join(scripts, name), "utf8"), { filename: name });
  }
  await pageListeners.DOMContentLoaded();

  JSON.parse(fs.readFileSync(0, "utf8")).forEach(([action, ...args]) => actions[action](...args));

  const errors = root.querySelector("#cb-errors");
  const isShown = errors.style.display !== "none";
  console.log(
    JSON.stringify({
      command: root.querySelector("#cb-command").textContent,
      errors: isShown ? errors.innerHTML.replace(/<[^>]+>/g, "").split("\n") : [],
      fields: Object.fromEntries(
        root.querySelectorAll("input[data-key]").map((input) => [input.dataset.key, input.value])
      ),
    })
  );
})();
