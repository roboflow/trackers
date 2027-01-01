/**
 * Track command widget built on top of the reusable CLI builder framework.
 *
 * Flags, trackers and defaults come from command_builder.json, which
 * docs/_tests/test_command_builder.py compares with the CLI and the constructors.
 */
(function registerCommandBuilder() {
  // Read now: document.currentScript is null inside event handlers.
  const dataUrl = new URL("command_builder.json", document.currentScript.src);

  document.addEventListener("DOMContentLoaded", async function () {
    const root = document.getElementById("command-builder-widget");
    const framework = window.TrackersCLIBuilderFramework;
    if (!root || !framework || !framework.TerminalCommandBuilder) return;

    try {
      const response = await fetch(dataUrl);
      if (!response.ok) throw new Error(`HTTP ${response.status} for ${dataUrl}`);
      createTrackCommandBuilder(root, framework, await response.json()).init();
    } catch (error) {
      console.error("Command builder failed to load:", error);
      root.textContent = "The command builder could not load. Use the CLI reference on this page instead.";
    }
  });
})();

function createTrackCommandBuilder(root, framework, data) {
  const { flags, fields, limits, trackers } = data;
  const defaultSource = "source.mp4";

  const numericFields = {
    confidence: { step: 0.05, min: 0, max: 1, decimals: 2 },
  };
  Object.entries(fields).forEach(([name, field]) => {
    if (field.type === "number") numericFields[name] = field;
  });

  // Tracker fields the user changed. Switching tracker leaves these alone.
  const editedFields = new Set();

  // State. Tracker fields are keyed by their CLI name.
  const initialState = {
    source: "",
    modelType: "detection",
    modelSize: "nano",
    confidence: String(data.detection.confidence),
    device: data.detection.device,
    classes: "",
    tracker: "bytetrack",
    reid: false,
    reid_model: "",
    display: false,
    video: "output.mp4",
    mot_results: "",
    overwrite: false,
    showModelOptions: false,
    showTrackerOptions: false,
  };
  Object.entries(data.show).forEach(([name, isShown]) => {
    initialState[showKey(name)] = isShown;
  });
  // Fields the first tracker lacks start from any tracker that has them;
  // selecting that tracker sets its own default.
  Object.keys(fields).forEach((name) => {
    const owner = [trackers[initialState.tracker], ...Object.values(trackers)].find((defaults) => name in defaults);
    initialState[name] = toFieldValue(name, owner[name]);
  });

  function showKey(name) {
    return `show.${name}`;
  }

  function toFieldValue(name, value) {
    return fields[name].type === "number" ? String(value) : value;
  }

  function isTrackerDefault(state, name) {
    const defaultValue = trackers[state.tracker][name];
    return fields[name].type === "number" ? Number(state[name]) === defaultValue : state[name] === defaultValue;
  }

  // One rule decides both which tracker options are visible and which can
  // reach the command, so the two cannot disagree.
  function isOffered(state, name) {
    if (name === "reid") return data.reid_trackers.includes(state.tracker);
    if (name === "reid_model") return isOffered(state, "reid") && state.reid;
    if (!(name in trackers[state.tracker])) return false;
    return !name.startsWith("cmc_") || state.enable_cmc;
  }

  // The limits of a number field, which a tracker can narrow. A field without
  // "max" takes any larger number, except that a whole number stops at the
  // largest one JavaScript holds exactly. With "above", a typed number can be
  // lower than "min", where the step buttons stop, but not "above" itself.
  function getNumberConfig(state, name) {
    return { max: Infinity, ...numericFields[name], ...limits[state.tracker]?.[name] };
  }

  function isValidNumber(state, name) {
    const { min, max, above, decimals } = getNumberConfig(state, name);
    const number = Number(state[name]);
    const isInRange = (above === undefined ? number >= min : number > above) && number <= max;
    // Above the safe integers, String() can change the number or add an exponent.
    return isInRange && Number.isFinite(number) && (decimals > 0 || Number.isSafeInteger(number));
  }

  function describeRange({ min, max, above }) {
    if (above !== undefined) return `above ${above} and up to ${max}`;
    return max === Infinity ? `of ${min} or more` : `from ${min} to ${max}`;
  }

  // The CLI rejects "3.0" for a whole number, so a valid number is written in
  // its shortest form. Any other text stays as it was typed.
  function toNumberText(state, name) {
    return isValidNumber(state, name) ? String(Number(state[name])) : state[name];
  }

  // Quote text the shell would split or expand. Double quotes also work in
  // Windows shells; single quotes are for text that double quotes would change.
  // The page asks for bash or zsh, because Command Prompt keeps single quotes.
  // A leading "~/" stays outside so that it still means the home directory. Any
  // other "~", and in zsh a leading "=", would expand to something else.
  function shellQuote(text) {
    if (/^(~$|~\/|(?!=))[\w@%+=:,./-]*$/.test(text)) return text;
    const home = text.startsWith("~/") ? "~/" : "";
    const rest = text.slice(home.length);
    if (!/[$`"!]|\\(\\|$)/.test(rest)) return `${home}"${rest}"`;
    return `${home}'${rest.replace(/'/g, "'\\''")}'`;
  }

  // Filter options take a list, so "person, car" becomes "[person,car]".
  function toListLiteral(value) {
    const items = value
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    return `[${items.join(",")}]`;
  }

  function getSource(state) {
    return state.source.trim() || defaultSource;
  }

  // The CLI never writes the video to a path without a file extension: it adds
  // "output.mp4" when the path is a folder and ".mp4" when it is not. A dot at the end counts as
  // an extension, as in Python 3.14.
  function hasFileExtension(path) {
    return /[^.].*\.[^.]*$/.test(path.split(/[\\/]/).filter(Boolean).pop() || "");
  }

  // Generate command from state
  function generateCommand(state) {
    const parts = ["trackers track"];
    // After a space, the CLI would read a value that starts with "-" as a flag.
    const addValue = (flag, text) => parts.push(`${flag}${text.startsWith("-") ? "=" : " "}${shellQuote(text)}`);

    addValue(flags.source, getSource(state));

    const prefix = state.modelType === "segmentation" ? "rfdetr-seg-" : "rfdetr-";
    addValue(flags.model, `${prefix}${state.modelSize}`);

    if (state.showModelOptions) {
      if (state.confidence !== "" && Number(state.confidence) !== data.detection.confidence) {
        addValue(flags.confidence, toNumberText(state, "confidence"));
      }
      if (state.device !== data.detection.device) {
        addValue(flags.device, state.device);
      }
      if (toListLiteral(state.classes) !== "[]") {
        addValue(flags.classes, toListLiteral(state.classes));
      }
    }

    addValue(flags.tracker, state.tracker);

    if (state.showTrackerOptions) {
      Object.keys(fields).forEach((name) => {
        if (isOffered(state, name) && state[name] !== "" && !isTrackerDefault(state, name)) {
          const text = fields[name].type === "number" ? toNumberText(state, name) : String(state[name]);
          addValue(`--tracker.${name}`, text);
        }
      });
      if (isOffered(state, "reid_model")) {
        const model = state.reid_model.trim();
        if (model) addValue(flags.reid_model, model);
        else parts.push(flags.reid);
      }
    }

    if (state.display) parts.push(flags.display);
    Object.entries(data.show).forEach(([name, isShown]) => {
      if (state[showKey(name)] !== isShown) parts.push(`--show.${isShown ? "no_" : ""}${name}`);
    });

    const video = state.video.trim();
    const motResults = state.mot_results.trim();
    if (video) addValue(flags.video, video);
    if (motResults) addValue(flags.mot_results, motResults);
    if (state.overwrite && (video || motResults)) parts.push(flags.overwrite);

    return parts.join(" \\\n    ");
  }

  // Get validation errors. The command still carries the values as shown, so
  // that it never runs with a setting the form does not display.
  function getValidationErrors(state) {
    const errors = [];
    const checkNumber = (name) => {
      if (state[name] !== "" && !isValidNumber(state, name)) {
        const config = getNumberConfig(state, name);
        errors.push(`${name} must be a ${config.decimals > 0 ? "number" : "whole number"} ${describeRange(config)}`);
      }
    };

    if (state.showModelOptions) checkNumber("confidence");
    if (state.showTrackerOptions) {
      Object.keys(fields)
        .filter((name) => fields[name].type === "number" && isOffered(state, name))
        .forEach(checkNumber);
    }
    const video = state.video.trim();
    const motResults = state.mot_results.trim();
    if (video === getSource(state) && hasFileExtension(video)) errors.push("output.video must differ from the source");
    if (motResults === getSource(state)) errors.push("output.mot_results must differ from the source");
    if (video && video === motResults) errors.push("output.video and output.mot_results must be different files");
    if (!state.display && !video && !motResults) {
      errors.push("This command saves and shows nothing. Set an output path or turn on display");
    }

    return errors;
  }

  function updateTrackerOptions(builder) {
    root.querySelectorAll("[data-tracker-option]").forEach((element) => {
      element.hidden = !isOffered(builder.state, element.dataset.trackerOption);
    });
  }

  function applyTrackerDefaults(builder) {
    const { state } = builder;
    Object.entries(trackers[state.tracker]).forEach(([name, defaultValue]) => {
      const value = editedFields.has(name) ? state[name] : toFieldValue(name, defaultValue);
      if (fields[name].type === "number") {
        builder.setNumericField(name, value, defaultValue);
        const { min, max } = getNumberConfig(state, name);
        Object.assign(builder.getNumericInputForKey(name).dataset, { min, max });
      } else if (fields[name].type === "switch") {
        builder.setCheckboxField(name, value, { refresh: false });
      } else {
        state[name] = value;
        builder.updateSelectorGroup(name, value);
      }
    });
  }

  function trackEdit(state, name) {
    if (!(name in fields)) return;
    if (isTrackerDefault(state, name)) editedFields.delete(name);
    else editedFields.add(name);
  }

  const inputSanitizers = {
    classes(value) {
      return value.replace(/[^\w,\s]/g, "");
    },
  };
  // Removing other characters would turn "-1" into 1, so the check reports them.
  Object.keys(numericFields).forEach((name) => {
    inputSanitizers[name] = (value) => value.trim();
  });

  return new framework.TerminalCommandBuilder({
    root,
    defaults: initialState,
    numericFields,
    initialState,
    ids: {
      command: "cb-command",
      errors: "cb-errors",
      overwrite: "cb-overwrite",
    },
    generateCommand,
    getValidationErrors,
    inputSanitizers,
    onInputChange({ key, value, input, isCommit, state, builder }) {
      // An emptied number goes back to its default instead of staying blank.
      if (key in numericFields && isCommit && value === "") {
        builder.setNumericField(key, input.dataset.default, input.dataset.default);
      }
      trackEdit(state, key);

      if (key !== "video" && key !== "mot_results") return;
      const hasOutput = Boolean(state.video.trim() || state.mot_results.trim());
      builder.setElementVisibleById(builder.ids.overwrite, hasOutput);
      if (isCommit && !hasOutput) {
        builder.setCheckboxField("overwrite", false, { refresh: false });
      }
    },
    onCheckboxChange({ key, state, builder }) {
      trackEdit(state, key);
      updateTrackerOptions(builder);
    },
    onSelectorChange({ group, state, builder }) {
      if (group === "tracker") {
        applyTrackerDefaults(builder);
        updateTrackerOptions(builder);
      } else {
        trackEdit(state, group);
      }
    },
    renderBody(code, api) {
      const {
        ids,
        state,
        numericFields: numberConfig,
        createHeader,
        createSelector,
        createCheckbox,
        createTextInputRow,
        createNumericInputRow,
        createSelectorRow,
      } = api;

      function createSelectorGrid(label, className) {
        const grid = document.createElement("div");
        grid.className = `${className} cb-option-indent`;
        grid.setAttribute("role", "group");
        grid.setAttribute("aria-label", label);
        return grid;
      }

      function createTrackerOption(name) {
        const { type, choices } = fields[name];
        const rowClass = "cb-row--wide-label";
        if (type === "switch") return createCheckbox(name, name, state[name]);
        if (type === "choice") return createSelectorRow(name, choices, name, state[name], rowClass);
        return createNumericInputRow(name, name, state[name], getNumberConfig(state, name), rowClass);
      }

      // MODEL Section
      code.appendChild(createHeader("Model"));

      const modelTypeGrid = createSelectorGrid("model type", "cb-model-type-grid");

      const detectionSelector = createSelector(
        "detection",
        "detection",
        "modelType",
        state.modelType === "detection"
      );
      detectionSelector.style.gridColumn = "1";
      detectionSelector.classList.add("cb-selector--nudge-left");

      const segmentationSelector = createSelector(
        "segmentation",
        "segmentation",
        "modelType",
        state.modelType === "segmentation"
      );
      segmentationSelector.style.gridColumn = "3";

      modelTypeGrid.appendChild(detectionSelector);
      modelTypeGrid.appendChild(segmentationSelector);
      code.appendChild(modelTypeGrid);

      const modelSizeGrid = createSelectorGrid("model size", "cb-model-size-grid cb-model-size-grid--before-toggle");
      ["nano", "small", "medium", "large"].forEach((size) => {
        modelSizeGrid.appendChild(
          createSelector(size, size, "modelSize", state.modelSize === size)
        );
      });
      code.appendChild(modelSizeGrid);

      // Model Options
      const modelOptionsToggle = createCheckbox(
        "model options",
        "showModelOptions",
        state.showModelOptions
      );
      modelOptionsToggle.classList.add("cb-option-indent", "cb-option-toggle");
      code.appendChild(modelOptionsToggle);

      const modelOptionsContent = document.createElement("div");
      modelOptionsContent.className = "cb-options cb-option-indent";
      modelOptionsContent.dataset.collapsibleFor = "showModelOptions";
      modelOptionsContent.style.display = state.showModelOptions ? "block" : "none";
      modelOptionsContent.appendChild(
        createNumericInputRow(
          "confidence",
          "confidence",
          state.confidence,
          numberConfig.confidence,
          "cb-row--anchor-3"
        )
      );
      modelOptionsContent.appendChild(
        createSelectorRow(
          "device",
          ["auto", "cpu", "cuda", "mps"],
          "device",
          state.device,
          "cb-row--anchor-3"
        )
      );
      modelOptionsContent.appendChild(
        createTextInputRow("classes", "optional, e.g. person, car", "classes", state.classes, "cb-row--anchor-3")
      );
      code.appendChild(modelOptionsContent);

      // TRACKER Section
      code.appendChild(createHeader("Tracker"));

      const trackerSelectors = createSelectorGrid("tracker", "cb-tracker-type-grid cb-selectors-row--before-toggle");
      Object.keys(trackers).forEach((name) => {
        trackerSelectors.appendChild(createSelector(name, name, "tracker", state.tracker === name));
      });
      code.appendChild(trackerSelectors);

      // Tracker Options
      const trackerOptionsToggle = createCheckbox(
        "tracker options",
        "showTrackerOptions",
        state.showTrackerOptions
      );
      trackerOptionsToggle.classList.add("cb-option-indent", "cb-option-toggle");
      code.appendChild(trackerOptionsToggle);

      const trackerOptionsContent = document.createElement("div");
      trackerOptionsContent.className = "cb-options cb-option-indent";
      trackerOptionsContent.dataset.collapsibleFor = "showTrackerOptions";
      trackerOptionsContent.style.display = state.showTrackerOptions ? "block" : "none";

      const trackerOptions = Object.keys(fields).map((name) => [name, createTrackerOption(name)]);
      trackerOptions.push(
        ["reid", createCheckbox("reid", "reid", state.reid)],
        [
          "reid_model",
          createTextInputRow(
            "reid.model",
            "fastreid_mot17_sbs50",
            "reid_model",
            state.reid_model,
            "cb-row--wide-label"
          ),
        ]
      );
      trackerOptions.forEach(([name, element]) => {
        element.dataset.trackerOption = name;
        element.hidden = !isOffered(state, name);
        trackerOptionsContent.appendChild(element);
      });
      code.appendChild(trackerOptionsContent);

      // VISUALIZATION Section
      code.appendChild(createHeader("Visualization"));

      const vizCheckboxes = document.createElement("div");
      vizCheckboxes.className = "cb-checkboxes cb-option-indent";
      vizCheckboxes.setAttribute("role", "group");
      vizCheckboxes.setAttribute("aria-label", "visualization");
      vizCheckboxes.appendChild(createCheckbox("display", "display", state.display));
      Object.keys(data.show).forEach((name) => {
        vizCheckboxes.appendChild(createCheckbox(name, showKey(name), state[showKey(name)]));
      });
      code.appendChild(vizCheckboxes);

      // SOURCE Section
      code.appendChild(createHeader("Source"));
      code.appendChild(
        createTextInputRow(
          "source",
          defaultSource,
          "source",
          state.source,
          "cb-option-indent cb-row--anchor-3"
        )
      );

      // OUTPUT Section
      code.appendChild(createHeader("Output"));
      code.appendChild(
        createTextInputRow(
          "output.video",
          "optional, e.g. output.mp4",
          "video",
          state.video,
          "cb-option-indent cb-row--anchor-3"
        )
      );
      code.appendChild(
        createTextInputRow(
          "output.mot_results",
          "optional, e.g. results.txt",
          "mot_results",
          state.mot_results,
          "cb-option-indent cb-row--anchor-3"
        )
      );

      const overwriteWrapper = document.createElement("div");
      overwriteWrapper.id = ids.overwrite;
      overwriteWrapper.className = "cb-option-indent";
      overwriteWrapper.appendChild(createCheckbox("overwrite", "overwrite", state.overwrite));
      code.appendChild(overwriteWrapper);
    },
  });
}
