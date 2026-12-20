import React, { useCallback, useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";

const core = require("./core");

type InputMode = "single" | "list" | "csvColumn";
type CombinationMode = "cartesian" | "zip" | "templateRows" | "groups";
type SpacesMode = "underscore" | "dash" | "none";

type FieldInputState = {
  mode: InputMode;
  single: string;
  list: string;
  csvColumnIndex: number | null;
};

type NormalizationState = {
  lowercase: boolean;
  spaces: SpacesMode;
  stripSpecial: boolean;
  slugify: boolean;
};

type CustomParamState = {
  id: string;
  key: string;
  value: FieldInputState;
};

type RelationshipGroupState = {
  id: string;
  name: string;
  keys: string[];
};

type AppConfigState = {
  mode: CombinationMode;
  overrideExisting: boolean;
  normalization: NormalizationState;
  excludeRulesText: string;
  csvText: string;
  previewLimit: number;
  maxRows: number;
  relationshipGroups: RelationshipGroupState[];
  baseUrl: FieldInputState;
  utm: {
    source: FieldInputState;
    medium: FieldInputState;
    campaign: FieldInputState;
    content: FieldInputState;
    term: FieldInputState;
  };
  customParams: CustomParamState[];
};

type CampaignBuilderMode = "cartesian" | "zip";

type CampaignBuilderState = {
  template: string;
  mode: CampaignBuilderMode;
  tokens: Record<string, FieldInputState>;
  generated: string[];
  lastError: string | null;
};

type CsvColumnOption = { index: number; label: string };

type WorkerResponse =
  | { type: "start"; requestId: string; estimatedTotal: number; paramKeys: string[]; warnings: string[] }
  | { type: "chunk"; requestId: string; rows: any[]; generatedCount: number }
  | { type: "done"; requestId: string; generatedCount: number; limited: boolean }
  | { type: "error"; requestId: string; errors: string[]; warnings: string[] };

const STORAGE_PRESETS_KEY = "utm-batch-builder.presets.v1";
const STORAGE_LAST_KEY = "utm-batch-builder.last.v1";

const TOOLS_TOOL_ID = "utm-batch-builder";
const TOOLS_MAX_SAVED_CSV_CHARS = 80_000;
const TOOLS_MAX_SAVED_OUTPUT_ROWS = 60;
const TOOLS_MAX_OUTPUT_PREVIEW_CHARS = 40_000;
const UTM_MAX_CSV_BYTES = 5 * 1024 * 1024;
const UTM_MAX_GENERATED_ROWS = 50_000;
const countLabel = (count: number, noun: string) => `${count.toLocaleString("en-US")} ${noun}${count === 1 ? "" : "s"}`;

const dispatchToolRunEvent = (eventName: "tools:run-start" | "tools:run-complete" | "tools:run-error" | "tools:run-cancel", detail: Record<string, unknown> = {}) => {
  try {
    document.dispatchEvent(new CustomEvent(eventName, {
      detail: { toolId: TOOLS_TOOL_ID, ...detail },
    }));
  } catch {}
};

const generatedCountBucket = (count: number) => {
  const value = Math.max(0, Number(count) || 0);
  if (value === 0) return "no_results";
  if (value <= 10) return "1-10";
  if (value <= 100) return "11-100";
  if (value <= 1000) return "101-1000";
  return "1001-plus";
};

const clampText = (value: unknown, maxChars: number) => {
  const text = String(value ?? "");
  if (text.length <= maxChars) return { text, truncated: false, total: text.length };
  return { text: text.slice(0, maxChars), truncated: true, total: text.length };
};

const summarizeFieldInput = (field: FieldInputState, csvColumns: CsvColumnOption[]) => {
  const mode = field?.mode || "single";
  if (mode === "csvColumn") {
    const idx = typeof field.csvColumnIndex === "number" ? field.csvColumnIndex : null;
    const col = idx === null ? null : csvColumns.find((c) => c.index === idx);
    return col ? `CSV: ${col.label}` : "CSV column";
  }
  if (mode === "list") {
    const lines = String(field.list || "")
      .split(/\r?\n/)
      .map((s) => String(s || "").trim())
      .filter(Boolean);
    if (!lines.length) return "List (empty)";
    const first = lines[0];
    const suffix = lines.length > 1 ? ` (+${lines.length - 1} more)` : "";
    return `List: ${first}${suffix}`;
  }
  const single = String(field.single || "").trim();
  return single || "(blank)";
};

const mergeFieldInput = (raw: any, fallback: FieldInputState) => {
  if (!raw || typeof raw !== "object") return fallback;
  return {
    ...fallback,
    ...raw,
    mode: (raw.mode as InputMode) || fallback.mode,
    single: typeof raw.single === "string" ? raw.single : fallback.single,
    list: typeof raw.list === "string" ? raw.list : fallback.list,
    csvColumnIndex: typeof raw.csvColumnIndex === "number" || raw.csvColumnIndex === null ? raw.csvColumnIndex : fallback.csvColumnIndex,
  };
};

const mergeConfig = (raw: any): AppConfigState => {
  const base = defaultConfig();
  if (!raw || typeof raw !== "object") return base;
  const normalization = raw.normalization && typeof raw.normalization === "object" ? raw.normalization : {};
  const utm = raw.utm && typeof raw.utm === "object" ? raw.utm : {};
  const customParams = Array.isArray(raw.customParams) ? raw.customParams : [];
  const relationshipGroups = Array.isArray(raw.relationshipGroups) ? raw.relationshipGroups : [];

  return {
    ...base,
    ...raw,
    normalization: { ...base.normalization, ...normalization },
    excludeRulesText: typeof raw.excludeRulesText === "string" ? raw.excludeRulesText : base.excludeRulesText,
    csvText: typeof raw.csvText === "string" ? raw.csvText : base.csvText,
    baseUrl: mergeFieldInput(raw.baseUrl, base.baseUrl),
    utm: {
      source: mergeFieldInput(utm.source, base.utm.source),
      medium: mergeFieldInput(utm.medium, base.utm.medium),
      campaign: mergeFieldInput(utm.campaign, base.utm.campaign),
      content: mergeFieldInput(utm.content, base.utm.content),
      term: mergeFieldInput(utm.term, base.utm.term),
    },
    customParams: customParams.map((p: any) => ({
      id: String(p?.id || makeId()),
      key: typeof p?.key === "string" ? p.key : "",
      value: mergeFieldInput(p?.value, makeField()),
    })),
    relationshipGroups: relationshipGroups.map((g: any) => ({
      id: String(g?.id || makeId()),
      name: typeof g?.name === "string" ? g.name : "",
      keys: Array.isArray(g?.keys) ? g.keys.map((k: any) => String(k || "")).filter(Boolean) : [],
    })),
  };
};

const mergeCampaignBuilder = (raw: any): CampaignBuilderState => {
  const base = defaultCampaignBuilder();
  if (!raw || typeof raw !== "object") return base;
  const tokens = raw.tokens && typeof raw.tokens === "object" ? raw.tokens : {};
  return {
    ...base,
    ...raw,
    template: typeof raw.template === "string" ? raw.template : base.template,
    mode: raw.mode === "zip" ? "zip" : "cartesian",
    tokens,
    generated: Array.isArray(raw.generated) ? raw.generated.map((t: any) => String(t ?? "")) : base.generated,
    lastError: raw.lastError ? String(raw.lastError) : null,
  };
};

const makeId = () => {
  const c = (globalThis as any).crypto;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  return `${Math.random().toString(16).slice(2)}${Date.now().toString(16)}`;
};

const makeField = (overrides: Partial<FieldInputState> = {}): FieldInputState => ({
  mode: "single",
  single: "",
  list: "",
  csvColumnIndex: null,
  ...overrides,
});

const defaultConfig = (): AppConfigState => ({
  mode: "cartesian",
  overrideExisting: true,
  normalization: {
    lowercase: true,
    spaces: "underscore",
    stripSpecial: false,
    slugify: false,
  },
  excludeRulesText: "",
  csvText: "",
  previewLimit: 10,
  maxRows: 50000,
  relationshipGroups: [],
  baseUrl: makeField({
    mode: "list",
    single: "",
    list: "",
  }),
  utm: {
    source: makeField({ mode: "list" }),
    medium: makeField({ mode: "single", single: "cpc" }),
    campaign: makeField({ mode: "single" }),
    content: makeField({ mode: "single" }),
    term: makeField({ mode: "single" }),
  },
  customParams: [],
});

const defaultCampaignBuilder = (): CampaignBuilderState => ({
  template: "{initiative}_{market}_{channel}_{objective}_{flight}_{creative}",
  mode: "cartesian",
  tokens: {},
  generated: [],
  lastError: null,
});

const safeJsonParse = (raw: string | null) => {
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch (_) {
    return null;
  }
};

const stripCsvForStorage = (config: AppConfigState) => ({
  ...config,
  csvText: "",
});

const escapeCsvCell = (value: string) => {
  const v = String(value ?? "");
  if (/[",\r\n]/.test(v)) return `"${v.replace(/"/g, "\"\"")}"`;
  return v;
};

const buildCsv = (rows: any[], paramKeys: string[]) => {
  const headers = ["base_url", ...paramKeys, "final_url"];
  const lines = [headers.map(escapeCsvCell).join(",")];
  rows.forEach((row) => {
    const baseUrl = String(row?.baseUrl ?? "");
    const params = row?.params || {};
    const finalUrl = String(row?.finalUrl ?? "");
    const cells = [baseUrl, ...paramKeys.map(k => String(params[k] ?? "")), finalUrl];
    lines.push(cells.map(escapeCsvCell).join(","));
  });
  return lines.join("\n");
};

const downloadTextFile = (filename: string, text: string, mime = "text/plain;charset=utf-8") => {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
};

const copyToClipboard = async (text: string) => {
  const value = String(text ?? "");
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      await navigator.clipboard.writeText(value);
      return true;
    }
  } catch (_) {}

  try {
    const ta = document.createElement("textarea");
    ta.value = value;
    ta.setAttribute("readonly", "true");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    ta.style.top = "0";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    ta.remove();
    return ok;
  } catch (_) {
    return false;
  }
};

const extractTemplateTokens = (template: string) => {
  const tokens: string[] = [];
  const seen = new Set<string>();
  const re = /\{([^}]+)\}/g;
  let m: RegExpExecArray | null;
  while ((m = re.exec(template || "")) !== null) {
    const token = String(m[1] || "").trim();
    if (!token) continue;
    if (seen.has(token)) continue;
    seen.add(token);
    tokens.push(token);
  }
  return tokens;
};

const applyTemplate = (template: string, valuesByToken: Record<string, string>) => {
  return String(template || "").replace(/\{([^}]+)\}/g, (_m, tokenName) => {
    const key = String(tokenName || "").trim();
    return valuesByToken[key] ?? "";
  });
};

const FieldEditor = ({
  label,
  required,
  field,
  onChange,
  csvColumns,
  combinationMode,
  placeholder,
  help,
}: {
  label: string;
  required?: boolean;
  field: FieldInputState;
  onChange: (next: FieldInputState) => void;
  csvColumns: CsvColumnOption[];
  combinationMode: CombinationMode;
  placeholder?: string;
  help?: string;
}) => {
  const hasCsv = csvColumns.length > 0;
  const isTemplateRows = combinationMode === "templateRows";
  const [isDropOver, setIsDropOver] = useState(false);
  const fieldLabelId = `utmtool-field-${useId().replace(/:/g, "")}`;

  const readDroppedCsvColumnIndex = (e: React.DragEvent) => {
    if (!hasCsv) return null;
    const raw = String(e.dataTransfer.getData("application/x-utmtool-csvcol") || "").trim();
    const index = Number(raw);
    if (!Number.isFinite(index)) return null;
    const exists = csvColumns.some((c) => c.index === index);
    if (!exists) return null;
    return index;
  };

  const setMode = (mode: InputMode) => {
    if (mode === "csvColumn" && field.csvColumnIndex === null) {
      onChange({ ...field, mode, csvColumnIndex: csvColumns[0]?.index ?? 0 });
      return;
    }
    onChange({ ...field, mode });
  };

  const modeOptions = [
    { value: "single", label: isTemplateRows ? "None" : "Single" },
    { value: "list", label: "List" },
    { value: "csvColumn", label: "CSV" },
  ];

  return (
    <div
      className={`utmtool-field${isDropOver ? " is-drop-over" : ""}`}
      onDragOver={(e) => {
        if (!hasCsv) return;
        const types = Array.from(e.dataTransfer.types || []);
        if (!types.includes("application/x-utmtool-csvcol")) return;
        e.preventDefault();
        e.dataTransfer.dropEffect = "copy";
        setIsDropOver(true);
      }}
      onDragLeave={() => setIsDropOver(false)}
      onDrop={(e) => {
        const index = readDroppedCsvColumnIndex(e);
        if (index === null) return;
        e.preventDefault();
        setIsDropOver(false);
        onChange({ ...field, mode: "csvColumn", csvColumnIndex: index });
      }}
    >
      <div className="utmtool-field-head">
        <span className="utmtool-label" id={fieldLabelId}>
          {label}
          {required ? <span className="utmtool-required"><span aria-hidden="true">*</span><span className="visually-hidden">Required</span></span> : null}
        </span>
        <div className="utmtool-mode">
          {isTemplateRows ? <span className="utmtool-mode-label">Overrides</span> : null}
          <select
            className="utmtool-select"
            value={field.mode}
            aria-label={`${isTemplateRows ? "Override mode" : "Input mode"} for ${label}`}
            onChange={(e) => setMode(e.target.value as InputMode)}
          >
            {modeOptions.map((opt) => (
              <option
                key={opt.value}
                value={opt.value}
                disabled={opt.value === "csvColumn" && !hasCsv}
              >
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      {isTemplateRows ? (
        <div className="utmtool-template-grid">
          <div className="utmtool-template-default">
            <span className="utmtool-sub-label">Default</span>
            <input
              className="utmtool-input"
              type="text"
              value={field.single}
              placeholder={placeholder}
              aria-label={`${label} default value`}
              onChange={(e) => onChange({ ...field, single: e.target.value })}
            />
          </div>

          {field.mode === "list" ? (
            <div className="utmtool-template-overrides">
              <span className="utmtool-sub-label">Overrides (blank = default)</span>
              <textarea
                className="utmtool-textarea"
                value={field.list}
                rows={4}
                placeholder={"row1\nrow2\n\nrow4"}
                aria-label={`${label} override values`}
                onChange={(e) => onChange({ ...field, list: e.target.value })}
              />
            </div>
          ) : null}

          {field.mode === "csvColumn" ? (
            <div className="utmtool-template-overrides">
              <span className="utmtool-sub-label">Overrides column (blank = default)</span>
              <select
                className="utmtool-select"
                value={field.csvColumnIndex ?? ""}
                aria-label={`CSV override column for ${label}`}
                onChange={(e) =>
                  onChange({ ...field, csvColumnIndex: Number(e.target.value) })
                }
              >
                {csvColumns.map((c) => (
                  <option key={c.index} value={c.index}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
          ) : null}
        </div>
      ) : (
        <div className="utmtool-value">
          {field.mode === "single" ? (
            <input
              className="utmtool-input"
              type="text"
              value={field.single}
              placeholder={placeholder}
              aria-labelledby={fieldLabelId}
              onChange={(e) => onChange({ ...field, single: e.target.value })}
            />
          ) : null}

          {field.mode === "list" ? (
            <textarea
              className="utmtool-textarea"
              value={field.list}
              rows={4}
              placeholder={placeholder || "value1\nvalue2\nvalue3"}
              aria-labelledby={fieldLabelId}
              onChange={(e) => onChange({ ...field, list: e.target.value })}
            />
          ) : null}

          {field.mode === "csvColumn" ? (
            <select
              className="utmtool-select"
              value={field.csvColumnIndex ?? ""}
              aria-label={`CSV column for ${label}`}
              onChange={(e) => onChange({ ...field, csvColumnIndex: Number(e.target.value) })}
            >
              {csvColumns.map((c) => (
                <option key={c.index} value={c.index}>
                  {c.label}
                </option>
              ))}
            </select>
          ) : null}
        </div>
      )}

      {help ? <p className="utmtool-help">{help}</p> : null}
      {(combinationMode === "zip" || combinationMode === "groups") && field.mode === "list" ? (
        <p className="utmtool-help">In row-aligned modes, blank lines keep row alignment.</p>
      ) : null}
    </div>
  );
};

const VirtualizedTable = ({ rows: filtered, paramKeys, query, onCopyRow }: {
  rows: any[];
  paramKeys: string[];
  query: string;
  onCopyRow: (row: any) => void;
}) => {
  const visibleKeys = useMemo(() => paramKeys.filter((key) =>
    ["utm_source", "utm_medium", "utm_campaign"].includes(key)
    || filtered.some((row) => String(row?.params?.[key] || "").length > 0)
  ), [paramKeys, filtered]);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [selectedUrl, setSelectedUrl] = useState("");
  const selectedRow = filtered.find((row) => row.finalUrl === selectedUrl) || filtered[0];
  const rowHeight = 48;
  const headerHeight = 44;
  const height = Math.min(420, Math.max(160, filtered.length * rowHeight + headerHeight + 2));
  const overscan = 8;
  const startIndex = Math.max(0, Math.floor(Math.max(0, scrollTop - headerHeight) / rowHeight) - overscan);
  const visible = filtered.slice(startIndex, startIndex + Math.ceil(height / rowHeight) + overscan * 2);
  const gridTemplate = ["minmax(150px,1.2fr)", ...visibleKeys.map(() => "minmax(110px,1fr)"), "72px"].join(" ");
  const gridMinWidth = 150 + visibleKeys.length * 110 + 72;
  useEffect(() => {
    setScrollTop(0);
    if (containerRef.current) containerRef.current.scrollTop = 0;
  }, [query]);
  const pageLabel = (value: string) => {
    try { const url = new URL(value); return url.pathname + url.search + url.hash || "/"; }
    catch { return value; }
  };
  const label = (key: string) => key.replace(/^utm_/, "").replace(/^./, (char) => char.toUpperCase());
  return (
    <div className="utmtool-results">
      <div className="utmtool-table-scroll" role="table" aria-label="Generated campaign links" aria-rowcount={filtered.length + 1} style={{ height }} onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)} ref={containerRef}>
        <div className="utmtool-table-header" role="row" style={{ gridTemplateColumns: gridTemplate, minWidth: gridMinWidth, height: headerHeight }}>
          <div className="utmtool-th" role="columnheader">Landing page</div>
          {visibleKeys.map((key) => <div key={key} className="utmtool-th" role="columnheader">{label(key)}</div>)}
          <div className="utmtool-th" role="columnheader">Copy</div>
        </div>
        <div className="utmtool-table-body" role="rowgroup" style={{ height: filtered.length * rowHeight, minWidth: gridMinWidth }}>
          <div className="utmtool-table-rows" style={{ transform: "translateY(" + startIndex * rowHeight + "px)" }}>
            {visible.map((row, index) => (
              <div key={String(startIndex + index) + row.finalUrl} role="row" aria-rowindex={startIndex + index + 2} className={"utmtool-tr" + (row === selectedRow ? " is-selected" : "")} style={{ gridTemplateColumns: gridTemplate, height: rowHeight }}>
                <div className="utmtool-td" role="cell"><button type="button" className="utmtool-page-link" title={String(row.baseUrl)} aria-pressed={row === selectedRow} onClick={() => setSelectedUrl(row.finalUrl)}>{pageLabel(String(row.baseUrl || ""))}</button></div>
                {visibleKeys.map((key) => <div key={key} role="cell" className="utmtool-td" title={String(row.params?.[key] || "")}>{String(row.params?.[key] || "")}</div>)}
                <div className="utmtool-td utmtool-actions" role="cell"><button type="button" className="btn-secondary utmtool-copy-btn" aria-label={"Copy link for " + String(row.baseUrl)} onClick={() => onCopyRow(row)}>Copy</button></div>
              </div>
            ))}
          </div>
        </div>
      </div>
      {selectedRow ? <div className="utmtool-selected-link">
        <div className="utmtool-selected-head"><span>Final URL (selected row)</span><button type="button" className="btn-secondary" onClick={() => onCopyRow(selectedRow)}>Copy link</button></div>
        <p>{String(selectedRow.finalUrl || "")}</p>
      </div> : <p className="utmtool-help">No links match your search.</p>}
    </div>
  );
};

const AccordionSection = ({
  title,
  subtitle,
  defaultOpen = true,
  mobileDefaultOpen = false,
  children,
}: {
  title: string;
  subtitle?: string;
  defaultOpen?: boolean;
  mobileDefaultOpen?: boolean;
  children: React.ReactNode;
}) => {
  const [isOpen, setIsOpen] = useState(() => {
    const isCompactViewport = typeof window !== "undefined"
      && window.matchMedia("(max-width: 600px)").matches;
    return isCompactViewport ? mobileDefaultOpen : defaultOpen;
  });

  return (
    <details
      className="utmtool-accordion"
      open={isOpen}
      onToggle={(event) => setIsOpen(event.currentTarget.open)}
    >
      <summary className="utmtool-accordion-summary">
        <div className="utmtool-accordion-text">
          <div className="utmtool-accordion-title">{title}</div>
          {subtitle ? <div className="utmtool-accordion-subtitle">{subtitle}</div> : null}
        </div>
        <span className="utmtool-accordion-chevron" aria-hidden="true"></span>
      </summary>
      <div className="utmtool-accordion-body">{children}</div>
    </details>
  );
};

const MODE_HELP: Record<CombinationMode, { label: string; description: string }> = {
  cartesian: {
    label: "A) Full Cartesian",
    description: "All combinations of every list value across fields.",
  },
  zip: {
    label: "B) Zip by Row",
    description: "Row-aligned lists (line 1 with line 1, etc.).",
  },
  templateRows: {
    label: "C) Template + Rows",
    description: "Defaults + per-row overrides (blank override falls back to default).",
  },
  groups: {
    label: "D) Grouped (Relationships)",
    description: "Zip within groups, Cartesian across groups (drag & drop).",
  },
};

const ModePicker = ({
  value,
  onChange,
}: {
  value: CombinationMode;
  onChange: (next: CombinationMode) => void;
}) => {
  const modes: CombinationMode[] = ["cartesian", "zip", "templateRows", "groups"];
  return (
    <fieldset className="utmtool-mode-picker">
      <legend className="utmtool-mode-legend">Combination mode</legend>
      <div className="utmtool-mode-grid">
        {modes.map((mode) => (
          <label
            key={mode}
            className={`utmtool-mode-card${value === mode ? " is-selected" : ""}`}
          >
            <input
              type="radio"
              name="utmtool-mode"
              value={mode}
              checked={value === mode}
              onChange={() => onChange(mode)}
            />
            <div className="utmtool-mode-title">{MODE_HELP[mode].label}</div>
            <div className="utmtool-mode-desc">{MODE_HELP[mode].description}</div>
          </label>
        ))}
      </div>
    </fieldset>
  );
};

const RelationshipBuilder = ({
  keys,
  keyInputs,
  requiredKeys,
  csvRowCount,
  csvColumns,
  groups,
  onChangeGroups,
  onChangeKeyInput,
  onAddCustomParamKey,
}: {
  keys: string[];
  keyInputs: Record<string, FieldInputState | undefined>;
  requiredKeys: Set<string>;
  csvRowCount: number;
  csvColumns: CsvColumnOption[];
  groups: RelationshipGroupState[];
  onChangeGroups: (next: RelationshipGroupState[]) => void;
  onChangeKeyInput: (key: string, next: FieldInputState) => void;
  onAddCustomParamKey?: (key: string) => string | null;
}) => {
  const availableKeys = useMemo(() => keys.filter(Boolean), [keys]);
  const [selectedKey, setSelectedKey] = useState<string>("base_url");
  const [newCustomKey, setNewCustomKey] = useState("");
  const [newCustomKeyError, setNewCustomKeyError] = useState<string | null>(null);

  const sanitizeGroups = useCallback((next: RelationshipGroupState[]) => {
    const allowed = new Set(availableKeys);
    const seen = new Set<string>();
    return (next || []).map((g) => {
      const deduped: string[] = [];
      (g.keys || []).forEach((k) => {
        const key = String(k || "").trim();
        if (!key) return;
        if (!allowed.has(key)) return;
        if (seen.has(key)) return;
        seen.add(key);
        deduped.push(key);
      });
      return { ...g, keys: deduped };
    });
  }, [availableKeys]);

  const normalizedGroups = useMemo(() => sanitizeGroups(groups || []), [groups, sanitizeGroups]);

  const assigned = useMemo(() => {
    const set = new Set<string>();
    normalizedGroups.forEach((g) => (g.keys || []).forEach((k) => set.add(k)));
    return set;
  }, [normalizedGroups]);

  const independentKeys = useMemo(() => availableKeys.filter((k) => !assigned.has(k)), [availableKeys, assigned]);

  const getKeyLabel = (key: string) => (key === "base_url" ? "Base URL" : key);

  const parseList = (text: string) => core.parseMultilinePreserveEmpty(text || "");

  const getKeyStats = (key: string) => {
    const field = keyInputs[key];
    if (!field) return { length: 0, nonEmpty: 0, missing: requiredKeys.has(key) };
    if (field.mode === "csvColumn") {
      const len = csvRowCount;
      return { length: len, nonEmpty: len, missing: requiredKeys.has(key) && len === 0 };
    }
    if (field.mode === "list") {
      const rows = parseList(field.list);
      const nonEmpty = rows.filter((v: string) => String(v || "").trim() !== "").length;
      const missing = requiredKeys.has(key) && nonEmpty === 0;
      return { length: rows.length, nonEmpty, missing };
    }
    const value = String(field.single || "").trim();
    const missing = requiredKeys.has(key) && !value;
    return { length: 1, nonEmpty: value ? 1 : 0, missing };
  };

  useEffect(() => {
    if (availableKeys.includes(selectedKey)) return;
    setSelectedKey(availableKeys.includes("base_url") ? "base_url" : (availableKeys[0] || ""));
  }, [availableKeys, selectedKey]);

  const moveKeyToGroup = (key: string, groupId: string | null) => {
    const next = normalizedGroups.map((g) => ({ ...g, keys: (g.keys || []).filter((k) => k !== key) }));
    if (groupId) {
      const idx = next.findIndex((g) => g.id === groupId);
      if (idx >= 0) next[idx] = { ...next[idx], keys: (next[idx].keys || []).concat(key) };
    }
    onChangeGroups(sanitizeGroups(next));
  };

  const addGroup = () => {
    const name = `Zip group ${normalizedGroups.length + 1}`;
    onChangeGroups(sanitizeGroups(normalizedGroups.concat({ id: makeId(), name, keys: [] })));
  };

  const removeGroup = (groupId: string) => {
    onChangeGroups(sanitizeGroups(normalizedGroups.filter((g) => g.id !== groupId)));
  };

  const renameGroup = (groupId: string, name: string) => {
    onChangeGroups(sanitizeGroups(normalizedGroups.map((g) => (g.id === groupId ? { ...g, name } : g))));
  };

  const moveGroup = (groupId: string, dir: -1 | 1) => {
    const idx = normalizedGroups.findIndex((g) => g.id === groupId);
    if (idx < 0) return;
    const nextIdx = idx + dir;
    if (nextIdx < 0 || nextIdx >= normalizedGroups.length) return;
    const next = normalizedGroups.slice();
    const temp = next[idx];
    next[idx] = next[nextIdx];
    next[nextIdx] = temp;
    onChangeGroups(sanitizeGroups(next));
  };

  const onDragStartKey = (key: string) => (e: React.DragEvent) => {
    e.dataTransfer.effectAllowed = "move";
    e.dataTransfer.setData("application/x-utmtool-key", key);
    e.dataTransfer.setData("text/plain", key);
  };

  const onDropToIndependent = (e: React.DragEvent) => {
    e.preventDefault();
    const key = String(e.dataTransfer.getData("application/x-utmtool-key") || e.dataTransfer.getData("text/plain") || "").trim();
    if (!key) return;
    moveKeyToGroup(key, null);
  };

  const onDropToGroup = (groupId: string) => (e: React.DragEvent) => {
    e.preventDefault();
    const key = String(e.dataTransfer.getData("application/x-utmtool-key") || e.dataTransfer.getData("text/plain") || "").trim();
    if (!key) return;
    moveKeyToGroup(key, groupId);
  };

  const allowDrop = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const selectedField = selectedKey ? keyInputs[selectedKey] : undefined;
  const selectedStats = selectedKey ? getKeyStats(selectedKey) : null;
  const selectedGroupId = useMemo(() => {
    const group = normalizedGroups.find((g) => (g.keys || []).includes(selectedKey));
    return group ? group.id : "";
  }, [normalizedGroups, selectedKey]);
  const placeholderByKey: Record<string, string> = {
    base_url: "https://example.com/landing",
    utm_source: "google",
    utm_medium: "cpc",
    utm_campaign: "spring_sale",
    utm_content: "creative_a",
    utm_term: "keyword_here",
  };

  const addCustomField = () => {
    if (!onAddCustomParamKey) return;
    const err = onAddCustomParamKey(newCustomKey);
    if (err) {
      setNewCustomKeyError(err);
      return;
    }
    const nextKey = String(newCustomKey || "").trim();
    setNewCustomKey("");
    setNewCustomKeyError(null);
    if (nextKey) setSelectedKey(nextKey);
  };

  return (
    <div className="utmtool-rel">
      <div className="utmtool-rel-layout">
        <div className="utmtool-rel-board">
          <p className="utmtool-help">
            Drag fields into a zip group to lock them together by row. Fields left independent combine via Full Cartesian.
          </p>

          <div className="utmtool-rel-block">
            <h4>Independent fields</h4>
            <div
              className="utmtool-rel-dropzone"
              onDragOver={allowDrop}
              onDrop={onDropToIndependent}
            >
              {independentKeys.length ? (
                <div className="utmtool-pill-row">
                  {independentKeys.map((key) => {
                    const stats = getKeyStats(key);
                    return (
                      <button
                        key={key}
                        type="button"
                        className={`utmtool-pill${stats.missing ? " is-missing" : ""}${selectedKey === key ? " is-selected" : ""}`}
                        draggable
                        onClick={() => setSelectedKey(key)}
                        onDragStart={onDragStartKey(key)}
                        title={stats.missing ? "Missing required values" : "Click to edit"}
                      >
                        <span className="utmtool-pill-text">{getKeyLabel(key)}</span>
                        <span className="utmtool-pill-badge">{stats.length}</span>
                      </button>
                    );
                  })}
                </div>
              ) : (
                <p className="utmtool-help">All fields are currently assigned to zip groups.</p>
              )}
            </div>
          </div>

          <div className="utmtool-rel-block">
            <div className="utmtool-rel-groups-head">
              <h4>Zip groups (row-aligned)</h4>
              <button type="button" className="btn-secondary" onClick={addGroup}>
                Add zip group
              </button>
            </div>

            {normalizedGroups.length ? (
              <div className="utmtool-rel-groups">
                {normalizedGroups.map((group) => {
                  const groupRowCount = (group.keys || []).reduce((acc, key) => {
                    const len = getKeyStats(key).length;
                    return Math.max(acc, len > 1 ? len : 1);
                  }, 1);
                  const hasMismatch = (group.keys || []).some((key) => {
                    const len = getKeyStats(key).length;
                    return len !== 1 && len !== groupRowCount;
                  });
                  return (
                  <div key={group.id} className={`utmtool-rel-group${hasMismatch ? " is-mismatch" : ""}`}>
                    <div className="utmtool-rel-group-head">
                      <input
                        className="utmtool-input"
                        type="text"
                        value={group.name}
                        onChange={(e) => renameGroup(group.id, e.target.value)}
                        aria-label="Group name"
                      />
                      <span
                        className={`utmtool-rel-group-meta${hasMismatch ? " is-mismatch" : ""}`}
                        title={hasMismatch ? "Some fields have mismatched list lengths for this zip group." : "Zip group row count"}
                      >
                        {groupRowCount} rows
                      </span>
                      <div className="utmtool-rel-group-actions">
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => moveGroup(group.id, -1)}
                          disabled={normalizedGroups[0]?.id === group.id}
                        >
                          Up
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => moveGroup(group.id, 1)}
                          disabled={normalizedGroups[normalizedGroups.length - 1]?.id === group.id}
                        >
                          Down
                        </button>
                        <button type="button" className="btn-secondary" onClick={() => removeGroup(group.id)}>
                          Remove
                        </button>
                      </div>
                    </div>

                    <div className="utmtool-rel-group-add">
                      <label className="utmtool-label" htmlFor={`utmtool-rel-add-${group.id}`}>Add field</label>
                      <select
                        id={`utmtool-rel-add-${group.id}`}
                        className="utmtool-select"
                        value=""
                        onChange={(e) => {
                          const key = String(e.target.value || "").trim();
                          if (!key) return;
                          moveKeyToGroup(key, group.id);
                        }}
                      >
                        <option value="">Choose…</option>
                        {independentKeys.map((key) => (
                          <option key={key} value={key}>
                            {getKeyLabel(key)}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div
                      className="utmtool-rel-dropzone"
                      onDragOver={allowDrop}
                      onDrop={onDropToGroup(group.id)}
                    >
                      {group.keys.length ? (
                        <div className="utmtool-pill-row">
                          {group.keys.map((key) => {
                            const stats = getKeyStats(key);
                            return (
                              <button
                                key={key}
                                type="button"
                                className={`utmtool-pill${stats.missing ? " is-missing" : ""}${selectedKey === key ? " is-selected" : ""}`}
                                draggable
                                onClick={() => setSelectedKey(key)}
                                onDragStart={onDragStartKey(key)}
                                title="Click to edit • Drag back to Independent to remove"
                              >
                                <span className="utmtool-pill-text">{getKeyLabel(key)}</span>
                                <span className="utmtool-pill-badge">{stats.length}</span>
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="utmtool-help">Drop fields here to zip them by row.</p>
                      )}
                    </div>

                    <p className="utmtool-help">
                      Tip: fields in a zip group should have matching row counts (or be single values).
                    </p>
                  </div>
                );
                })}
              </div>
            ) : (
              <p className="utmtool-help">No zip groups yet. Add one to define row-level relationships.</p>
            )}
          </div>

          {csvColumns.length === 0 ? (
            <p className="utmtool-help">CSV column mapping is available after you upload a CSV in “Data sources”.</p>
          ) : null}
        </div>

        <div className="utmtool-rel-inspector">
          <div className="utmtool-rel-inspector-head">
            <h4>Field inspector</h4>
            {selectedKey ? (
              <span className={`utmtool-pill-badge${selectedStats?.missing ? " is-missing" : ""}`}>
                {selectedStats?.length ?? 0}
              </span>
            ) : null}
          </div>

          {selectedKey ? (
            <>
              <p className="utmtool-help">
                Selected: <strong>{getKeyLabel(selectedKey)}</strong>
                {requiredKeys.has(selectedKey) ? " (required)" : ""}
              </p>

              {selectedField ? (
                <FieldEditor
                  label={selectedKey === "base_url" ? "Landing page URL(s)" : selectedKey}
                  required={requiredKeys.has(selectedKey)}
                  field={selectedField}
                  onChange={(next) => onChangeKeyInput(selectedKey, next)}
                  csvColumns={csvColumns}
                  combinationMode="groups"
                  placeholder={placeholderByKey[selectedKey] || "value"}
                  help={selectedKey === "base_url" ? "Tip: put Base URL inside a zip group to align it with campaigns row-by-row." : undefined}
                />
              ) : (
                <p className="utmtool-help">This field is not currently available.</p>
              )}

              <div className="utmtool-row">
                <label className="utmtool-label" htmlFor="utmtool-rel-placement">Relationship</label>
                <select
                  id="utmtool-rel-placement"
                  className="utmtool-select"
                  value={selectedGroupId}
                  onChange={(e) => {
                    const id = String(e.target.value || "");
                    moveKeyToGroup(selectedKey, id || null);
                  }}
                >
                  <option value="">Independent (Cartesian)</option>
                  {normalizedGroups.map((g) => (
                    <option key={g.id} value={g.id}>
                      Zip group: {g.name}
                    </option>
                  ))}
                </select>
              </div>

              {onAddCustomParamKey ? (
                <div className="utmtool-rel-add-custom">
                  <h4>Add a custom field</h4>
                  <div className="utmtool-row">
                    <input
                      className="utmtool-input"
                      type="text"
                      value={newCustomKey}
                      placeholder="audience"
                      aria-label="Custom field name"
                      onChange={(e) => setNewCustomKey(e.target.value)}
                    />
                    <button type="button" className="btn-secondary" onClick={addCustomField}>
                      Add
                    </button>
                  </div>
                  {newCustomKeyError ? <p className="utmtool-error">{newCustomKeyError}</p> : null}
                  <p className="utmtool-help">Custom fields appear as draggable chips once added.</p>
                </div>
              ) : null}
            </>
          ) : (
            <p className="utmtool-help">Select a field to edit its values.</p>
          )}
        </div>
      </div>
    </div>
  );
};

const COMBINATION_LABELS: Record<CombinationMode, string> = { cartesian: "All combinations", zip: "Match rows", templateRows: "Template + rows", groups: "Grouped relationships" };

type RunKind = "preview" | "full";
const previewRows = (value: number) => Math.min(200, Math.max(1, Math.floor(value || 10)));

const App = () => {
  const [showPresets, setShowPresets] = useState(false);
  const [config, setConfigState] = useState<AppConfigState>(defaultConfig);
  const [campaignBuilder, setCampaignBuilder] = useState<CampaignBuilderState>(defaultCampaignBuilder);

  const [presetName, setPresetName] = useState("");
  const [presets, setPresets] = useState<any[]>([]);

  const workerRef = useRef<Worker | null>(null);
  const activeRequestId = useRef<string | null>(null);
  const activeRunKind = useRef<RunKind | null>(null);
  const outputRef = useRef<HTMLElement | null>(null);
  const outputHeaderRef = useRef<HTMLDivElement | null>(null);
  const outputTitleRef = useRef<HTMLHeadingElement | null>(null);
  const keyboardTrigger = useRef<HTMLButtonElement | null>(null);
  const errorRef = useRef<HTMLDivElement | null>(null);
  const revealResults = useRef(false);

  const markSessionDirty = useCallback(() => {
    try {
      document.dispatchEvent(new CustomEvent("tools:session-dirty", { detail: { toolId: TOOLS_TOOL_ID } }));
    } catch (_) {}
  }, []);

  const [status, setStatus] = useState<"idle" | "generating" | "done" | "error" | "cancelled">("idle");
  const [runKind, setRunKind] = useState<RunKind | null>(null);
  const [limited, setLimited] = useState(false);
  const [allowLimitedExport, setAllowLimitedExport] = useState(false);
  const [errors, setErrors] = useState<string[]>([]);
  const [warnings, setWarnings] = useState<string[]>([]);
  const [estimatedTotal, setEstimatedTotal] = useState<number>(0);
  const [generatedCount, setGeneratedCount] = useState<number>(0);
  const [paramKeys, setParamKeys] = useState<string[]>([]);
  const [rows, setRows] = useState<any[]>([]);
  const [filterQuery, setFilterQuery] = useState("");
  const [toast, setToast] = useState<string | null>(null);
  const toastTimeoutRef = useRef<number | null>(null);
  const inputRevision = useRef(0);
  const query = filterQuery.trim().toLowerCase();
  const matchingRows = useMemo(() => query ? rows.filter((row) =>
    String(row?.baseUrl || "").toLowerCase().includes(query)
    || String(row?.finalUrl || "").toLowerCase().includes(query)
    || paramKeys.some((key) => String(row?.params?.[key] || "").toLowerCase().includes(query))
  ) : rows, [rows, query, paramKeys]);
  const savedSample = status === "done" && (generatedCount !== rows.length || !runKind);
  const canExport = status === "done" && !savedSample && runKind === "full"
    && (!limited || allowLimitedExport) && matchingRows.length > 0;
  const resultSummary = (() => {
    const count = countLabel(rows.length, "link");
    if (status === "idle") return "Ready to generate";
    if (status === "error") return "Check the issues below";
    if (status === "cancelled") return "Cancelled · Generate again to export.";
    if (status === "generating") return runKind === "preview" ? "Building preview…" : `Generating… ${count}`;
    if (savedSample) return `Saved sample · ${count} available. Generate again to export.`;
    if (runKind === "preview") return limited
      ? `Preview · ${rows.length.toLocaleString("en-US")} of ${estimatedTotal.toLocaleString("en-US")} estimated links`
      : `Preview · ${count}`;
    if (limited) return `Row limit reached · First ${count} only`;
    return `Complete · ${count}`;
  })();

  const showErrors = useCallback((messages: string[]) => {
    revealResults.current = true;
    setErrors(messages);
    setStatus("error");
  }, []);

  useLayoutEffect(() => {
    if (!revealResults.current || (status !== "done" && status !== "error")) return;
    revealResults.current = false;
    // A disabled trigger can lose focus. Leave any new focus chosen during generation alone.
    const trigger = keyboardTrigger.current;
    keyboardTrigger.current = null;
    if (status === "done" && trigger) {
      if (document.activeElement !== trigger && document.activeElement !== document.body) return;
      outputTitleRef.current?.focus({ preventScroll: true });
    }
    if (status === "error") {
      errorRef.current?.scrollIntoView({ block: "nearest", behavior: "instant" });
    } else if (window.matchMedia("(max-width: 1050px)").matches) {
      outputRef.current?.scrollIntoView({ block: "start", behavior: "instant" });
    } else {
      // A tall preview can push the sticky heading above the scrollable frame.
      outputHeaderRef.current?.scrollIntoView({ block: "nearest", behavior: "instant" });
    }
  }, [status, errors]);

  // Generation is synchronous inside the worker. A queued cancel message would
  // only be handled after the entire run, delaying the next generation.
  const stopWorker = useCallback(() => {
    activeRequestId.current = null;
    activeRunKind.current = null;
    workerRef.current?.terminate();
    workerRef.current = null;
  }, []);

  // Invalidate output in the same event as an input change, before another worker
  // chunk or a save can associate old URLs with the new campaign inputs.
  const setConfig = useCallback((next: React.SetStateAction<AppConfigState>) => {
    inputRevision.current += 1;
    if (activeRequestId.current) stopWorker();
    revealResults.current = false;
    setRunKind(null);
    setLimited(false);
    setAllowLimitedExport(false);
    setConfigState(next);
    setRows([]);
    setStatus("idle");
    setErrors([]);
    setWarnings([]);
    setGeneratedCount(0);
    setEstimatedTotal(0);
    setParamKeys([]);
    setFilterQuery("");
  }, [stopWorker]);

  const csvMeta = useMemo(() => {
    const csvText = String(config.csvText || "");
    if (!csvText.trim()) return { columns: [] as CsvColumnOption[], rowCount: 0, hasCsv: false };
    const parsed = core.parseCsv(csvText);
    const headers = core.getCsvHeaders(parsed) || [];
    const columns = headers.map((h: string, idx: number) => {
      const name = String(h || "").trim() || "(blank)";
      return { index: idx, label: `${name} (col ${idx + 1})` };
    });
    return { columns, rowCount: Math.max(0, parsed.length - 1), hasCsv: true };
  }, [config.csvText]);

  const fieldCount = (field: FieldInputState) => field.mode === "csvColumn"
    ? csvMeta.rowCount
    : field.mode === "list" ? field.list.split(/\r?\n/).filter((line) => line.trim()).length : Number(Boolean(field.single.trim()));

  const latestRef = useRef({
    config,
    campaignBuilder,
    runKind,
    limited,
    resultSummary,
    status,
    errors,
    warnings,
    estimatedTotal,
    generatedCount,
    paramKeys,
    rows,
    csvMeta
  });

  useLayoutEffect(() => {
    latestRef.current = {
      config,
      campaignBuilder,
      runKind,
      limited,
      resultSummary,
      status,
      errors,
      warnings,
      estimatedTotal,
      generatedCount,
      paramKeys,
      rows,
      csvMeta
    };
  }, [campaignBuilder, config, csvMeta, errors, estimatedTotal, generatedCount, paramKeys, rows, status, warnings, runKind, limited, resultSummary]);

  useLayoutEffect(() => {
    const safeArray = (value: any) => Array.isArray(value) ? value : [];
    const safeStringArray = (value: any) => safeArray(value).map((v: any) => String(v ?? "")).filter(Boolean);
    const safeStatus = (value: any) => {
      const s = String(value || "").trim();
      if (s === "generating") return "cancelled";
      if (s === "done" || s === "error" || s === "cancelled") return s;
      return "idle" as const;
    };

    const onCapture = (event: any) => {
      const detail = event?.detail;
      if (!detail || detail.toolId !== TOOLS_TOOL_ID) return;
      const payload = detail.payload;
      if (!payload || typeof payload !== "object") return;

      const current = latestRef.current;
      const cfg = current.config;
      const columns = current.csvMeta?.columns || [];

      payload.inputs = {
        Mode: cfg.mode,
        "Base URL": summarizeFieldInput(cfg.baseUrl, columns),
        utm_source: summarizeFieldInput(cfg.utm.source, columns),
        utm_medium: summarizeFieldInput(cfg.utm.medium, columns),
        utm_campaign: summarizeFieldInput(cfg.utm.campaign, columns),
        ...(current.csvMeta?.hasCsv ? { "CSV rows": String(current.csvMeta.rowCount || 0) } : { "CSV rows": "0" }),
      };

      const outputSummary = (() => {
        if (current.status === "idle") return "No output yet";
        if (current.status === "error") return current.errors && current.errors.length ? `Error: ${String(current.errors[0])}` : "Error";
        return current.resultSummary;
      })();

      payload.outputSummary = outputSummary;

      const previewUrls = safeArray(current.rows)
        .slice(0, TOOLS_MAX_SAVED_OUTPUT_ROWS)
        .map((row: any) => String(row?.finalUrl ?? "").trim())
        .filter(Boolean);

      const previewText = previewUrls.length
        ? previewUrls.join("\n")
        : (current.errors && current.errors.length ? String(current.errors.join("\n")) : "");

      const { text: clippedPreview, truncated, total } = clampText(previewText, TOOLS_MAX_OUTPUT_PREVIEW_CHARS);
      const previewNote = truncated ? `\n\n…preview truncated (${total.toLocaleString("en-US")} chars)` : "";
      const outputText = (clippedPreview || outputSummary) + previewNote;

      const { text: csvText, truncated: csvTruncated, total: csvTotal } = clampText(cfg.csvText || "", TOOLS_MAX_SAVED_CSV_CHARS);
      const results = {
        status: current.status,
        runKind: current.runKind,
        limited: current.limited,
        errors: safeStringArray(current.errors),
        warnings: safeStringArray(current.warnings),
        estimatedTotal: Number(current.estimatedTotal || 0),
        generatedCount: Number(current.generatedCount || 0),
        paramKeys: safeStringArray(current.paramKeys),
        rows: safeArray(current.rows).slice(0, TOOLS_MAX_SAVED_OUTPUT_ROWS),
      };

      payload.output = {
        kind: "text",
        summary: outputSummary,
        text: outputText,
        meta: {
          config: { ...cfg, csvText },
          csvTruncated,
          csvTotal,
          campaignBuilder: current.campaignBuilder,
          results,
        },
      };
    };

    const onApplied = (event: any) => {
      const detail = event?.detail;
      if (!detail || detail.toolId !== TOOLS_TOOL_ID) return;
      const snapshot = detail.snapshot || {};
      const output = snapshot.output;
      if (!output || typeof output !== "object" || Array.isArray(output)) return;
      const meta = (output as any).meta;
      if (!meta || typeof meta !== "object") return;

      inputRevision.current += 1;
      if (activeRequestId.current) stopWorker();
      revealResults.current = false;
      setAllowLimitedExport(false);
      if (meta.config) {
        setConfigState(mergeConfig(meta.csvTruncated ? { ...meta.config, csvText: "" } : meta.config));
      }
      if (meta.campaignBuilder) {
        setCampaignBuilder(mergeCampaignBuilder(meta.campaignBuilder));
      }

      const r = meta.results || {};
      setStatus(safeStatus(r.status));
      setRunKind(r.runKind === "preview" || r.runKind === "full" ? r.runKind : null);
      setLimited(r.limited === true);
      setErrors(safeStringArray(r.errors));
      const notes = safeStringArray(r.warnings);
      if (meta.csvTruncated) notes.push("Only part of the CSV was saved. Import the original CSV before generating again.");
      setWarnings(notes);
      setEstimatedTotal(Number(r.estimatedTotal || 0));
      setGeneratedCount(Number(r.generatedCount || 0));
      setParamKeys(safeStringArray(r.paramKeys));
      setRows(safeArray(r.rows));
      setFilterQuery("");
    };

    document.addEventListener("tools:session-capture", onCapture);
    document.addEventListener("tools:session-applied", onApplied);
    return () => {
      document.removeEventListener("tools:session-capture", onCapture);
      document.removeEventListener("tools:session-applied", onApplied);
      inputRevision.current += 1;
      stopWorker();
      if (toastTimeoutRef.current) window.clearTimeout(toastTimeoutRef.current);
    };
  }, [stopWorker]);

  const relationshipRequiredKeys = useMemo(() => new Set([
    "base_url",
    "utm_source",
    "utm_medium",
    "utm_campaign",
  ]), []);

  const relationshipKeys = useMemo(() => {
    const keys: string[] = [
      "base_url",
      "utm_source",
      "utm_medium",
      "utm_campaign",
      "utm_content",
      "utm_term",
    ];
    (config.customParams || []).forEach((p) => {
      const key = String(p?.key || "").trim();
      if (!key) return;
      if (!core.isValidParamKey(key)) return;
      if (!keys.includes(key)) keys.push(key);
    });
    return keys;
  }, [config.customParams]);

  const relationshipKeyInputs = useMemo(() => {
    const map: Record<string, FieldInputState | undefined> = {
      base_url: config.baseUrl,
      utm_source: config.utm.source,
      utm_medium: config.utm.medium,
      utm_campaign: config.utm.campaign,
      utm_content: config.utm.content,
      utm_term: config.utm.term,
    };
    (config.customParams || []).forEach((p) => {
      const key = String(p?.key || "").trim();
      if (!key) return;
      if (!core.isValidParamKey(key)) return;
      map[key] = p.value;
    });
    return map;
  }, [config.baseUrl, config.customParams, config.utm]);

  const showToast = useCallback((message: string) => {
    setToast(message);
    if (toastTimeoutRef.current) window.clearTimeout(toastTimeoutRef.current);
    toastTimeoutRef.current = window.setTimeout(() => setToast(null), 1800);
  }, []);

  const getGenerationRequest = useCallback(() => {
    return {
      mode: config.mode,
      overrideExisting: config.overrideExisting,
      normalization: config.normalization,
      excludeRulesText: config.excludeRulesText,
      csvText: config.csvText,
      relationshipGroups: config.relationshipGroups,
      baseUrl: config.baseUrl,
      utm: config.utm,
      customParams: config.customParams.map((p) => ({ key: p.key, value: p.value })),
    };
  }, [config]);

  const preflight = useCallback(() => {
    const req = getGenerationRequest();
    const { errors, warnings, resolved } = core.resolveAndValidateConfig(req);
    if (errors && errors.length) return { ok: false as const, errors, warnings: warnings || [], estimatedTotal: 0 };
    const estimatedTotal = core.estimateTotalRows(resolved);
    if (!Number.isFinite(estimatedTotal) || estimatedTotal < 0) {
      return { ok: false as const, errors: ["Unable to estimate row count."], warnings: warnings || [], estimatedTotal: 0 };
    }
    return { ok: true as const, req, warnings: warnings || [], estimatedTotal };
  }, [getGenerationRequest]);

  const startWorker = useCallback(() => {
    if (workerRef.current) return workerRef.current;
    const worker = new Worker("/js/tools/utm-batch-builder.worker.js");
    workerRef.current = worker;
    worker.addEventListener("message", (event: MessageEvent) => {
      const msg = (event.data || {}) as WorkerResponse;
      if (!msg || typeof msg !== "object") return;
      if (worker !== workerRef.current || !activeRequestId.current || msg.requestId !== activeRequestId.current) return;

      if (msg.type === "start") {
        setWarnings(msg.warnings || []);
        setEstimatedTotal(msg.estimatedTotal || 0);
        setParamKeys(msg.paramKeys || []);
        return;
      }

      if (msg.type === "chunk") {
        setGeneratedCount(msg.generatedCount || 0);
        setRows((prev) => prev.concat(msg.rows || []));
        return;
      }

      if (msg.type === "done") {
        setGeneratedCount(msg.generatedCount || 0);
        setLimited(msg.limited);
        revealResults.current = true;
        setStatus("done");
        dispatchToolRunEvent("tools:run-complete", {
          action: activeRunKind.current === "preview" ? "preview" : "generate",
          resultBucket: generatedCountBucket(msg.generatedCount || 0),
        });
        activeRequestId.current = null;
        activeRunKind.current = null;
        markSessionDirty();
        return;
      }

      if (msg.type === "error") {
        setWarnings(msg.warnings || []);
        showErrors(msg.errors?.length ? msg.errors : ["Generation failed."]);
        dispatchToolRunEvent("tools:run-error", { errorType: "processing" });
        activeRequestId.current = null;
        activeRunKind.current = null;
        markSessionDirty();
      }
    });
    worker.addEventListener("error", () => {
      if (worker !== workerRef.current) return;
      const running = Boolean(activeRequestId.current);
      stopWorker();
      if (!running) return;
      showErrors(["Generation failed."]);
      dispatchToolRunEvent("tools:run-error", { errorType: "runtime" });
      markSessionDirty();
    });
    return worker;
  }, [markSessionDirty, showErrors, stopWorker]);

  const cancelGeneration = useCallback(() => {
    if (!activeRequestId.current) return;
    stopWorker();
    setStatus("cancelled");
    dispatchToolRunEvent("tools:run-cancel");
    markSessionDirty();
  }, [markSessionDirty, stopWorker]);

  const runGeneration = useCallback(async (kind: RunKind, event: React.MouseEvent<HTMLButtonElement>) => {
    keyboardTrigger.current = event.detail === 0 ? event.currentTarget : null;
    inputRevision.current += 1;
    const action = kind === "preview" ? "preview" : "generate";
    dispatchToolRunEvent("tools:run-start", { action });
    markSessionDirty();
    const limit = kind === "preview"
      ? previewRows(config.previewLimit)
      : Math.min(UTM_MAX_GENERATED_ROWS, Math.max(1, Math.floor(config.maxRows || UTM_MAX_GENERATED_ROWS)));
    const check = preflight();

    setRunKind(kind);
    setLimited(false);
    setAllowLimitedExport(false);
    setErrors([]);
    setWarnings([]);
    setRows([]);
    setGeneratedCount(0);
    setEstimatedTotal(0);
    setParamKeys([]);
    setFilterQuery("");

    if (!check.ok) {
      setWarnings(check.warnings || []);
      showErrors(check.errors || ["Invalid configuration."]);
      dispatchToolRunEvent("tools:run-error", { action, errorType: "validation" });
      markSessionDirty();
      return;
    }

    setWarnings(check.warnings || []);
    setEstimatedTotal(check.estimatedTotal || 0);
    setStatus("generating");

    const requestId = makeId();
    activeRequestId.current = requestId;
    activeRunKind.current = kind;
    try {
      const worker = startWorker();
      worker.postMessage({ type: "generate", requestId, config: check.req, limit, chunkSize: 500 });
    } catch (_) {
      stopWorker();
      showErrors(["Generation could not start in this browser."]);
      dispatchToolRunEvent("tools:run-error", { action, errorType: "runtime" });
      markSessionDirty();
    }
  }, [config.maxRows, config.previewLimit, markSessionDirty, preflight, showErrors, startWorker, stopWorker]);

  const handleCsvUpload = async (file: File | null) => {
    if (!file) return;
    setConfig((previous) => previous);
    if (file.size > UTM_MAX_CSV_BYTES) {
      showErrors([`CSV files must be ${Math.floor(UTM_MAX_CSV_BYTES / (1024 * 1024))} MB or smaller.`]);
      return;
    }
    const revision = ++inputRevision.current;
    try {
      const text = await file.text();
      if (revision !== inputRevision.current) return;
      setConfig((prev) => ({ ...prev, csvText: text }));
    } catch (_) {
      if (revision !== inputRevision.current) return;
      showErrors(["The CSV file could not be read."]);
    }
  };

  const addCustomParam = () => {
    setConfig((prev) => ({
      ...prev,
      customParams: prev.customParams.concat({
        id: makeId(),
        key: "",
        value: makeField({ mode: prev.mode === "templateRows" ? "single" : "single" }),
      }),
    }));
  };

  const updateCustomParam = (id: string, next: Partial<CustomParamState>) => {
    setConfig((prev) => {
      const from = prev.customParams.find((p) => p.id === id)?.key.trim();
      const to = next.key?.trim();
      return {
        ...prev,
        customParams: prev.customParams.map((p) => (p.id === id ? { ...p, ...next } : p)),
        relationshipGroups: from && to && from !== to
          ? prev.relationshipGroups.map(group => ({ ...group, keys: group.keys.map(key => key === from ? to : key) }))
          : prev.relationshipGroups,
      };
    });
  };

  const removeCustomParam = (id: string) => {
    setConfig((prev) => ({ ...prev, customParams: prev.customParams.filter((p) => p.id !== id) }));
  };

  const changeCombinationMode = (next: CombinationMode) => {
    setConfig((prev) => ({ ...prev, mode: next }));
    if (next !== "groups") return;
    window.setTimeout(() => {
      const el = document.getElementById("utmtool-relationships");
      if (el && typeof el.scrollIntoView === "function") {
        el.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }, 0);
  };

  const setFieldInputForKey = useCallback((key: string, next: FieldInputState) => {
    if (key === "base_url") {
      setConfig((prev) => ({ ...prev, baseUrl: next }));
      return;
    }
    if (key === "utm_source") {
      setConfig((prev) => ({ ...prev, utm: { ...prev.utm, source: next } }));
      return;
    }
    if (key === "utm_medium") {
      setConfig((prev) => ({ ...prev, utm: { ...prev.utm, medium: next } }));
      return;
    }
    if (key === "utm_campaign") {
      setConfig((prev) => ({ ...prev, utm: { ...prev.utm, campaign: next } }));
      return;
    }
    if (key === "utm_content") {
      setConfig((prev) => ({ ...prev, utm: { ...prev.utm, content: next } }));
      return;
    }
    if (key === "utm_term") {
      setConfig((prev) => ({ ...prev, utm: { ...prev.utm, term: next } }));
      return;
    }

    setConfig((prev) => ({
      ...prev,
      customParams: (prev.customParams || []).map((p) => (
        String(p?.key || "").trim() === key ? { ...p, value: next } : p
      )),
    }));
  }, []);

  const addCustomParamKeyFromBuilder = useCallback((rawKey: string) => {
    const key = String(rawKey || "").trim();
    if (!key) return "Enter a key.";
    if (!core.isValidParamKey(key)) return "Invalid key (use letters, numbers, _ or -).";
    if (["base_url", "utm_source", "utm_medium", "utm_campaign", "utm_content", "utm_term"].includes(key)) {
      return `“${key}” is reserved. Use the UTM fields above instead.`;
    }
    const existing = (config.customParams || []).some((p) => String(p?.key || "").trim() === key);
    if (existing) return `Custom field “${key}” already exists.`;

    setConfig((prev) => ({
      ...prev,
      customParams: (prev.customParams || []).concat({
        id: makeId(),
        key,
        value: makeField({ mode: prev.mode === "templateRows" ? "single" : "list" }),
      }),
    }));
    showToast(`Added “${key}”.`);
    return null;
  }, [config.customParams, showToast]);

  const savePreset = () => {
    const name = presetName.trim();
    if (!name) {
      showToast("Enter a preset name.");
      return;
    }
    const next = (presets || []).filter((p: any) => p.name !== name).concat({
      name,
      savedAt: new Date().toISOString(),
      config: stripCsvForStorage(config),
      campaignBuilder,
    });
    setPresets(next);
    setPresetName("");
    try {
      localStorage.setItem(STORAGE_PRESETS_KEY, JSON.stringify(next));
      showToast("Preset saved.");
    } catch (_) {
      showToast("Unable to save preset (storage blocked).");
    }
  };

  const loadPreset = (name: string) => {
    const preset = (presets || []).find((p: any) => p.name === name);
    if (!preset) return;
    const loaded = preset.config || {};
    setConfig((prev) => ({
      ...defaultConfig(),
      ...loaded,
      csvText: "",
      customParams: Array.isArray(loaded.customParams) ? loaded.customParams : prev.customParams,
    }));
    if (preset.campaignBuilder) setCampaignBuilder(preset.campaignBuilder);
    showToast(`Loaded "${name}".`);
    markSessionDirty();
  };

  const deletePreset = (name: string) => {
    const next = (presets || []).filter((p: any) => p.name !== name);
    setPresets(next);
    try {
      localStorage.setItem(STORAGE_PRESETS_KEY, JSON.stringify(next));
      showToast("Preset deleted.");
    } catch (_) {
      showToast("Unable to update presets (storage blocked).");
    }
  };

  const generateCampaignValues = () => {
    const tokenList = extractTemplateTokens(campaignBuilder.template);
    if (!tokenList.length) {
      setCampaignBuilder((prev) => ({ ...prev, generated: [], lastError: "Template has no {tokens}." }));
      markSessionDirty();
      return;
    }

    const csvRows = config.csvText ? core.parseCsv(config.csvText) : null;
    const getTokenValues = (field: FieldInputState, label: string) => {
      if (field.mode === "list") return core.parseMultiline(field.list).map((v: string) => core.normalizeValue(v, config.normalization));
      if (field.mode === "csvColumn") {
        if (!csvRows) throw new Error(`${label} is mapped to CSV but no CSV is loaded.`);
        return core.getCsvColumnValues(csvRows, field.csvColumnIndex).map((v: string) => core.normalizeValue(v, config.normalization));
      }
      const single = core.normalizeValue(field.single, config.normalization);
      return single ? [single] : [""];
    };

    try {
      const tokenValues: Record<string, string[]> = {};
      tokenList.forEach((t) => {
        tokenValues[t] = getTokenValues(campaignBuilder.tokens[t] || makeField(), t);
      });

      let generated: string[] = [];

      if (campaignBuilder.mode === "zip") {
        const lengths = tokenList.map((t) => (tokenValues[t]?.length || 0)).map((len) => (len > 1 ? len : 1));
        const rowCount = Math.max(1, ...lengths);
        tokenList.forEach((t) => {
          const vals = tokenValues[t] || [];
          if (vals.length !== 1 && vals.length !== rowCount) {
            throw new Error(`Token "${t}" has ${vals.length} values but must be length 1 or ${rowCount} for Zip mode.`);
          }
        });
        for (let i = 0; i < rowCount; i++) {
          const valuesByToken: Record<string, string> = {};
          tokenList.forEach((t) => {
            const vals = tokenValues[t] || [""];
            valuesByToken[t] = vals.length === 1 ? vals[0] : (vals[i] ?? "");
          });
          generated.push(applyTemplate(campaignBuilder.template, valuesByToken));
        }
      } else {
        const fields = tokenList.map((t) => ({ token: t, values: (tokenValues[t] || []).filter((v) => v !== "") }));
        const normalized = fields.map((f) => ({ ...f, values: f.values.length ? f.values : [""] }));
        const indices = new Array(normalized.length).fill(0);
        while (true) {
          const valuesByToken: Record<string, string> = {};
          normalized.forEach((f, idx) => {
            valuesByToken[f.token] = f.values[indices[idx]];
          });
          generated.push(applyTemplate(campaignBuilder.template, valuesByToken));

          let pos = indices.length - 1;
          while (pos >= 0) {
            indices[pos] += 1;
            if (indices[pos] < normalized[pos].values.length) break;
            indices[pos] = 0;
            pos -= 1;
          }
          if (pos < 0) break;
        }
      }

      setCampaignBuilder((prev) => ({
        ...prev,
        generated,
        lastError: null,
      }));
      markSessionDirty();
    } catch (err: any) {
      setCampaignBuilder((prev) => ({ ...prev, generated: [], lastError: err?.message || String(err) }));
      markSessionDirty();
    }
  };

  const useGeneratedCampaigns = () => {
    if (!campaignBuilder.generated.length) {
      showToast("No campaigns generated yet.");
      return;
    }
    setConfig((prev) => ({
      ...prev,
      utm: {
        ...prev.utm,
        campaign: {
          ...prev.utm.campaign,
          mode: "list",
          list: campaignBuilder.generated.join("\n"),
        },
      },
    }));
    showToast("utm_campaign updated.");
    markSessionDirty();
  };

  // Load presets + last config on mount.
  useEffect(() => {
    const presetData = safeJsonParse(localStorage.getItem(STORAGE_PRESETS_KEY));
    if (Array.isArray(presetData)) setPresets(presetData);

    const last = safeJsonParse(localStorage.getItem(STORAGE_LAST_KEY));
    if (last && typeof last === "object") {
      if (last.config) {
        setConfig((prev) => ({ ...defaultConfig(), ...last.config, customParams: last.config.customParams || prev.customParams }));
      }
      if (last.campaignBuilder) setCampaignBuilder(last.campaignBuilder);
    }
  }, []);

  // Normalize restored groups without treating hydration as a user edit.
  useEffect(() => {
    setConfigState((prevConfig) => {
      if (!prevConfig.relationshipGroups?.length) return prevConfig;
      const allowed = new Set(relationshipKeys);
      const used = new Set<string>();
      let changed = false;

      const nextGroups = prevConfig.relationshipGroups.map((g) => {
        const keys: string[] = [];
        (g.keys || []).forEach((raw) => {
          const key = String(raw || "").trim();
          if (!key) { changed = true; return; }
          if (!allowed.has(key)) { changed = true; return; }
          if (used.has(key)) { changed = true; return; }
          used.add(key);
          keys.push(key);
        });
        if (keys.length !== (g.keys || []).length) changed = true;
        return { ...g, keys };
      });

      if (!changed) return prevConfig;
      return { ...prevConfig, relationshipGroups: nextGroups };
    });
  }, [relationshipKeys]);

  // Persist last config (without CSV contents).
  useEffect(() => {
    const handle = window.setTimeout(() => {
      try {
        localStorage.setItem(
          STORAGE_LAST_KEY,
          JSON.stringify({
            savedAt: new Date().toISOString(),
            config: stripCsvForStorage(config),
            campaignBuilder,
          })
        );
      } catch (_) {}
    }, 450);
    return () => window.clearTimeout(handle);
  }, [config, campaignBuilder]);

  // Keep campaign token inputs in sync with template.
  useEffect(() => {
    const tokenList = extractTemplateTokens(campaignBuilder.template);
    setCampaignBuilder((prev) => {
      const nextTokens: Record<string, FieldInputState> = {};
      tokenList.forEach((t) => {
        nextTokens[t] = prev.tokens[t] || makeField({ mode: "list" });
      });
      const sameKeys = Object.keys(prev.tokens).length === Object.keys(nextTokens).length
        && Object.keys(prev.tokens).every(k => nextTokens[k]);
      if (sameKeys) return prev;
      return { ...prev, tokens: nextTokens };
    });
  }, [campaignBuilder.template]);

  const exportCsv = async () => {
    if (!canExport) return;
    const csv = buildCsv(matchingRows, paramKeys);
    downloadTextFile("utm-urls.csv", csv, "text/csv;charset=utf-8");
    showToast(`Exported ${countLabel(matchingRows.length, "link")} to CSV.`);
  };

  const copyAll = async () => {
    if (!canExport) return;
    const ok = await copyToClipboard(matchingRows.map(r => String(r?.finalUrl || "")).join("\n"));
    showToast(ok ? `Copied ${countLabel(matchingRows.length, "link")}.` : "Copy failed.");
  };

  const copyRow = async (row: any) => {
    const ok = await copyToClipboard(String(row?.finalUrl || ""));
    showToast(ok ? "Copied." : "Copy failed.");
  };

  return (
    <div className="utmtool-app" data-testid="utmtool-app">
      {toast ? <div className="utmtool-toast" role="status">{toast}</div> : null}

      <div className="utmtool-layout tool-workspace-grid">
        <section className="utmtool-setup tool-workspace-card" aria-label="Campaign setup">
          <div className="tool-workspace-header">
            <h2>Campaign setup</h2>
            <button type="button" className="utmtool-quiet-button" aria-expanded={showPresets} aria-controls="utmtool-presets-panel" onClick={() => setShowPresets(!showPresets)}>Saved presets</button>
          </div>
          <div id="utmtool-presets-panel" hidden={!showPresets} className="utmtool-presets-panel">          <div className="utmtool-card">
            <h3>Presets</h3>
            <div className="utmtool-row">
              <label className="utmtool-label" htmlFor="utmtool-preset-name">Preset name</label>
              <input
                id="utmtool-preset-name"
                className="utmtool-input"
                type="text"
                value={presetName}
                placeholder="Preset name"
                onChange={(e) => setPresetName(e.target.value)}
              />
              <button type="button" className="btn-secondary" onClick={savePreset}>
                Save
              </button>
            </div>
            {presets.length ? (
              <div className="utmtool-presets">
                {presets
                  .slice()
                  .sort((a: any, b: any) => String(a.name).localeCompare(String(b.name)))
                  .map((p: any) => (
                    <div key={p.name} className="utmtool-preset-row">
                      <button type="button" className="btn-secondary" onClick={() => loadPreset(p.name)}>
                        Load {p.name}
                      </button>
                      <button type="button" className="btn-secondary" onClick={() => deletePreset(p.name)}>
                        Delete
                      </button>
                    </div>
                  ))}
              </div>
            ) : (
              <p className="utmtool-help">Saved locally in your browser (localStorage).</p>
            )}
          </div>
</div>
            {csvMeta.hasCsv ? (
              <div className="utmtool-csv-chips" aria-label="CSV columns">
                {csvMeta.columns.map((c) => (
                  <div
                    key={c.index}
                    className="utmtool-csv-chip"
                    draggable
                    onDragStart={(e) => {
                      e.dataTransfer.effectAllowed = "copy";
                      e.dataTransfer.setData("application/x-utmtool-csvcol", String(c.index));
                      e.dataTransfer.setData("text/plain", String(c.index));
                    }}
                    title="Drag onto a field to map"
                  >
                    {c.label}
                  </div>
                ))}
              </div>
            ) : null}
          <div id="utmtool-panel-links">
          <div className="utmtool-card">
            <FieldEditor
              label="Landing pages"
              required
              field={config.baseUrl}
              onChange={(next) => setConfig((prev) => ({ ...prev, baseUrl: next }))}
              csvColumns={csvMeta.columns}
              combinationMode={config.mode}
              placeholder="https://example.com/landing"
              help={config.mode === "cartesian" && config.baseUrl.mode === "list" ? "One URL per line." : undefined}
            />
          </div>

          </div>
          <div id="utmtool-panel-parameters">
          <div className="utmtool-card">
            <FieldEditor
              label="utm_source"
              required
              field={config.utm.source}
              onChange={(next) => setConfig((prev) => ({ ...prev, utm: { ...prev.utm, source: next } }))}
              csvColumns={csvMeta.columns}
              combinationMode={config.mode}
              placeholder="google"
            />
            <FieldEditor
              label="utm_medium"
              required
              field={config.utm.medium}
              onChange={(next) => setConfig((prev) => ({ ...prev, utm: { ...prev.utm, medium: next } }))}
              csvColumns={csvMeta.columns}
              combinationMode={config.mode}
              placeholder="cpc"
            />
            <FieldEditor
              label="utm_campaign"
              required
              field={config.utm.campaign}
              onChange={(next) => setConfig((prev) => ({ ...prev, utm: { ...prev.utm, campaign: next } }))}
              csvColumns={csvMeta.columns}
              combinationMode={config.mode}
              placeholder="spring_sale"
            />

            <details className="utmtool-inline-details">
              <summary className="utmtool-inline-summary">Optional UTMs</summary>
              <div className="utmtool-inline-body">
                <FieldEditor
                  label="utm_content"
                  field={config.utm.content}
                  onChange={(next) => setConfig((prev) => ({ ...prev, utm: { ...prev.utm, content: next } }))}
                  csvColumns={csvMeta.columns}
                  combinationMode={config.mode}
                  placeholder="creative_a"
                />
                <FieldEditor
                  label="utm_term"
                  field={config.utm.term}
                  onChange={(next) => setConfig((prev) => ({ ...prev, utm: { ...prev.utm, term: next } }))}
                  csvColumns={csvMeta.columns}
                  combinationMode={config.mode}
                  placeholder="keyword_here"
                />
              </div>
            </details>
          </div>
          </div>

          <details className="utmtool-inline-details utmtool-more-options">
            <summary className="utmtool-inline-summary">More options</summary>
            <div className="utmtool-inline-body">
          <details className="utmtool-inline-details">
            <summary className="utmtool-inline-summary">Import CSV</summary>
            <div className="utmtool-inline-body">
          <div className="utmtool-card utmtool-csv-import">
            <div className="utmtool-row utmtool-csv-upload-row">
              <label className="visually-hidden" htmlFor="utmtool-csv-file">Import CSV</label>
              <input
                id="utmtool-csv-file"
                className="utmtool-file-input"
                type="file"
                accept=".csv,text/csv"
                aria-describedby="utmtool-csv-help"
                onChange={(e) => handleCsvUpload(e.target.files?.[0] || null)}
              />
              {config.csvText ? <button
                type="button"
                className="btn-secondary"
                onClick={() => setConfig((prev) => ({ ...prev, csvText: "" }))}
              >
                Clear CSV
              </button> : null}
            </div>
            <p id="utmtool-csv-help" className="utmtool-help">
              {csvMeta.hasCsv
                ? `${countLabel(csvMeta.rowCount, "row")} · ${countLabel(csvMeta.columns.length, "column")}. Drag columns onto fields.`
                : "Map CSV columns to campaign fields."}
            </p>

          </div>

            </div>
          </details>
            <AccordionSection title="Custom parameters" defaultOpen={config.customParams.length > 0}>          <div className="utmtool-card">
            <div className="utmtool-card-head">
              <h3>Custom parameters</h3>
              <button type="button" className="btn-secondary" onClick={addCustomParam}>
                Add param
              </button>
            </div>
            {config.customParams.length ? (
              <div className="utmtool-custom-list">
                {config.customParams.map((p) => (
                  <div key={p.id} className="utmtool-custom-row">
                    <div className="utmtool-custom-head">
                      <label className="utmtool-label" htmlFor={`custom-key-${p.id}`}>Key</label>
                      <input
                        id={`custom-key-${p.id}`}
                        className="utmtool-input"
                        type="text"
                        value={p.key}
                        placeholder="audience"
                        onChange={(e) => updateCustomParam(p.id, { key: e.target.value })}
                      />
                      <button type="button" className="btn-secondary" onClick={() => removeCustomParam(p.id)}>
                        Remove
                      </button>
                    </div>
                    <FieldEditor
                      label="Value"
                      field={p.value}
                      onChange={(next) => updateCustomParam(p.id, { value: next })}
                      csvColumns={csvMeta.columns}
                      combinationMode={config.mode}
                      placeholder="prospecting"
                    />
                  </div>
                ))}
              </div>
            ) : (
              <p className="utmtool-help">Add any extra parameters you need (e.g., audience, creative, placement).</p>
            )}
          </div>
</AccordionSection>
            <AccordionSection title="Naming helpers" defaultOpen={false}>          <div className="utmtool-card">
            <h3>Campaign Name Builder</h3>
            <div className="utmtool-campaign-row">
              <label className="utmtool-label" htmlFor="utmtool-campaign-template">Template</label>
              <input
                id="utmtool-campaign-template"
                className="utmtool-input"
                type="text"
                value={campaignBuilder.template}
                onChange={(e) => setCampaignBuilder((prev) => ({ ...prev, template: e.target.value }))}
              />
            </div>
            <div className="utmtool-campaign-row">
              <label className="utmtool-label" htmlFor="utmtool-campaign-mode">Build mode</label>
              <select
                id="utmtool-campaign-mode"
                className="utmtool-select"
                value={campaignBuilder.mode}
                onChange={(e) => setCampaignBuilder((prev) => ({ ...prev, mode: e.target.value as CampaignBuilderMode }))}
              >
                <option value="cartesian">Full Cartesian</option>
                <option value="zip">Zip by Row</option>
              </select>
            </div>

            {extractTemplateTokens(campaignBuilder.template).length ? (
              <div className="utmtool-token-list">
                {extractTemplateTokens(campaignBuilder.template).map((token) => (
                  <FieldEditor
                    key={token}
                    label={`{${token}}`}
                    field={campaignBuilder.tokens[token] || makeField({ mode: "list" })}
                    onChange={(next) => setCampaignBuilder((prev) => ({ ...prev, tokens: { ...prev.tokens, [token]: next } }))}
                    csvColumns={csvMeta.columns}
                    combinationMode="cartesian"
                    placeholder={token}
                  />
                ))}
              </div>
            ) : (
              <p className="utmtool-help">Add tokens like <code className="utmtool-code">{`{initiative}`}</code> to the template to configure inputs.</p>
            )}

            <div className="utmtool-actions-row">
              <button type="button" className="btn-primary" onClick={generateCampaignValues}>
                Generate campaigns
              </button>
              <button type="button" className="btn-secondary" onClick={useGeneratedCampaigns} disabled={!campaignBuilder.generated.length}>
                Use as utm_campaign
              </button>
            </div>

            {campaignBuilder.lastError ? <p className="utmtool-error">{campaignBuilder.lastError}</p> : null}
            {campaignBuilder.generated.length ? (
              <p className="utmtool-help">
                Generated <strong>{campaignBuilder.generated.length.toLocaleString("en-US")}</strong> campaign values (showing first 6):
                <span className="utmtool-codeblock">
                  {campaignBuilder.generated.slice(0, 6).join("\n")}
                </span>
              </p>
            ) : null}
          </div>
</AccordionSection>
          <details id="utmtool-panel-rules" className="utmtool-inline-details">
            <summary className="utmtool-inline-summary">Combination rules &amp; formatting</summary>
            <div className="utmtool-inline-body">
          <div className="utmtool-card">
            <h3>Combination mode</h3>
            <ModePicker
              value={config.mode}
              onChange={changeCombinationMode}
            />

            <div className="utmtool-row utmtool-row-inline">
              <label className="utmtool-check">
                <input
                  type="checkbox"
                  checked={config.overrideExisting}
                  onChange={(e) => setConfig((prev) => ({ ...prev, overrideExisting: e.target.checked }))}
                />
                Override existing params on base URLs
              </label>
            </div>

            <details className="utmtool-inline-details">
              <summary className="utmtool-inline-summary">Formatting + exclusions</summary>
              <div className="utmtool-inline-body">
                <div className="utmtool-subsection">
                  <h4>Normalization</h4>
                  <div className="utmtool-row utmtool-row-inline">
                    <label className="utmtool-check">
                      <input
                        type="checkbox"
                        checked={config.normalization.lowercase}
                        onChange={(e) => setConfig((prev) => ({ ...prev, normalization: { ...prev.normalization, lowercase: e.target.checked } }))}
                      />
                      Lowercase
                    </label>
                    <label className="utmtool-check">
                      <input
                        type="checkbox"
                        checked={config.normalization.stripSpecial}
                        onChange={(e) => setConfig((prev) => ({ ...prev, normalization: { ...prev.normalization, stripSpecial: e.target.checked } }))}
                        disabled={config.normalization.slugify}
                      />
                      Strip special characters
                    </label>
                    <label className="utmtool-check">
                      <input
                        type="checkbox"
                        checked={config.normalization.slugify}
                        onChange={(e) => setConfig((prev) => ({ ...prev, normalization: { ...prev.normalization, slugify: e.target.checked } }))}
                      />
                      Slugify (strict)
                    </label>
                  </div>
                  <div className="utmtool-row">
                    <label className="utmtool-label" htmlFor="utmtool-spaces">Spaces</label>
                    <select
                      id="utmtool-spaces"
                      className="utmtool-select"
                      value={config.normalization.spaces}
                      onChange={(e) => setConfig((prev) => ({ ...prev, normalization: { ...prev.normalization, spaces: e.target.value as SpacesMode } }))}
                    >
                      <option value="underscore">Replace with underscores</option>
                      <option value="dash">Replace with dashes</option>
                      <option value="none">Keep spaces</option>
                    </select>
                  </div>
                </div>

                <div className="utmtool-subsection">
                  <h4>Exclude rules</h4>
                  <label className="utmtool-label" htmlFor="utmtool-exclude-rules">Rules to exclude</label>
                  <textarea
                    id="utmtool-exclude-rules"
                    className="utmtool-textarea"
                    rows={4}
                    value={config.excludeRulesText}
                    placeholder={"utm_medium=display & utm_source=google_search\nplacement=feed & creative=video"}
                    onChange={(e) => setConfig((prev) => ({ ...prev, excludeRulesText: e.target.value }))}
                  />
                  <p className="utmtool-help">One rule per line. All pairs must match to exclude a row.</p>
                </div>
              </div>
            </details>
          </div>

          {config.mode === "groups" ? (
            <div className="utmtool-card" id="utmtool-relationships">
              <h3>Relationships</h3>
              <RelationshipBuilder
                keys={relationshipKeys}
                keyInputs={relationshipKeyInputs}
                requiredKeys={relationshipRequiredKeys}
                csvRowCount={csvMeta.rowCount}
                csvColumns={csvMeta.columns}
                groups={config.relationshipGroups}
                onChangeGroups={(next) => setConfig((prev) => ({ ...prev, relationshipGroups: next }))}
                onChangeKeyInput={setFieldInputForKey}
                onAddCustomParamKey={addCustomParamKeyFromBuilder}
              />
            </div>
          ) : null}

            <details className="utmtool-inline-details"><summary className="utmtool-inline-summary">Generation limits</summary><div className="utmtool-inline-body">            <div className="utmtool-row utmtool-row-inline">
              <label className="utmtool-label" htmlFor="utmtool-preview-limit">Preview rows</label>
              <input
                id="utmtool-preview-limit"
                className="utmtool-input utmtool-number"
                type="number"
                min={1}
                max={200}
                value={config.previewLimit}
                onChange={(e) => setConfig((prev) => ({ ...prev, previewLimit: Number(e.target.value) }))}
              />
              <label className="utmtool-label" htmlFor="utmtool-max-rows">Max rows</label>
              <input
                id="utmtool-max-rows"
                className="utmtool-input utmtool-number"
                type="number"
                min={1}
                max={UTM_MAX_GENERATED_ROWS}
                value={config.maxRows}
                onChange={(e) => setConfig((prev) => ({
                  ...prev,
                  maxRows: Math.min(UTM_MAX_GENERATED_ROWS, Math.max(1, Number(e.target.value) || 1)),
                }))}
              />
            </div>

</div></details>
            </div>
          </details>
            </div>
          </details>
          <div className="tool-workspace-summary">
            <strong>{countLabel(fieldCount(config.baseUrl), "page")} · {countLabel(fieldCount(config.utm.source), "source")} · {countLabel(fieldCount(config.utm.campaign), "campaign")}</strong>
            <span>{COMBINATION_LABELS[config.mode]}</span>
          </div>
          <div className="tool-workspace-actions utmtool-run-actions">
            <button type="button" className="btn-secondary" onClick={(e) => runGeneration("preview", e)} disabled={status === "generating"}>Preview ({previewRows(config.previewLimit)})</button>
            <button type="button" className="btn-primary" onClick={(e) => runGeneration("full", e)} disabled={status === "generating"}>Generate links</button>
            {status === "generating" ? <button type="button" className="btn-secondary" onClick={cancelGeneration}>Cancel</button> : null}
          </div>
        </section>
        <section ref={outputRef} className="utmtool-output tool-workspace-card" aria-labelledby="utmtool-output-title" aria-busy={status === "generating"}>

            <div ref={outputHeaderRef} className="utmtool-card-head">
              <h2 ref={outputTitleRef} id="utmtool-output-title" tabIndex={-1}>{runKind === "preview" ? "Link preview" : "Generated links"}</h2>
              <div className="utmtool-actions-row utmtool-actions-row-tight">
                <button type="button" className="btn-secondary" onClick={copyAll} disabled={!canExport}>
                  {canExport ? `Copy ${countLabel(matchingRows.length, "link")}` : "Copy links"}
                </button>
                <button type="button" className="btn-secondary" onClick={exportCsv} disabled={!canExport}>
                  {canExport ? `Export CSV (${matchingRows.length.toLocaleString("en-US")})` : "Export CSV"}
                </button>
              </div>
            </div>

            <div className="utmtool-workspace-status" role="status">{resultSummary}</div>
            {status === "done" && (savedSample || runKind === "preview") ? (
              <button type="button" className="utmtool-quiet-button" onClick={(e) => runGeneration("full", e)}>Generate batch to copy or export</button>
            ) : null}
            {status === "done" && !savedSample && runKind === "full" && limited ? (
              <label className="utmtool-check">
                <input type="checkbox" checked={allowLimitedExport} onChange={(e) => setAllowLimitedExport(e.target.checked)} />
                Allow copying and exporting this partial batch
              </label>
            ) : null}
            {rows.length ? <div className="utmtool-row">
              <label className="utmtool-label" htmlFor="utmtool-filter">Filter links{query ? ` · ${matchingRows.length.toLocaleString("en-US")} of ${rows.length.toLocaleString("en-US")}` : ""}</label>
              <input
                id="utmtool-filter"
                className="utmtool-input"
                type="text"
                value={filterQuery}
                placeholder="Filter by URL or value..."
                onChange={(e) => setFilterQuery(e.target.value)}
              />
            </div> : null}

            {rows.length ? (
              <VirtualizedTable
                rows={matchingRows}
                paramKeys={paramKeys}
                query={query}
                onCopyRow={copyRow}
              />
            ) : status === "done" ? <p className="utmtool-help">No links matched. Check your exclusion rules.</p> : null}
            {errors.length ? (
              <div ref={errorRef} className="utmtool-banner utmtool-banner-error" role="alert">
                <strong>Fix these issues:</strong>
                <ul>
                  {errors.map((e, idx) => <li key={idx}>{e}</li>)}
                </ul>
              </div>
            ) : null}

            {warnings.length ? (
              <div className="utmtool-banner utmtool-banner-warn" role="status">
                <strong>Notes:</strong>
                <ul>
                  {warnings.map((w, idx) => <li key={idx}>{w}</li>)}
                </ul>
              </div>
            ) : null}

        </section>
      </div>
    </div>
  );
};

type AppErrorBoundaryState = {
  hasError: boolean;
  message: string;
};

class AppErrorBoundary extends React.Component<{ children: React.ReactNode }, AppErrorBoundaryState> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error: unknown): AppErrorBoundaryState {
    const message = error instanceof Error ? error.message : "Unexpected error";
    return { hasError: true, message };
  }

  componentDidCatch(error: unknown, info: React.ErrorInfo): void {
    console.error("UTM Batch Builder render failed", error, info);
  }

  handleRetry = (): void => {
    this.setState({ hasError: false, message: "" });
  };

  render() {
    if (this.state.hasError) {
      return (
        <section className="utmtool-error-panel" role="alert" aria-live="assertive">
          <h2>Tool Error</h2>
          <p>The builder failed to render. Retry to continue.</p>
          <p className="utmtool-static-note">{this.state.message}</p>
          <div>
            <button type="button" className="btn-secondary" onClick={this.handleRetry}>
              Try again
            </button>
          </div>
        </section>
      );
    }

    return this.props.children;
  }
}

const mount = () => {
  const rootEl = document.getElementById("utm-batch-builder-root");
  if (!rootEl) return;
  const root = createRoot(rootEl);
  const routes = (window as Window & { SiteRoutes?: { addCleanup(callback: () => void): void } }).SiteRoutes;
  routes?.addCleanup?.(() => root.unmount());
  root.render(
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  );
};

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", mount);
} else {
  mount();
}
