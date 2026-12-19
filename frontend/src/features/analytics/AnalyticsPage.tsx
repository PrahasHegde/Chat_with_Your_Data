import { FileDown, MessageSquareText, Upload, X } from "lucide-react";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router";
import { useAnalysis, useDocuments } from "@/api/queries";
import type { Aggregate, Analysis, AnalysisRequest, Column, Document, Series } from "@/api/types";
import { APP_NAME } from "@/brand";
import { downloadCsv, printPart } from "@/components/download";
import { IconButton } from "@/components/IconButton";
import { Select } from "@/components/Select";
import { BarChart } from "@/features/data/BarChart";
import { formatCell, isSpreadsheet, toCsv } from "@/features/data/format";
import { LineChart } from "@/features/data/LineChart";
import { UploadButton } from "@/features/library/UploadButton";
import { ColumnsTable } from "./ColumnsTable";
import { Insights } from "./Insights";

const AGGREGATES: Record<Aggregate, string> = {
  sum: "Total",
  average: "Average",
  median: "Median",
  highest: "Highest",
  lowest: "Lowest",
  count: "Number of rows",
};
const headerButton =
  "flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-sm font-medium hover:border-muted pointer-coarse:py-2";
/** How the server labels rows without a value, which can't be filtered on. */
const EMPTY = "(empty)";

export function AnalyticsPage() {
  const { id } = useParams();
  const { data: documents, isSuccess } = useDocuments();
  const navigate = useNavigate();
  useEffect(() => {
    document.title = `Analytics | ${APP_NAME}`;
  }, []);

  const sheets = documents?.filter((d) => d.status === "ready" && isSpreadsheet(d.extension)) ?? [];
  const selected = sheets.find((d) => d.id === id) ?? sheets[0];
  if (!isSuccess) return null;

  if (!selected) {
    return (
      <div className="m-auto w-full max-w-xl px-4 py-10">
        <h1 className="text-3xl font-semibold tracking-tight text-balance">
          See what is in your spreadsheets
        </h1>
        <p className="mt-3 text-muted">
          Add a CSV or Excel file to get totals, trends and breakdowns, worked out from every row.
        </p>
        <UploadButton className="mt-8 flex w-full flex-col items-center gap-1 rounded-2xl border-2 border-dashed border-line bg-surface px-6 py-12 hover:border-primary">
          <Upload className="mb-2 text-primary" aria-hidden />
          <span className="font-medium">Choose a spreadsheet or drop it here</span>
        </UploadButton>
      </div>
    );
  }
  return (
    <Dashboard
      key={selected.id}
      file={selected}
      files={sheets}
      onFileChange={(next) => navigate(`/analytics/${next}`)}
    />
  );
}

interface DashboardProps {
  file: Document;
  files: Document[];
  onFileChange: (id: string) => void;
}

function Dashboard({ file, files, onFileChange }: DashboardProps) {
  const [request, setRequest] = useState<AnalysisRequest>({ aggregate: "sum", filters: {} });
  const { data, error, isFetching } = useAnalysis(file.id, request);
  const report = useRef<HTMLDivElement>(null);
  const navigate = useNavigate();

  const filter = (name: string, value: string | null) => {
    const { [name]: _, ...others } = request.filters;
    setRequest({ ...request, filters: value === null ? others : { ...others, [name]: value } });
  };

  return (
    <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain">
      <div className="mx-auto w-full max-w-5xl px-4 py-6 pb-[max(1.5rem,env(safe-area-inset-bottom))] sm:px-6 lg:py-8">
        <div className="flex flex-wrap items-center gap-2">
          <h1 className="mr-auto text-2xl font-semibold tracking-tight">Analytics</h1>
          <Choice label="File" value={file.id} onChange={onFileChange}>
            {files.map(({ id, name }) => (
              <option key={id} value={id}>
                {name}
              </option>
            ))}
          </Choice>
          {data && data.tables.length > 1 && (
            <Choice
              label="Sheet"
              value={data.table}
              onChange={(table) => setRequest({ table, aggregate: "sum", filters: {} })}
            >
              {data.tables.map((name) => (
                <option key={name}>{name}</option>
              ))}
            </Choice>
          )}
          <button
            type="button"
            onClick={() => navigate("/", { state: { scope: [file.id] } })}
            className={headerButton}
          >
            <MessageSquareText size={16} aria-hidden /> Ask
          </button>
          <button
            type="button"
            onClick={() => report.current && printPart(file.name, report.current)}
            className={headerButton}
          >
            <FileDown size={16} aria-hidden /> Download PDF
          </button>
        </div>

        {error && !data && <p className="mt-8 text-danger">{error.message}</p>}
        {data && (
          <>
            <div className="mt-5 flex flex-wrap items-center gap-2">
              {data.measure && (
                <>
                  <Choice
                    label="Calculation"
                    value={data.aggregate}
                    onChange={(value) => setRequest({ ...request, aggregate: value as Aggregate })}
                  >
                    {Object.entries(AGGREGATES).map(([value, label]) => (
                      <option key={value} value={value}>
                        {label}
                      </option>
                    ))}
                  </Choice>
                  <Choice
                    label="Figure"
                    value={data.measure}
                    onChange={(measure) => setRequest({ ...request, measure })}
                  >
                    {data.measures.map((name) => (
                      <option key={name}>{name}</option>
                    ))}
                  </Choice>
                </>
              )}
              {data.dimensions.map(({ name, values }) => (
                <Choice
                  key={name}
                  label={`Filter by ${name}`}
                  value={request.filters[name] ?? ""}
                  active={name in request.filters}
                  onChange={(value) => filter(name, value || null)}
                >
                  <option value="">{name}: all</option>
                  {values.map((value) => (
                    <option key={value}>{value}</option>
                  ))}
                </Choice>
              ))}
              {Object.keys(request.filters).length > 0 && (
                <button
                  type="button"
                  onClick={() => setRequest({ ...request, filters: {} })}
                  className="flex items-center gap-1 px-2 py-1.5 text-sm font-medium text-primary"
                >
                  <X size={15} aria-hidden /> Clear filters
                </button>
              )}
            </div>
            <div
              ref={report}
              className={`mt-6 space-y-6 transition-opacity ${isFetching ? "opacity-60" : ""}`}
            >
              <Report data={data} request={request} file={file} onFilter={filter} />
            </div>
          </>
        )}
      </div>
    </div>
  );
}

interface ReportProps {
  data: Analysis;
  request: AnalysisRequest;
  file: Document;
  onFilter: (name: string, value: string) => void;
}

function Report({ data, request, file, onFilter }: ReportProps) {
  const { measure, aggregate, tiles, trend, breakdowns } = data;
  const figure = aggregate === "count" ? AGGREGATES.count : `${AGGREGATES[aggregate]} ${measure}`;
  const column: Column = { name: aggregate === "count" ? "" : (measure ?? ""), type: "number" };
  const format = (value: number) => formatCell(value, column);
  const filters = Object.entries(request.filters);

  return (
    <>
      {filters.length > 0 && (
        <p className="text-muted">
          Only {filters.map(([name, value]) => `${name}: ${value}`).join(", ")} (
          {data.row_count.toLocaleString()} of {data.total_rows.toLocaleString()} rows)
        </p>
      )}
      <dl className="flex flex-wrap gap-px overflow-hidden rounded-2xl border border-line bg-line">
        {tiles.map(({ label, value }) => (
          <div key={label} className="grow basis-32 bg-surface px-4 py-3.5">
            <dt className="text-sm text-muted">
              {label === "Rows" ? "Rows" : `${label} ${measure}`}
            </dt>
            <dd className="mt-0.5 text-xl font-semibold">
              {value === null
                ? "None"
                : label === "Rows"
                  ? value.toLocaleString()
                  : formatCell(value, { name: measure ?? "", type: "number" })}
            </dd>
          </div>
        ))}
      </dl>

      <Insights
        key={JSON.stringify(request)}
        documentId={file.id}
        request={{ ...request, table: data.table, measure: measure ?? undefined }}
      />

      {data.row_count === 0 && <p className="text-muted">No rows match these filters.</p>}
      {trend && (
        <Panel title={`${figure} per ${trend.grain}`} series={trend}>
          <LineChart
            points={plot(trend, true)}
            format={format}
            label={`${figure} per ${trend.grain}`}
          />
        </Panel>
      )}
      {breakdowns.length > 0 && (
        <div className="grid gap-6 lg:grid-cols-2">
          {breakdowns.map((series) => (
            <Panel
              key={series.name}
              title={`${figure} by ${series.name}`}
              series={series}
              note={
                series.groups > series.points.length
                  ? `The first ${series.points.length} of ${series.groups}`
                  : undefined
              }
            >
              <BarChart
                points={plot(series)}
                format={format}
                label={`${figure} by ${series.name}`}
                onSelect={(value) => value !== EMPTY && onFilter(series.name, value)}
              />
            </Panel>
          ))}
        </div>
      )}
      <ColumnsTable data={data} />
    </>
  );
}

const plot = ({ points }: Series, time = false) =>
  points.flatMap(({ label, value }) =>
    value === null ? [] : [{ label, x: time ? Date.parse(label) : 0, value }],
  );

interface PanelProps {
  title: string;
  note?: string;
  series: Series;
  children: ReactNode;
}

function Panel({ title, note, series, children }: PanelProps) {
  const save = () => {
    const columns: Column[] = [
      { name: series.name, type: "text" },
      { name: title, type: "number" },
    ];
    const rows = series.points.map(({ label, value }) => [label, value]);
    downloadCsv(`${title}.csv`, toCsv(columns, rows));
  };
  return (
    <figure className="min-w-0 break-inside-avoid rounded-2xl border border-line bg-surface p-4 sm:p-5">
      <figcaption className="mb-4 flex items-start justify-between gap-2">
        <span>
          <span className="font-medium">{title}</span>
          {note && <span className="block text-sm text-muted">{note}</span>}
        </span>
        <IconButton
          icon={FileDown}
          label={`Download ${title} as CSV`}
          onClick={save}
          className="-mt-1 print:hidden"
        />
      </figcaption>
      {children}
    </figure>
  );
}

interface ChoiceProps {
  label: string;
  value: string;
  active?: boolean;
  onChange: (value: string) => void;
  children: ReactNode;
}

function Choice({ label, value, active = false, onChange, children }: ChoiceProps) {
  return (
    <Select
      aria-label={label}
      title={label}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className={`max-w-56 rounded-lg border bg-surface py-1.5 pl-2.5 text-sm ${active ? "border-primary font-medium" : "border-line"}`}
    >
      {children}
    </Select>
  );
}
