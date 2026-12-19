import { type KeyboardEvent, type PointerEvent, useLayoutEffect, useRef, useState } from "react";
import { type Point, ticks } from "./chart";
import { axisFormat } from "./format";

const HEIGHT = 220;
const MARGIN = { top: 12, right: 16, bottom: 26, left: 52 };

interface Props {
  points: Point[];
  format: (value: number) => string;
  label: string;
}

export function LineChart({ points, format, label }: Props) {
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [active, setActive] = useState<number | null>(null);

  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width));
    observer.observe(frame.current!);
    return () => observer.disconnect();
  }, []);

  const [first, last] = [points[0]!, points.at(-1)!];
  const values = points.map((p) => p.value);
  const [min, max] = [Math.min(...values), Math.max(...values)];
  // Start at zero unless the changes would be too small to see.
  const axis = ticks(min > 0 && min < max * 0.7 ? 0 : min, max);
  const [bottom, top] = [axis[0]!, axis.at(-1)!];
  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  const x = (p: Point) => MARGIN.left + ((p.x - first.x) / (last.x - first.x || 1)) * plotWidth;
  const y = (value: number) => MARGIN.top + ((top - value) / (top - bottom)) * plotHeight;

  // Label as many dates as fit, counting back so the latest always has one.
  const every = Math.ceil(points.length / Math.max(2, Math.floor(plotWidth / 90)));
  const labelled = points.filter((_, i) => (points.length - 1 - i) % every === 0);
  const formatAxis = axisFormat(Math.max(Math.abs(top), Math.abs(bottom)));

  const onPointerMove = (event: PointerEvent) => {
    const position = event.clientX - frame.current!.getBoundingClientRect().left;
    const distances = points.map((p) => Math.abs(x(p) - position));
    setActive(distances.indexOf(Math.min(...distances)));
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const step = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
    if (!step) return;
    event.preventDefault();
    const from = active ?? (step > 0 ? -1 : points.length);
    setActive(Math.min(points.length - 1, Math.max(0, from + step)));
  };

  const marked = active === null ? last : points[active]!;
  return (
    <div
      ref={frame}
      role="img"
      tabIndex={0}
      aria-label={`${label}: from ${format(first.value)} (${first.label}) to ${format(last.value)} (${last.label})`}
      onPointerMove={onPointerMove}
      onPointerLeave={() => setActive(null)}
      onKeyDown={onKeyDown}
      onBlur={() => setActive(null)}
      className="relative"
      style={{ height: HEIGHT }}
    >
      {width > 0 && (
        <svg
          width={width}
          height={HEIGHT}
          viewBox={`0 0 ${width} ${HEIGHT}`}
          className="absolute max-w-full text-xs"
          aria-hidden
        >
          {axis.map((tick) => (
            <g key={tick} transform={`translate(0 ${y(tick)})`}>
              <line x1={MARGIN.left} x2={width - MARGIN.right} className="stroke-line" />
              <text
                x={MARGIN.left - 8}
                dy="0.32em"
                textAnchor="end"
                className="fill-muted tabular-nums"
              >
                {formatAxis(tick)}
              </text>
            </g>
          ))}
          {labelled.map((p) => (
            <text
              key={p.label}
              x={x(p)}
              y={HEIGHT - 6}
              textAnchor={p === first ? "start" : p === last ? "end" : "middle"}
              className="fill-muted"
            >
              {p.label}
            </text>
          ))}
          {active !== null && (
            <line
              x1={x(marked)}
              x2={x(marked)}
              y1={MARGIN.top}
              y2={HEIGHT - MARGIN.bottom}
              className="stroke-muted"
            />
          )}
          <polyline
            points={points.map((p) => `${x(p)},${y(p.value)}`).join(" ")}
            fill="none"
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
            className="stroke-chart"
          />
          <circle
            cx={x(marked)}
            cy={y(marked.value)}
            r={5}
            strokeWidth={2}
            className="fill-chart stroke-surface"
          />
        </svg>
      )}
      {active !== null && (
        <div
          className="pointer-events-none absolute top-0 rounded-md border border-line bg-surface px-2.5 py-1.5 text-sm whitespace-nowrap shadow-md"
          style={
            x(marked) > width / 2 ? { right: width - x(marked) + 10 } : { left: x(marked) + 10 }
          }
        >
          <strong className="block font-semibold">{format(marked.value)}</strong>
          <span className="text-muted">{marked.label}</span>
        </div>
      )}
    </div>
  );
}
