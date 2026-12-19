import type { Point } from "./chart";

interface Props {
  points: Point[];
  format: (value: number) => string;
  label: string;
}

/** Horizontal bars, so long category names stay readable. Every bar carries its value. */
export function BarChart({ points, format, label }: Props) {
  const values = points.map((p) => p.value);
  const low = Math.min(0, ...values);
  const span = Math.max(0, ...values) - low || 1;
  const zero = (-low / span) * 100;

  return (
    <ul aria-label={label} className="space-y-1.5">
      {points.map(({ label: name, value }) => {
        const width = (Math.abs(value) / span) * 100;
        const start = value < 0 ? zero - width : zero;
        return (
          <li
            key={name}
            title={`${name}: ${format(value)}`}
            className="group grid grid-cols-[minmax(4rem,30%)_1fr] items-center gap-3 text-sm"
          >
            <span className="truncate text-right text-muted">{name}</span>
            {/* The right padding keeps room for the value beside the longest bar. */}
            <span className="block pr-24">
              <span className="relative block h-5">
                <span
                  className={`absolute inset-y-0 bg-chart group-hover:brightness-110 ${value < 0 ? "rounded-l" : "rounded-r"}`}
                  style={{ left: `${start}%`, width: `max(${width}%, 1px)` }}
                />
                <span
                  className="absolute pl-2 leading-5 whitespace-nowrap tabular-nums"
                  style={{ left: `${start + width}%` }}
                >
                  {format(value)}
                </span>
              </span>
            </span>
          </li>
        );
      })}
    </ul>
  );
}
