import { memo, type CSSProperties, type ReactNode } from "react";
import { LEVEL_LABEL, type Level } from "../types";

export const levelColor = (l: Level) => `var(--l${l})`;
export const levelName = (l: Level) => LEVEL_LABEL[l];

const ID = /^[a-z0-9]+(-[a-z0-9]+)+$/;

/** Small, safe markdown subset (paragraphs, lists, **bold**, `code`) with [node-id] citations
 *  turned into buttons. Nothing is injected as HTML. */
export function renderAnswer(
  text: string, known: Map<string, Level>, onCite: (id: string) => void,
): ReactNode {
  const inline = (s: string, key: string): ReactNode[] =>
    s.split(/(\*\*[^*]+\*\*|`[^`]+`|\[[^[\]]{1,200}\])/g).map((part, i) => {
      const k = `${key}-${i}`;
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) return <strong key={k}>{part.slice(2, -2)}</strong>;
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) return <code key={k}>{part.slice(1, -1)}</code>;
      if (part.startsWith("[") && part.endsWith("]")) {
        const ids = part.slice(1, -1).split(/[,;]/).map((x) => x.trim()).filter(Boolean);
        if (ids.length && ids.every((id) => ID.test(id))) {
          return ids.map((id) => {
            const level = known.get(id);
            return level ? (
              <button key={`${k}-${id}`} className="cite" style={{ "--c": levelColor(level) } as CSSProperties}
                onClick={() => onCite(id)} title="Show in graph">{id}</button>
            ) : (
              <span key={`${k}-${id}`} className="cite bad" title="Not in the retrieved graph">{id}</span>
            );
          });
        }
      }
      return part;
    });

  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const Tag = list.ordered ? "ol" : "ul";
    const idx = blocks.length;
    const items = list.items;
    blocks.push(<Tag key={`l${idx}`}>{items.map((it, i) => <li key={i}>{inline(it, `l${idx}-${i}`)}</li>)}</Tag>);
    list = null;
  };
  text.split("\n").forEach((raw, n) => {
    const line = raw.trim();
    const m = /^([-*•]|\d+[.)])\s+(.*)$/.exec(line);
    if (m) {
      const ordered = /\d/.test(m[1]);
      if (!list || list.ordered !== ordered) { flush(); list = { ordered, items: [] }; }
      list.items.push(m[2]);
    } else {
      flush();
      if (line) blocks.push(<p key={`p${n}`}>{inline(line.replace(/^#{1,6}\s+/, ""), `p${n}`)}</p>);
    }
  });
  flush();
  return blocks;
}

export const ms = (v?: number | null) => (v == null ? null : v >= 1000 ? `${(v / 1000).toFixed(1)} s` : `${Math.round(v)} ms`);

const LIST_LINE = /^\s*([-*•]|\d+[.)])\s+/;

/** Split text into paragraph groups on blank lines. A group that starts with a list marker joins
 *  the previous group when that one ends in a list item, so a loose numbered list stays one list. */
function groupBlocks(text: string): string[] {
  const groups: string[] = [];
  for (const part of text.split(/\n{2,}/)) {
    const prev = groups[groups.length - 1];
    const prevLast = prev?.split("\n").pop() ?? "";
    if (prev !== undefined && LIST_LINE.test(part) && LIST_LINE.test(prevLast)) groups[groups.length - 1] = prev + "\n" + part;
    else groups.push(part);
  }
  return groups;
}

const Block = memo(function Block({ text, known, onCite }: {
  text: string; known: Map<string, Level>; onCite: (id: string) => void;
}) {
  return <>{renderAnswer(text, known, onCite)}</>;
});

/** Renders a streaming answer. Finished paragraphs are memoized components with unchanged props,
 *  so only the last (still growing) paragraph is re-parsed as tokens arrive. */
export function Answer({ text, known, onCite }: {
  text: string; known: Map<string, Level>; onCite: (id: string) => void;
}) {
  return <>{groupBlocks(text).map((g, i) => <Block key={i} text={g} known={known} onCite={onCite} />)}</>;
}
