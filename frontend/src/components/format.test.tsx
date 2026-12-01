import { describe, expect, it } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Answer } from "./format";
import type { Level } from "../types";

const known = new Map<string, Level>([["pat-cqrs", 2], ["trd-eventual-consistency-lag", 4]]);
const html = (text: string) => renderToStaticMarkup(<Answer text={text} known={known} onCite={() => undefined} />);

describe("Answer", () => {
  it("turns known ids into citation buttons and unknown ids into struck-through marks", () => {
    const out = html("CQRS helps [pat-cqrs] but [pat-ghost] is invented.");
    expect(out).toContain('<button class="cite"');
    expect(out).toContain(">pat-cqrs</button>");
    expect(out).toContain('<span class="cite bad"');
    expect(out).not.toContain("<button class=\"cite\" style=\"--c:var(--l2)\" title=\"Show in graph\">pat-ghost");
  });

  it("handles several ids in one bracket", () => {
    const out = html("Both apply [pat-cqrs, trd-eventual-consistency-lag].");
    expect(out.match(/class="cite"/g)).toHaveLength(2);
  });

  it("leaves bracketed text that is not an id alone", () => {
    expect(html("See [the docs] and [x].")).toContain("[the docs]");
  });

  it("never injects model output as HTML", () => {
    const out = html('<script>alert(1)</script> <img src=x onerror=alert(1)> **bold**');
    expect(out).not.toContain("<script>");
    expect(out).not.toContain("<img");
    expect(out).toContain("&lt;script&gt;");
    expect(out).toContain("<strong>bold</strong>");
  });

  it("keeps a numbered list together when the model puts blank lines between items", () => {
    const out = html("Steps:\n\n1. First\n\n2. Second\n\n3. Third");
    expect(out.match(/<ol>/g)).toHaveLength(1);
    expect(out.match(/<li>/g)).toHaveLength(3);
  });

  it("renders bullets and paragraphs", () => {
    const out = html("Intro line\n\n- one\n- two\n\nOutro");
    expect(out).toContain("<p>Intro line</p>");
    expect(out).toContain("<ul><li>one</li><li>two</li></ul>");
    expect(out).toContain("<p>Outro</p>");
  });

  it("renders partial text mid-stream without throwing", () => {
    for (const partial of ["", "[pat-", "**bol", "- ", "1.", "`code", "[pat-cqrs"]) {
      expect(() => html(partial)).not.toThrow();
    }
  });
});
