#!/usr/bin/env python3
"""Copy the agent's tool list and system prompt out of the Kotlin source.

The app is the single source of truth. This script reads PdfAgentTools.kt and
PdfAgent.kt and writes tools.json and system_prompt.txt next to itself, so the
eval always tests what the app really sends to the model.

Run it after every change to a tool description or to the system prompt:

    python3 export_spec.py
"""
import json
import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent / "android" / "agent"

TOKEN = re.compile(r'''
    (?P<string>"(?:\\.|[^"\\])*")
  | (?P<number>-?\d+(?:\.\d+)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>[(){},+;.])
  | (?P<skip>\s+|//[^\n]*)
''', re.VERBOSE)


def tokenize(text):
    tokens, pos = [], 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise SystemExit(f"export_spec: cannot read Kotlin near: {text[pos:pos + 40]!r}")
        pos = m.end()
        if m.lastgroup != "skip":
            tokens.append((m.lastgroup, m.group()))
    return tokens


class Parser:
    """Reads only the small DSL used in PdfAgentTools.kt: ToolSpec, objectSchema, prop, put."""

    def __init__(self, tokens, constants):
        self.t, self.i, self.constants = tokens, 0, constants

    def peek(self, offset=0):
        return self.t[self.i + offset] if self.i + offset < len(self.t) else ("end", "")

    def take(self, value=None):
        kind, text = self.peek()
        if value is not None and text != value:
            raise SystemExit(f"export_spec: expected {value!r} but found {text!r} (token {self.i})")
        self.i += 1
        return kind, text

    def string_expr(self):
        """A string, a constant, or strings joined with +."""
        parts = []
        while True:
            kind, text = self.take()
            if kind == "string":
                parts.append(json.loads(text))  # Kotlin and JSON agree on the escapes used here
            elif kind == "ident" and text in self.constants:
                parts.append(self.constants[text])
            else:
                raise SystemExit(f"export_spec: expected a string, found {text!r}")
            if self.peek()[1] != "+":
                return "".join(parts)
            self.take("+")

    def string_list(self):
        _, name = self.take()
        self.take("(")
        items = []
        if name == "listOf":
            while self.peek()[1] != ")":
                items.append(self.string_expr())
                if self.peek()[1] == ",":
                    self.take(",")
        elif name != "emptyList":
            raise SystemExit(f"export_spec: expected listOf or emptyList, found {name!r}")
        self.take(")")
        return items

    def schema(self):
        self.take("objectSchema")
        self.take("(")
        required = self.string_list()
        self.take(")")
        out = {"type": "object", "properties": {}, "required": required}
        if self.peek()[1] == "{":
            self.block(out["properties"], inside_schema=True)
        return out

    def block(self, target, inside_schema=False):
        self.take("{")
        while self.peek()[1] != "}":
            _, word = self.take()
            if word == ";":
                continue
            self.take("(")
            if word == "prop" and inside_schema:
                name = self.string_expr(); self.take(",")
                kind = self.string_expr(); self.take(",")
                prop = {"type": kind, "description": self.string_expr()}
                self.take(")")
                if self.peek()[1] == "{":
                    self.block(prop)
                target[name] = prop
            elif word == "put":
                key = self.string_expr(); self.take(",")
                target[key] = self.value()
                self.take(")")
            else:
                raise SystemExit(f"export_spec: unexpected {word!r} inside a schema block")
        self.take("}")

    def value(self):
        kind, text = self.peek()
        if kind == "number":
            self.take()
            return float(text) if "." in text else int(text)
        if text == "objectSchema":
            return self.schema()
        if text == "buildJsonObject":
            self.take()
            out = {}
            self.block(out)
            return out
        if text == "JsonArray":  # JsonArray(listOf("a", "b").map { JsonPrimitive(it) })
            self.take(); self.take("(")
            items = self.string_list()
            self.take("."); self.take("map"); self.take("{")
            while self.peek()[1] != "}":
                self.take()
            self.take("}"); self.take(")")
            return items
        return self.string_expr()

    def tools(self):
        out = []
        while self.peek()[1] == "ToolSpec":
            self.take(); self.take("(")
            name = self.string_expr(); self.take(",")
            description = self.string_expr(); self.take(",")
            parameters = self.schema()
            self.take(")")
            out.append({"name": name, "description": description, "parameters": parameters})
            if self.peek()[1] == ",":
                self.take(",")
        return out


def export():
    tools_src = (AGENT_DIR / "PdfAgentTools.kt").read_text(encoding="utf-8")
    constants = {
        name: json.loads(value)
        for name, value in re.findall(r'const val (\w+)\s*=\s*("(?:\\.|[^"\\])*")', tools_src)
    }
    start = tools_src.index("val all: List<ToolSpec> = listOf(") + len("val all: List<ToolSpec> = listOf(")
    end = tools_src.index("fun find(name: String)")
    tools = Parser(tokenize(tools_src[start:end].rstrip().rstrip(")")), constants).tools()

    declared = tools_src[start:end].count("ToolSpec(")
    if len(tools) != declared:
        raise SystemExit(f"export_spec: read {len(tools)} tools but the Kotlin file declares {declared}")

    agent_src = (AGENT_DIR / "PdfAgent.kt").read_text(encoding="utf-8")
    m = re.search(r'val SYSTEM_PROMPT = """\n(.*?)"""\.trimIndent\(\)', agent_src, re.DOTALL)
    if not m:
        raise SystemExit("export_spec: SYSTEM_PROMPT not found in PdfAgent.kt")
    prompt = textwrap.dedent(m.group(1)).strip()

    (HERE / "tools.json").write_text(json.dumps(tools, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (HERE / "system_prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    return tools, prompt


if __name__ == "__main__":
    tools, prompt = export()
    print(f"Wrote tools.json ({len(tools)} tools) and system_prompt.txt ({len(prompt.split())} words)")
    if "-v" in sys.argv:
        for tool in tools:
            print(" ", tool["name"], sorted(tool["parameters"]["properties"]))
