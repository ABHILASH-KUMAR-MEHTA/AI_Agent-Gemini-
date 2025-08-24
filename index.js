// index.js (ESM)
// Run with: node index.js
// Prereqs:
//   npm i @google/generative-ai dotenv readline-sync
// .env must contain: GOOGLE_API_KEY=your_key

import readlineSync from 'readline-sync';
import { exec } from 'child_process';
import { promisify } from 'util';
import os from 'os';
import fs from 'fs';
import path from 'path';
import { GoogleGenerativeAI } from '@google/generative-ai';
import dotenv from 'dotenv';
import fetch from 'node-fetch';

globalThis.fetch = fetch;

dotenv.config();

const genAI = new GoogleGenerativeAI(process.env.GOOGLE_API_KEY);
const model = genAI.getGenerativeModel({ model: 'gemini-2.0-flash-exp' });
// You can try: "gemini-1.5-pro" or "gemini-2.0-flash-exp" if enabled on your key

const asyncExecute = promisify(exec);
const platform = os.platform();
const History = [];

// --- small sleep helper ---
function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

/**
 * TOOL: executeCommand
 * Supports:
 *  - WRITE_RAW::path::file contents  => writes raw UTF-8 content directly to disk
 *  - Any other string => executed as a shell command (PowerShell/CMD/bash depending on OS)
 */
async function executeCommand({ command }) {
  try {
    if (typeof command !== 'string') {
      return 'Error: command must be a string';
    }

    // RAW write (safe, multi-line, no escaping issues)
    if (command.startsWith('WRITE_RAW::')) {
      const parts = command.split('::');
      if (parts.length < 3) {
        return 'Error: WRITE_RAW wrapper malformed. Expected WRITE_RAW::path::content';
      }

      const filePath = parts[1];
      const fileContent = parts.slice(2).join('::');
      try {
        const fullPath = path.resolve(filePath);
        const dir = path.dirname(fullPath);
        fs.mkdirSync(dir, { recursive: true });
        fs.writeFileSync(fullPath, fileContent, { encoding: 'utf8' });
        return `Success: wrote file ${fullPath}`;
      } catch (err) {
        return `Error: failed to write file ${filePath} -> ${
          err.message || String(err)
        }`;
      }
    }

    // Otherwise: run as shell command
    const { stdout, stderr } = await asyncExecute(command);
    if (stderr && stderr.trim() !== '') {
      return `Success (stderr): ${stderr}\nStdout: ${stdout || ''}`;
    }
    return `Success: ${stdout || ''}`; // normalize success
  } catch (error) {
    if (error && error.stderr) return `Error: ${error.stderr}`;
    if (error && error.message) return `Error: ${error.message}`;
    return `Error: ${String(error)}`;
  }
}

// --- Gemini function declaration for the tool ---
const executeCommandDeclaration = {
  name: 'executeCommand',
  description:
    'Execute a single terminal/shell command or write a file. For file writes, use WRITE_RAW::path::content.',
  parameters: {
    type: 'OBJECT',
    properties: {
      command: {
        type: 'STRING',
        description:
          'Single shell command (e.g., "mkdir myapp") or "WRITE_RAW::<path>::<content>" to write a file.',
      },
    },
    required: ['command'],
  },
};

// --- helper: locate a functionCall in parts ---
function findFunctionCallFromResponse(result) {
  const cands = result?.response?.candidates || [];
  for (const cand of cands) {
    const parts = cand?.content?.parts || [];
    for (const p of parts) {
      if (p.functionCall) return p.functionCall;
    }
  }
  return null;
}

// --- helper: get the latest text from response ---
function getTextFromResponse(result) {
  const cands = result?.response?.candidates || [];
  for (const cand of cands) {
    const parts = cand?.content?.parts || [];
    for (const p of parts) {
      if (p.text) return p.text;
    }
  }
  return '';
}

// --- the main agent loop ---
async function runAgent(userProblem) {
  History.push({ role: 'user', parts: [{ text: userProblem }] });

  // retry/backoff for transient errors (e.g., 429)
  const maxOuterLoops = 50; // safety cap so it doesn't loop forever
  for (let step = 0; step < maxOuterLoops; step++) {
    let result;
    let retries = 0;
    const maxRetries = 5;
    const baseDelay = 1500;

    while (true) {
      try {
        result = await model.generateContent({
          contents: History,
          tools: [{ functionDeclarations: [executeCommandDeclaration] }],
          systemInstruction: `
You are an expert AI agent that builds complete **frontend web apps** on demand.

OS: ${platform}

## Core Rules
- You operate **strictly one command at a time** using the tool "executeCommand".
- For **any file write**, you MUST use this raw wrapper:
    WRITE_RAW::<path-to-file>::<full-raw-file-contents>
  This avoids escaping/quoting issues and writes exact UTF-8 content.
- Prefer **portable commands**. On Windows, use:
    - "dir" to list, "type <path>" to read files.
- Validate after each step (e.g., list folder or read files).
- Keep paths simple (no spaces) unless necessary.

## Default Project Plan (unless user requests otherwise)
1) mkdir "<project-name>"
2) dir
3) WRITE files:
   - index.html (Bootstrap included via CDN)
   - style.css
   - app.js
4) Validate with "type" (Windows) or "cat" (Unix) on each file.
5) Provide a plain-text final summary.

## Quality Bar for "Todo App" (HTML/CSS/Bootstrap/JS)
- index.html:
  - Include Bootstrap 5 via CDN.
  - Clean layout: container, responsive card.
  - Input + "Add" button, task list, filter (All/Active/Completed), counters.
- app.js:
  - Add tasks, toggle complete, delete, edit in place.
  - Persist tasks in localStorage.
  - Filtering by status; simple search optional.
- style.css:
  - Minimal custom styles to complement Bootstrap.

## Final Step (mandatory)
- Return a **plain text** summary like:
  Summary: Created "<project-name>" with index.html, style.css, app.js; validated file contents and structure.`,
        });
        break; // success
      } catch (err) {
        const msg = err?.message || String(err);
        if (/quota|rate|429/i.test(msg) && retries < maxRetries) {
          const delay = baseDelay * Math.pow(2, retries);
          await sleep(delay);
          retries++;
          continue;
        }
        // Record and stop on non-retryable errors
        History.push({
          role: 'model',
          parts: [{ text: `Error generating content: ${msg}` }],
        });
        console.error('AI generation error:', msg);
        return;
      }
    }

    // Did the model request a tool call?
    const fnCall = findFunctionCallFromResponse(result);
    if (fnCall) {
      // Log what it's about to do
      console.log(
        `\n🔧 Tool call: ${fnCall.name}(${JSON.stringify(fnCall.args)})`
      );

      // Execute our tool
      const toolFn = { executeCommand }[fnCall.name];
      if (!toolFn) {
        const txt = `Error: requested tool "${fnCall.name}" not implemented`;
        History.push({ role: 'model', parts: [{ text: txt }] });
        console.error(txt);
        break;
      }

      const toolResult = await toolFn(fnCall.args || {});
      console.log(`📝 Tool result:\n${toolResult}`);

      // Append functionCall and functionResponse to the conversation
      History.push({ role: 'model', parts: [{ functionCall: fnCall }] });
      History.push({
        role: 'tool',
        parts: [
          {
            functionResponse: {
              name: fnCall.name,
              response: { result: toolResult },
            },
          },
        ],
      });

      // Continue the loop so the model can validate and plan next step
      continue;
    }

    // Otherwise: likely a final text response
    const text = getTextFromResponse(result);
    if (text) {
      console.log(`\n🤖 AI:\n${text}\n`);
      History.push({ role: 'model', parts: [{ text }] });
    } else {
      console.log('\n⚠️ No text in response.\n');
    }
    break; // stop after summary
  }
}

async function main() {
  console.log("I am a cursor: let's create a website");
  console.log('Type "exit" to quit.');
  while (true) {
    const userProblem = readlineSync.question('Ask me anything--> ');
    if (userProblem.trim().toLowerCase() === 'exit') break;
    try {
      await runAgent(userProblem);
    } catch (err) {
      console.error('Error in runAgent:', err);
    }
  }
}

main().catch((err) => {
  console.error('Fatal error:', err);
  process.exit(1);
});
