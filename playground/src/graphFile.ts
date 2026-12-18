// Reading and writing saved graphs. Where the browser has the File System Access API (Chrome,
// Edge) the composer keeps a handle to the file it opened or last saved, so Save writes back in
// place; elsewhere Save downloads a copy and Open uses a file input.
//
// Autosave keeps the latest graph in localStorage, so a reload or crash does not lose work.

// The File System Access API is not in TypeScript's DOM library yet; these are the parts used here.
interface WritableFileStream {
  write(data: string): Promise<void>;
  close(): Promise<void>;
}
interface GraphFileHandle {
  readonly name: string;
  getFile(): Promise<File>;
  createWritable(): Promise<WritableFileStream>;
}
interface PickerOptions {
  suggestedName?: string;
  types?: { description: string; accept: Record<string, string[]> }[];
}
interface FileSystemAccessWindow {
  showSaveFilePicker?: (options: PickerOptions) => Promise<GraphFileHandle>;
  showOpenFilePicker?: (options: PickerOptions) => Promise<GraphFileHandle[]>;
}

const fsa = (): FileSystemAccessWindow => window as Window & FileSystemAccessWindow;
const PICKER_TYPES = [{ description: "Saved graph", accept: { "application/json": [".graph.json", ".json"] } }];

/** The user closed a picker without choosing: not an error worth showing. */
export const isPickerCancel = (e: unknown): boolean => e instanceof DOMException && e.name === "AbortError";

export interface Saved {
  /** File name shown in the toolbar. */
  name: string;
  /** Where Save writes next time; absent when the browser could only download. */
  handle?: GraphFileHandle;
}

async function writeTo(handle: GraphFileHandle, text: string): Promise<void> {
  const out = await handle.createWritable();
  await out.write(text);
  await out.close();
}

function download(text: string, name: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/** Save `text`: in place when `handle` is given, otherwise ask where (or download). */
export async function saveGraphFile(text: string, suggestedName: string, handle?: GraphFileHandle): Promise<Saved> {
  if (handle) {
    await writeTo(handle, text);
    return { name: handle.name, handle };
  }
  const pick = fsa().showSaveFilePicker;
  if (pick) {
    const chosen = await pick({ suggestedName, types: PICKER_TYPES });
    await writeTo(chosen, text);
    return { name: chosen.name, handle: chosen };
  }
  download(text, suggestedName);
  return { name: suggestedName };
}

function pickWithInput(): Promise<File> {
  return new Promise((resolve, reject) => {
    const input = document.createElement("input");
    input.type = "file";
    input.accept = ".json,application/json";
    input.onchange = () => {
      const file = input.files?.[0];
      if (file) resolve(file);
      else reject(new DOMException("no file chosen", "AbortError"));
    };
    input.oncancel = () => reject(new DOMException("no file chosen", "AbortError"));
    input.click();
  });
}

/** Ask for a saved graph and return its text. */
export async function openGraphFile(): Promise<Saved & { text: string }> {
  const pick = fsa().showOpenFilePicker;
  if (pick) {
    const [handle] = await pick({ types: PICKER_TYPES });
    if (!handle) throw new DOMException("no file chosen", "AbortError");
    const file = await handle.getFile();
    return { name: handle.name, handle, text: await file.text() };
  }
  const file = await pickWithInput();
  return { name: file.name, text: await file.text() };
}

const AUTOSAVE_KEY = "intraspatial.composer.autosave";

export function writeAutosave(text: string): void {
  try {
    localStorage.setItem(AUTOSAVE_KEY, text);
  } catch {
    // Storage full or disabled: autosave is a convenience, so carry on without it.
  }
}

export function readAutosave(): string | null {
  try {
    return localStorage.getItem(AUTOSAVE_KEY);
  } catch {
    return null;
  }
}
