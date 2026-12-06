import { Plugin } from "@opencode/plugin"
import { readFile, mkdir, writeFile } from "node:fs/promises"
import path from "node:path"
import os from "node:os"

type StudioConfig = {
  baseUrl: string
  apiKeyFile: string
}

type CreateInput = {
  prompt: string
  document_type?: "fictional_id" | "certificate" | "document"
  quality?: "draft" | "standard"
  exact_fields?: Record<string, string>
  layout_reference_path?: string
  portrait_reference_path?: string
  refine?: boolean
}

const configPath = process.env.DOCUMENT_STUDIO_CONFIG || path.join(
  os.homedir(), ".config", "opencode", "document-studio.json",
)

async function settings(): Promise<{ config: StudioConfig; key: string }> {
  const config = JSON.parse(await readFile(configPath, "utf8")) as StudioConfig
  if (!config.baseUrl || !config.apiKeyFile) {
    throw new Error(`Set baseUrl and apiKeyFile in ${configPath}`)
  }
  const url = new URL(config.baseUrl)
  if (url.protocol !== "https:" && !["localhost", "127.0.0.1"].includes(url.hostname)) {
    throw new Error("The studio URL must use HTTPS unless it points to localhost.")
  }
  const key = (await readFile(config.apiKeyFile, "utf8")).trim()
  if (key.length < 24) throw new Error("The studio key file is missing or too short.")
  return { config, key }
}

function localPath(inputPath: string, workspace: string): string {
  const absolute = path.resolve(workspace, inputPath)
  const relative = path.relative(path.resolve(workspace), absolute)
  if (relative.startsWith("..") || path.isAbsolute(relative)) {
    throw new Error("Reference image paths must stay inside the current OpenCode workspace.")
  }
  return absolute
}

async function addImage(form: FormData, field: string, inputPath: string | undefined, workspace: string) {
  if (!inputPath) return
  const filePath = localPath(inputPath, workspace)
  const ext = path.extname(filePath).toLowerCase()
  const mime = ext === ".png" ? "image/png" : ext === ".webp" ? "image/webp" : ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : ""
  if (!mime) throw new Error(`${field} must be a PNG, JPEG, or WebP image.`)
  const bytes = await readFile(filePath)
  if (bytes.byteLength > 12 * 1024 * 1024) throw new Error(`${field} is larger than 12 MB.`)
  form.append(field, new Blob([bytes], { type: mime }), path.basename(filePath))
}

async function api(pathname: string, key: string, init?: RequestInit): Promise<Response> {
  return fetch(new URL(pathname, (await settings()).config.baseUrl), {
    ...init,
    headers: { ...(init?.headers || {}), Authorization: `Bearer ${key}` },
  })
}

export default Plugin.define({
  id: "fictional-document-studio",
  async setup(ctx) {
    await ctx.tool.transform((editor) => {
      editor.add({
        name: "create_fictional_document",
        description: "Queue a fictional prop ID, certificate, or document artwork job on the user's Kaggle studio. Every final PNG is permanently watermarked FICTIONAL • SAMPLE • NOT VALID. Use only invented sample details, never reproduce a real issuer or credential. Reference image paths are relative to the current workspace.",
        input: {
          type: "object",
          properties: {
            prompt: { type: "string", description: "Art direction for a fictional document design; keep exact text in exact_fields." },
            document_type: { type: "string", enum: ["fictional_id", "certificate", "document"], description: "The fictional prop layout." },
            quality: { type: "string", enum: ["draft", "standard"], description: "Draft is faster; standard has a larger canvas." },
            exact_fields: {
              type: "object",
              description: "Exact fictional text to lay out with Pillow. Allowed keys: name, title, organization, issued, valid_until, reference_code, description.",
              properties: {
                name: { type: "string" }, title: { type: "string" }, organization: { type: "string" },
                issued: { type: "string" }, valid_until: { type: "string" }, reference_code: { type: "string" }, description: { type: "string" },
              },
              additionalProperties: false,
            },
            layout_reference_path: { type: "string", description: "Optional relative path to a visual layout reference image in the workspace." },
            portrait_reference_path: { type: "string", description: "Optional relative path to a fictional portrait image in the workspace." },
            refine: { type: "boolean", description: "Run Qwen-Image-Edit-2511 after initial Qwen-Image-2512 generation; defaults to true." },
          },
          required: ["prompt"],
          additionalProperties: false,
        },
        async execute(rawInput) {
          const input = rawInput as CreateInput
          const { key } = await settings()
          const form = new FormData()
          form.set("prompt", input.prompt)
          form.set("document_type", input.document_type || "fictional_id")
          form.set("quality", input.quality || "standard")
          form.set("steps", "16")
          form.set("exact_fields", JSON.stringify(input.exact_fields || {}))
          form.set("refine", input.refine === false ? "false" : "true")
          await addImage(form, "layout_reference", input.layout_reference_path, ctx.location.directory)
          await addImage(form, "portrait_reference", input.portrait_reference_path, ctx.location.directory)
          const response = await api("/api/jobs", key, { method: "POST", body: form })
          const result = await response.json() as { job_id?: string; detail?: string; message?: string }
          if (!response.ok || !result.job_id) throw new Error(result.detail || `Studio returned HTTP ${response.status}`)
          return { content: `Queued fictional design job ${result.job_id}. Call check_fictional_document with that job_id until status is complete. The final image will always have a permanent FICTIONAL • SAMPLE • NOT VALID watermark.` }
        },
      })

      editor.add({
        name: "check_fictional_document",
        description: "Check a fictional document studio job. When complete, download its watermarked PNG into generated_docs/ in the current workspace and return the full path.",
        input: {
          type: "object",
          properties: { job_id: { type: "string", description: "The job_id returned by create_fictional_document." } },
          required: ["job_id"],
          additionalProperties: false,
        },
        async execute(rawInput) {
          const { job_id } = rawInput as { job_id: string }
          if (!/^[a-f0-9]{12}$/.test(job_id)) throw new Error("Invalid job id.")
          const { key } = await settings()
          const statusResponse = await api(`/api/jobs/${job_id}`, key)
          const status = await statusResponse.json() as { status?: string; stage?: string; progress?: number; error?: string; elapsed_seconds?: number }
          if (!statusResponse.ok) throw new Error(status.error || `Studio returned HTTP ${statusResponse.status}`)
          if (status.status === "failed") throw new Error(status.error || "The design job failed.")
          if (status.status !== "complete") return { content: `Job ${job_id}: ${status.stage || status.status} (${status.progress || 0}%). Check again in a few seconds.` }
          const imageResponse = await api(`/api/jobs/${job_id}/result`, key)
          if (!imageResponse.ok) throw new Error(`Image download returned HTTP ${imageResponse.status}`)
          const outputDir = path.join(ctx.location.directory, "generated_docs")
          await mkdir(outputDir, { recursive: true })
          const output = path.join(outputDir, `fictional-sample-${job_id}.png`)
          await writeFile(output, new Uint8Array(await imageResponse.arrayBuffer()))
          return { content: `Finished in ${status.elapsed_seconds ?? "an unknown number of"} seconds. Watermarked PNG saved at: ${output}` }
        },
      })
    })
  },
})
