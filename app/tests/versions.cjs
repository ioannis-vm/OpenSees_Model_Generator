/** Actual version-store UI and local API integration test. Start backend with --project-store. */
const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
(async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: process.env.OSMG_CHROMIUM_ARGS
      ? JSON.parse(process.env.OSMG_CHROMIUM_ARGS)
      : undefined,
  });
  const url = process.env.OSMG_STUDIO_URL || "http://127.0.0.1:8765/";
  const page = await browser.newPage({
    baseURL: url,
    viewport: { width: 1440, height: 1000 },
  });
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), "osmg-versions-test-"));
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url);
  const health = await (await page.request.get("/api/health")).json();
  assert.equal(
    health.project_store,
    "enabled",
    "Start the API with --project-store <sqlite-path>.",
  );
  const id = "studio-qa-" + Date.now();
  const versions = async () => {
    await page.getByRole("button", { name: "Versions", exact: true }).click();
    await page.getByRole("dialog", { name: "Version history" }).waitFor();
    await page.getByLabel("New project ID").waitFor();
  };
  const close = async () => {
    await page.getByRole("button", { name: "Close version history" }).click();
  };
  const loadCases = async () => {
    await page.getByRole("button", { name: /Load cases/ }).click();
  };
  const setLoad = async (n) => {
    await loadCases();
    await page.getByLabel("N2 FX").fill(String(n));
    await page.getByLabel("N2 FX").press("Tab");
  };
  const getHead = async () => {
    const r = await page.request.get("/api/projects/" + id);
    assert.equal(r.status(), 200);
    return r.json();
  };
  const modelLoad = (snapshot) =>
    snapshot.document.cases.find((c) => c.name === "WIND").loads[0].values[0];
  await versions();
  await page.getByLabel("New project ID").fill(id);
  await page
    .getByLabel("Revision message")
    .fill("Baseline verified cantilever model");
  await page.getByRole("button", { name: "Create from current model" }).click();
  await page
    .getByRole("dialog", { name: "Version history" })
    .getByText("Created model-only project • revision 1")
    .waitFor();
  let head = await getHead();
  assert.equal(head.revision, 1);
  assert.equal(modelLoad(head), 20000);
  assert.ok(
    !("case_name" in head.document) &&
      !("steps" in head.document) &&
      !("results" in head.document),
  );
  assert.match(head.fingerprint, /^[a-f0-9]{64}$/);
  await close();
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );
  await setLoad(25000);
  await versions();
  await page.getByRole("button", { name: "Compare current to head" }).click();
  await page.getByLabel("Model-only diff").waitFor();
  assert.match(await page.getByLabel("Model-only diff").innerText(), /25000/);
  await page.screenshot({ path: path.join(temp, "current-model-diff.png") });
  await page
    .getByLabel("Revision message")
    .fill("Increase lateral load to 25 kN");
  await page.getByRole("button", { name: "Commit current model" }).click();
  await page
    .getByRole("dialog", { name: "Version history" })
    .getByText("Committed model revision • revision 2")
    .waitFor();
  head = await getHead();
  assert.equal(head.revision, 2);
  assert.equal(modelLoad(head), 25000);
  await close();
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );

  // Simulate a separate headless editor committing its own model revision.
  const other = structuredClone(head.document);
  other.cases.find((c) => c.name === "WIND").loads[0].values[0] = 30000;
  const concurrent = await page.request.post(
    "/api/projects/" + id + "/commit",
    {
      data: {
        document: other,
        message: "Headless update to 30 kN",
        expected_revision: head.revision,
        expected_fingerprint: head.fingerprint,
      },
    },
  );
  assert.equal(concurrent.status(), 201);
  const external = await concurrent.json();
  assert.equal(external.revision, 3);
  await setLoad(27000);
  await versions();
  await page
    .getByText(/Working base r2 is not the current store head r3/)
    .waitFor();
  await page.getByLabel("Revision message").fill("Conflicting browser change");
  await page.getByRole("button", { name: "Commit current model" }).click();
  await page.getByText("Revision conflict", { exact: true }).waitFor();
  assert.match(await page.getByRole("alert").innerText(), /Expected r2/);
  assert.match(await page.getByRole("alert").innerText(), /retained/);
  head = await getHead();
  assert.equal(head.revision, 3);
  assert.equal(modelLoad(head), 30000);
  await page.screenshot({ path: path.join(temp, "revision-conflict.png") });
  await close();
  await loadCases();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "27000");
  assert.match(
    await page.getByLabel("Project save state").innerText(),
    /Unsaved changes/,
  );
  // Cancel opening head, then intentionally replace the dirty working copy.
  await versions();
  page.once("dialog", (d) => void d.dismiss());
  await page.getByRole("button", { name: "Open head", exact: true }).click();
  await page.getByText("Current working model was not replaced.").waitFor();
  await close();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "27000");
  await versions();
  page.once("dialog", (d) => void d.accept());
  await page.getByRole("button", { name: "Open head", exact: true }).click();
  await page
    .getByRole("dialog", { name: "Version history" })
    .getByText("Opened model revision 3")
    .waitFor();
  await close();
  await loadCases();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "30000");
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );

  // Historical revisions open as independent working baselines; history itself
  // stays immutable. Revert uses the current expected head and appends r4.
  await versions();
  await page.getByRole("radio", { name: "Revision 1", exact: true }).check();
  await page.getByRole("button", { name: "Open selected revision" }).click();
  await page
    .getByRole("dialog", { name: "Version history" })
    .getByText("Opened model revision 1")
    .waitFor();
  await close();
  await loadCases();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "20000");
  assert.equal((await getHead()).revision, 3);
  await versions();
  await page.getByRole("button", { name: "Open head", exact: true }).click();
  await page
    .getByRole("dialog", { name: "Version history" })
    .getByText("Opened model revision 3")
    .waitFor();
  await page.getByRole("radio", { name: "Revision 1", exact: true }).check();
  await page
    .getByLabel("Revision message")
    .fill("Restore original engineering assumptions");
  page.once("dialog", (d) => void d.accept());
  await page.getByRole("button", { name: "Revert as new revision" }).click();
  await page
    .getByRole("dialog", { name: "Version history" })
    .getByText("Restored revision 1 as new revision 4")
    .waitFor();
  head = await getHead();
  assert.equal(head.revision, 4);
  assert.equal(modelLoad(head), 20000);
  assert.equal(head.reverted_from_revision, 1);
  const history = await (
    await page.request.get("/api/projects/" + id + "/history")
  ).json();
  assert.deepEqual(
    history.revisions.map((r) => r.revision).sort((a, b) => a - b),
    [1, 2, 3, 4],
  );
  await page.getByLabel("Diff before revision").selectOption("1");
  await page.getByLabel("Diff after revision").selectOption("2");
  await page
    .getByRole("button", { name: "Compare revisions", exact: true })
    .click();
  await page.getByLabel("Model-only diff").waitFor();
  assert.match(await page.getByLabel("Model-only diff").innerText(), /25000/);
  await page.screenshot({ path: path.join(temp, "restored-history.png") });
  await close();
  await loadCases();
  assert.equal(await page.getByLabel("N2 FX").inputValue(), "20000");
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );
  // Session execution options do not dirty or create model revisions.
  await page.getByLabel("Static load steps").fill("9");
  await page.getByLabel("Static load steps").press("Tab");
  assert.equal(
    await page.getByLabel("Project save state").innerText(),
    "No unsaved changes",
  );
  assert.equal((await getHead()).revision, 4);
  assert.deepEqual(errors, []);
  await browser.close();
  console.log(
    "Project store UI: create/commit, exact diff, competing-head conflict preserves edits, open historical, append revert, model-only settings, no JS errors. Artifacts:",
    temp,
  );
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
