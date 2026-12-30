const assert = require("node:assert/strict");
const { once } = require("node:events");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const { Backend, findPort } = require("./backend.cjs");

/** A stand-in for the Python interpreter: a node script that gets the same arguments. */
function fakePython(body) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "collabchat-test-"));
  const python = path.join(dir, "python");
  fs.writeFileSync(python, `#!${process.execPath}\n${body}`, { mode: 0o755 });
  return { python, cwd: dir, logFile: path.join(dir, "logs", "backend.log") };
}

const SERVER = `
const port = Number(process.argv[process.argv.indexOf("--port") + 1]);
require("node:http").createServer((req, res) => {
  if (req.url === "/die") process.exit(3);
  res.end(JSON.stringify({ status: "ok", backend_port: port }));
}).listen(port, "127.0.0.1");`;

const notExpected = () => assert.fail("not a crash");

test("findPort avoids a port that is in use", async (t) => {
  const busy = net.createServer().listen(0, "127.0.0.1");
  t.after(() => busy.close());
  await once(busy, "listening");
  const taken = busy.address().port;
  assert.notEqual(await findPort(taken), taken);
});

test("start waits for the service and stop ends it without a crash report", async () => {
  const backend = new Backend({ ...fakePython(SERVER), onCrash: notExpected });
  await backend.start();
  assert.equal((await backend.request("/api/health")).status, "ok");
  await backend.stop();
  assert.equal(backend.child, null);
});

test("a crash after start is reported", async () => {
  const code = await new Promise((resolve, reject) => {
    const backend = new Backend({ ...fakePython(SERVER), onCrash: resolve });
    backend.start().then(() => backend.request("/die").catch(() => undefined), reject);
  });
  assert.equal(code, 3);
});

test("start fails at once when the service exits or is missing", async () => {
  const exits = new Backend({ ...fakePython("process.exit(7)"), onCrash: notExpected });
  await assert.rejects(exits.start(), /code 7/);
  const missing = new Backend({ ...fakePython(""), python: "/nonexistent/python", onCrash: notExpected });
  await assert.rejects(missing.start(), /ENOENT/);
  await missing.stop();
});

test("stop kills a service that ignores SIGTERM", async () => {
  const stubborn = fakePython(`process.on("SIGTERM", () => {});${SERVER}`);
  const backend = new Backend({ ...stubborn, onCrash: notExpected });
  await backend.start();
  await backend.stop(200);
  assert.equal(backend.child, null);
});
