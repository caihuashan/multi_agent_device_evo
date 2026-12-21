import { execFile } from 'node:child_process';

const operations = {
  marsi_read: ['key', 'Read spec (hardware constraints and software API), catalog (parts, strength policy and pricing), design (programs, hardware, bill.strength limits, budget and profiles), or results.'],
  marsi_edit: ['changes', 'Validate, price and apply a JSON string of complete replacement fields: hardware, detector, camera.py (RGB, NumPy, OpenCV), car_a.py, car_b.py (Python controllers). Consult marsi_read spec for step signatures.'],
  marsi_test: ['profile', 'Spend one development simulation on a listed parcel profile. Returns status, error, silent frames, part_loads and contact peaks or a program error. Instant overload ends the trial as hardware_failure; inspect failure.'],
  marsi_submit: ['note', 'Freeze the current design for independent grading. Only once, within budget. Provide a brief rationale.'],
};

export function registerDesigner(ctx, workspaceDir, resources, valueTool) {
  const { MARSI_PYTHON: python, MARSI_BRIDGE: bridge } = process.env;
  if (!python || !bridge || Object.keys(resources.tool.diagnostics ?? {}).length)
    throw Error('Physical tasks require the trusted bridge and no Python diagnostics');
  for (const [name, [key, description]] of Object.entries(operations)) {
    ctx.tools.register(valueTool(name, description, key, (input) => new Promise((resolve, reject) => {
      if (typeof input !== 'string' || input.length > 32768) return reject(Error('Invalid designer input'));
      const child = execFile(python, ['-B', bridge, name.slice(6)], { cwd: workspaceDir },
        (error, stdout, stderr) => error ? reject(Error(stderr.slice(-500) || 'Designer call failed')) : resolve(stdout.trim()));
      child.stdin.on('error', reject);
      child.stdin.end(JSON.stringify(input));
    })));
  }
  const allowed = new Set([...Object.keys(operations), 'skill', 'res_memory',
    ...Object.keys(resources.tool.lookups), ...Object.keys(resources.subagents).map(role => `subagent_${role}`)]);
  ctx.tools.guard(exec => allowed.has(exec.name) ? undefined : 'Tool unavailable in physical design tasks');
  return allowed;
}
