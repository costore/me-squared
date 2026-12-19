// Optional local Khronos conformance check. Nothing leaves the machine.
const fs = require('fs');
const validator = require('../.tools/validate/node_modules/gltf-validator');
const source = process.argv[2] || 'outputs/digital_human.glb';
const out = process.argv[3] || 'reports/khronos.json';
validator.validateBytes(new Uint8Array(fs.readFileSync(source)), { maxIssues: 80 }).then(report => {
    fs.writeFileSync(out, JSON.stringify(report, null, 2));
    const {numErrors,numWarnings,numInfos} = report.issues;
    console.log({numErrors,numWarnings,numInfos});
    console.log(report.issues.messages.slice(0,4));
    if (numErrors > 0) process.exitCode = 1;
});
