# Security And Privacy Notes

## Packaging Policy

The public artifact excludes:

- image datasets;
- model checkpoints and model weights;
- raw sample score caches;
- feature/reference caches;
- long logs and run directories;
- local machine paths;
- private access material.

Report manifests copied from the research workspace were redacted to use
`<SOURCE_PROJECT_ROOT>`, `<DATA_ROOT>`, `<RUN_ROOT>`, and `<OUTPUT_DIR>`
placeholders.

## Scan Status

Last scan: 2026-06-03.

Result: no hits.

The final scan checked text files for local user-home paths, user run roots,
dataset-root paths, GPU-selector literals, shell-access markers, credential
keywords, experiment-tracking names, and email-shaped strings. Binary figure
exports and the Git database were excluded from the text scan.

Expected benign policy files:

- `.gitignore` contains patterns that exclude local configuration, credential
  material, model weights, run directories, and experiment-tracking folders.

Refresh this scan after any new file is added.
