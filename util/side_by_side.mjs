/**
 * MyST Side-by-Side Plugin
 * 
 * This plugin adds a directive that transforms notebook cell references
 * into a side-by-side layout showing code on the left and output on the right.
 */

import fs from 'node:fs';
import path from 'node:path';

/**
 * Remove leading # from cell ID if present.
 * @param {string} id - Cell ID that might have a leading #
 * @returns {string} Cell ID without leading #
 */
function normalizeId(id) {
  return id.startsWith('#') ? id.substring(1) : id;
}

const plugin = {
  name: 'myst-side-by-side',
  directives: [
    {
      name: 'side-by-side',
      doc: 'Display external notebook cells side by side with code on left and output on right',
      arg: {
        type: String,
        required: true,
        doc: 'The reference ID of the notebook cell to embed (e.g., #cell-id)'
      },
      options: {
        caption: {
          type: 'myst',
          doc: 'Caption for the figure'
        },
        label: {
          type: String,
          doc: 'label to reference the figure later'
        },
        code: {
          type: String,
          doc: 'File (relative to the document) shown instead of the cell source'
        },
        extra: {
          type: String,
          doc: 'Cell whose output is shown as a further panel below the output'
        },
        'hide-code': {
          type: Boolean,
          doc: 'Show only the output, with the caption beside it'
        }
      },
      body: {
        type: 'myst',
        doc: 'Caption text (alternative to caption option)'
      },
      run(data, vfile) {
        // Extract and normalize the cell ID from directive arguments
        const rawId = data.arg || '';
        let id = normalizeId(rawId);
        
        // Extract caption from directive body if present
        let captionNodes = [];
        if (data.body && data.body.length > 0) {
          captionNodes = data.body;
        }
        
        // Get caption from options if provided (takes precedence)
        if (data.options?.caption) {
          captionNodes = data.options.caption;
        }
        
        // console.log(data.options?.label)
        const label = data.options?.label ?? "fig-".concat(id)

        // Create the nested container structure matching the reference:
        // Outer figure container with two nested figure subcontainers
        // According to MyST embed transform code, embed nodes need source.label
        // Code panel: the cell source, or a file read by the cell (e.g. YAML)
        let codeNode = {
          type: 'embed',
          source: { label: id },
          'remove-output': true,
          'remove-input': false,
          children: []
        };
        if (data.options?.code) {
          const file = path.resolve(path.dirname(vfile.path), data.options.code);
          const lang = { '.yml': 'yaml', '.yaml': 'yaml' }[path.extname(file)] ?? path.extname(file).slice(1);
          codeNode = { type: 'code', lang, value: fs.readFileSync(file, 'utf8').trimEnd() };
        }

        const outerChildren = [
          // Left side - Code only in a figure container
          {
            type: 'container',
            kind: 'figure',
            subcontainer: true,
            label: label.concat("-code"),
            children: [
              {
                type: 'card',
                children: [codeNode]
              }
            ]
          },
          // Right side - Output only in a figure container
          {
            type: 'container',
            kind: 'figure',
            subcontainer: true,
            label: label.concat("-output"),
            children: [
              {
                type: 'embed',
                source: {
                  label: id
                },
                'remove-output': false,
                'remove-input': true,
                children: []
              }
            ]
          }
        ];
        
        // Output only: empty the code panel (a figure with a single
        // subfigure would not be exported through subpar.grid)
        if (data.options?.['hide-code']) {
          outerChildren[0].children = [{ type: 'code', value: '' }];
        }

        // Optional further output panel (output of another cell)
        if (data.options?.extra) {
          outerChildren.push({
            type: 'container',
            kind: 'figure',
            subcontainer: true,
            label: label.concat("-extra"),
            children: [
              {
                type: 'embed',
                source: { label: normalizeId(data.options.extra) },
                'remove-output': false,
                'remove-input': true,
                children: []
              }
            ]
          });
        }

        // Add caption if present
        if (captionNodes.length > 0) {
          outerChildren.push({
            type: 'caption',
            children: captionNodes
          });
        }
        
        // Return the outer figure container
        return [
          {
            type: 'container',
            kind: 'figure',
            label: label,
            identifier: label,
            children: outerChildren
          }
        ];
      }
    }
  ]
};

export default plugin;
