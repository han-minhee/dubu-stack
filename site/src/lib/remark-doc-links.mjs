import { visit } from 'unist-util-visit';

/**
 * Strips any leading top-level H1 (rendered by DocsLayout) and wraps
 * markdown tables in an accessible scrollable region.
 */
export function remarkDocLinks() {
  return (tree) => {
    if (
      Array.isArray(tree.children) &&
      tree.children[0]?.type === 'heading' &&
      tree.children[0]?.depth === 1
    ) {
      tree.children.shift();
    }

    visit(tree, 'table', (node, index, parent) => {
      if (!parent || typeof index !== 'number') return;
      parent.children.splice(
        index,
        1,
        {
          type: 'html',
          value: '<div tabindex="0" role="region" aria-label="Scrollable reference table" class="table-wrapper">',
        },
        node,
        {
          type: 'html',
          value: '</div>',
        },
      );
      return index + 3;
    });
  };
}
