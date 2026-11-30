import { jest } from '@jest/globals';

/**
 * jsdom has no layout: makes the eval-runs table show `visibleWidth` px, with its header cells side by
 * side at `columnWidth` px each, shifted left by the table's scroll offset. Restore with
 * `jest.restoreAllMocks()`.
 */
export const mockEvalRunsHeaderCellLayout = ({
  visibleWidth,
  columnWidth,
}: {
  visibleWidth: number;
  columnWidth: number;
}) => {
  const rect = (left: number, width: number) =>
    ({ left, right: left + width, width, top: 0, bottom: 0, height: 0, x: left, y: 0 }) as DOMRect;
  // Other tests spy on these via HTMLElement.prototype, which would shadow an Element.prototype spy.
  jest.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockImplementation(function (this: HTMLElement) {
    return this.getAttribute('role') === 'table' ? visibleWidth : 0;
  });
  jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const scroller = this.closest('[role="table"]');
    if (this.getAttribute('role') !== 'columnheader' || !scroller) {
      return rect(0, this.getAttribute('role') === 'table' ? visibleWidth : 0);
    }
    const index = Array.from(scroller.querySelectorAll('[role="columnheader"]')).indexOf(this);
    return rect(index * columnWidth - scroller.scrollLeft, columnWidth);
  });
};
