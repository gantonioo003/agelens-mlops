// Keep disclosure state by event, not by table position, when Dash replaces the rows.
(() => {
  const opened = new Set();
  const selector = '#events-panel summary[aria-controls]';
  document.addEventListener('click', event => {
    const summary = event.target.closest?.(selector);
    if (!summary) return;
    event.preventDefault();
    const id = summary.getAttribute('aria-controls');
    if (opened.has(id)) opened.delete(id);
    else opened.add(id);
    summary.parentElement.open = opened.has(id);
  });
  const sync = () => {
    document.querySelectorAll(selector).forEach(summary => {
      const open = opened.has(summary.getAttribute('aria-controls'));
      if (summary.parentElement.open !== open) summary.parentElement.open = open;
    });
  };
  new MutationObserver(sync).observe(document.documentElement,
    {subtree: true, childList: true, attributes: true, attributeFilter: ['open']});
})();
