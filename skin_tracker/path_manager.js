// The existing Viser TextInput transports commands; no new websocket or store.
(() => {
  if (window.__skinPathManagerEventsInstalled) return;
  window.__skinPathManagerEventsInstalled = true;
  const send = (button, op) => {
    const root = button.closest('#skin-path-manager');
    const label = document.querySelector(`label[for="${root.dataset.bridge}"]`);
    const input = label?.closest('.mantine-Flex-root')?.querySelector('input');
    if (!input) {
      root.querySelector('.path-client-status').textContent = '操作通道未就绪，请刷新页面。';
      return;
    }
    const value = JSON.stringify({op, session: root.dataset.session, path: button.dataset.pathId,
      index: Number(button.dataset.pointIndex), page: Number(button.dataset.page), nonce: crypto.randomUUID()});
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(input, value);
    input.dispatchEvent(new Event('input', {bubbles: true}));
  };
  document.addEventListener('click', event => {
    const button = event.target.closest?.('#skin-path-manager button[data-path-action]');
    if (!button || button.disabled) return;
    if (button.dataset.pathAction === 'select') {
      button.closest('#skin-path-manager').querySelectorAll('.path-point-row').forEach(row =>
        row.setAttribute('aria-pressed', String(row === button)));
    }
    send(button, button.dataset.pathAction);
  });
  document.addEventListener('dblclick', event => {
    const button = event.target.closest?.('#skin-path-manager .path-point-row');
    if (!button) return;
    event.preventDefault();
    send(button, 'goto');
  });
  document.addEventListener('keydown', event => {
    const button = event.target.closest?.('#skin-path-manager .path-point-row');
    if (event.key === 'Enter' && button) {
      event.preventDefault();
      send(button, 'goto');
    }
  });
})();
