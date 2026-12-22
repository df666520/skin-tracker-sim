// Viser 1.1.1 bridge: operate the same native React controls as the sidebar.
// No scene copies, DOM reparenting, or settings stores are introduced.
(async () => {
  const panel = document.querySelector('[data-floating-window]:has(#skin-menu-marker)');
  const header = panel?.querySelector('[data-dock-unmergeable-header]');
  const toggle = header?.querySelector('button:has(.tabler-icon-adjustments), button:has(.tabler-icon-arrow-back)');
  if (!toggle) {
    window.alert(document.querySelector('#skin-menu-marker[lang="en"]')
      ? 'Display settings are unavailable here. Open Settings from the sidebar.'
      : '未找到显示设置入口，请切回右侧树状菜单打开设置。');
    return;
  }
  if (!header.querySelector('.tabler-icon-arrow-back')) toggle.click();
  const waitFor = async (find) => {
    for (let i = 0; i < 90; i++) {
      const value = find();
      if (value) return value;
      await new Promise(resolve => requestAnimationFrame(resolve));
    }
    return null;
  };
  if (__OPEN_RENDER__) {
    const devLabel = await waitFor(() => [...panel.querySelectorAll('label')].find(label => label.textContent.trim() === 'Dev Settings'));
    const dev = devLabel && document.getElementById(devLabel.htmlFor);
    if (dev && !dev.checked) dev.click();
    const light = await waitFor(() => panel.querySelector('[data-scene-node="/key"] [aria-label="Edit props for /key"]'));
    if (light) {
      light.scrollIntoView({block:'nearest'});
      light.dispatchEvent(new MouseEvent('click',{bubbles:true}));
    }
  }
})();
