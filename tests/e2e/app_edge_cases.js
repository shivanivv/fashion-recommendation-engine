const { chromium } = require('playwright');
const OUT = require('path').resolve(__dirname, '../../results/screenshots');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
  const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto('http://localhost:8501'); await p.waitForSelector('.card', { timeout: 240000 });
  // zero-history customer
  await p.getByRole('combobox', { name: 'Select a customer profile' }).click();
  await p.keyboard.type(' 0 purchases'); await p.waitForTimeout(800);
  await p.getByRole('option', { name: /· 0 purchases/ }).first().click();
  await p.waitForSelector('text=no history, shown best-sellers', { timeout: 60000 });
  console.log('zero-history badges:', await p.locator('.badge').allInnerTexts(), 'cards:', await p.locator('.card').count());
  // wait until Streamlit has finished re-running (stale elements removed) before interacting
  await p.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 60000 }).catch(() => {});
  await p.waitForTimeout(2000);
  await p.getByText('4 · Why these products?').last().click(); await p.waitForTimeout(1500);
  console.log('heading:', await p.locator('.section', { hasText: 'best-sellers for you' }).count() > 0);
  console.log('zero-history explanation shown:', await p.getByText('cold-start fallback').count() > 0);
  await p.screenshot({ path: `${OUT}/05_cold_start_customer.png`, fullPage: true });
  // invalid customer id
  await p.getByLabel('…or paste any customer ID from the sample').fill('not-a-real-id'); await p.keyboard.press('Enter');
  await p.waitForSelector('text=not in the 30,000-customer sample', { timeout: 30000 }); console.log('invalid id handled: true');
  await p.getByLabel('…or paste any customer ID from the sample').fill(''); await p.keyboard.press('Enter'); await p.waitForTimeout(2000);
  // ollama not installed
  await p.getByRole('combobox', { name: 'Language model' }).click();
  await p.getByRole('option', { name: 'ollama' }).click();
  await p.waitForSelector('text=LLM unavailable', { timeout: 60000 });
  console.log('ollama status:', await p.locator('p.note', { hasText: 'LLM:' }).innerText());
  console.log('page errors:', errs); await b.close();
})().catch(e => { console.error('E2E FAILED:', e.message); process.exit(1); });
