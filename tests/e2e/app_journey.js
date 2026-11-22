const { chromium } = require('playwright');
const OUT = require('path').resolve(__dirname, '../../results/screenshots');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
  const errs = []; p.on('pageerror', e => errs.push(String(e)));
  await p.goto('http://localhost:8501', { waitUntil: 'networkidle' });
  await p.waitForSelector('.card', { timeout: 240000 });
  await p.waitForSelector('text=LLM:', { timeout: 240000 });
  console.log('cards:', await p.locator('.card').count());
  console.log('badges:', await p.locator('.badge').allInnerTexts());
  console.log('llm status:', await p.locator('p.note', { hasText: 'LLM:' }).innerText());
  await p.screenshot({ path: `${OUT}/01_recommendations.png`, fullPage: true });
  // choose example question and ask
  await p.getByRole('button', { name: 'Ask' }).waitFor();
  const q = p.getByLabel('Ask a style question');
  await q.fill('What could I wear to a winter wedding?'); await q.press('Enter');
  await p.waitForTimeout(1500);
  await p.getByRole('button', { name: 'Ask' }).click();
  const t0 = Date.now();
  await p.locator('.answer').or(p.getByText('No AI answer')).first().waitFor({ timeout: 300000 });
  console.log('answer after', ((Date.now() - t0) / 1000).toFixed(1), 's');
  console.log('ANSWER:', (await p.locator('.answer').innerText()).slice(0, 600));
  const alerts = await p.locator('[data-testid="stAlert"], [data-testid="stAlertContainer"]').allInnerTexts();
  console.log('alerts:', alerts.map(a => a.slice(0, 160)));
  await p.screenshot({ path: `${OUT}/02_assistant_answer.png`, fullPage: true });
  // transparency expander
  await p.getByText('4 · Why these products?').click();
  await p.waitForTimeout(3000);
  await p.screenshot({ path: `${OUT}/03_transparency.png`, fullPage: true });
  // LLM disabled path
  await p.getByRole('combobox', { name: 'Language model' }).click();
  await p.getByRole('option', { name: 'none' }).click();
  await p.waitForTimeout(4000);
  console.log('llm status (none):', await p.locator('p.note', { hasText: 'LLM:' }).innerText());
  await p.getByRole('button', { name: 'Ask' }).click();
  await p.waitForSelector('text=No AI answer', { timeout: 120000 });
  console.log('fallback shown:', (await p.getByText('No AI answer').innerText()).slice(0, 200));
  await p.screenshot({ path: `${OUT}/04_llm_unavailable.png`, fullPage: true });
  console.log('page errors:', errs);
  await b.close();
})().catch(e => { console.error('E2E FAILED:', e.message); process.exit(1); });
