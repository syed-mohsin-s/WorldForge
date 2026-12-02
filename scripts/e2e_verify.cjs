const fs = require('fs');
const path = require('path');
const { chromium } = require(path.resolve(__dirname, '../frontend/node_modules/playwright'));

const ARTIFACTS_DIR = process.env.ARTIFACTS_DIR || path.resolve(__dirname, '../outputs/e2e_artifacts');
fs.mkdirSync(ARTIFACTS_DIR, { recursive: true });

async function run() {
  console.log('=== WorldForge STUDIO 2.0 End-to-End Automated Browser Verification ===');
  const browser = await chromium.launch({
    headless: true,
    args: ['--no-sandbox', '--disable-setuid-sandbox']
  });

  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 }
  });

  const page = await context.newPage();

  const consoleErrors = [];
  const networkErrors = [];

  page.on('console', msg => {
    const text = msg.text();
    if (msg.type() === 'error') {
      consoleErrors.push(text);
      console.error('[Browser Console Error]', text);
    }
  });

  page.on('pageerror', err => {
    consoleErrors.push(err.message);
    console.error('[Browser Page Error]', err.message);
  });

  page.on('response', resp => {
    if (resp.status() >= 400) {
      networkErrors.push({ url: resp.url(), status: resp.status() });
      console.error('[Network Error]', resp.status(), resp.url());
    }
  });

  // Step 0: Open http://localhost:5173
  console.log('\n[Step 0] Boot & Health Check...');
  await page.goto('http://localhost:5173', { waitUntil: 'networkidle', timeout: 30000 });
  await page.waitForTimeout(2000);
  console.log('Page loaded successfully!');

  // Checkpoint 1: Layout & 8-Stage Pipeline Bar Visual Audit
  console.log('\n[Checkpoint 1] Visual Audit of 8-Stage Pipeline Bar & Telemetry...');
  const cp1Path = path.join(ARTIFACTS_DIR, 'checkpoint1_layout.png');
  await page.screenshot({ path: cp1Path, fullPage: false });
  console.log('Saved Checkpoint 1 screenshot to:', cp1Path);

  // Checkpoint 2: Scene Preset Switching & Left/Right Image Sync
  console.log('\n[Checkpoint 2] Scene Preset Switching...');

  const sceneSelect = page.locator('select').first();
  await sceneSelect.selectOption('scene1_pick_place');
  await page.waitForTimeout(1500);
  const cp2s1Path = path.join(ARTIFACTS_DIR, 'checkpoint2_scene1.png');
  await page.screenshot({ path: cp2s1Path });
  console.log('Saved Checkpoint 2 (Scene 1) screenshot to:', cp2s1Path);

  await sceneSelect.selectOption('scene2_push_obstacle');
  await page.waitForTimeout(1500);
  const cp2s2Path = path.join(ARTIFACTS_DIR, 'checkpoint2_scene2.png');
  await page.screenshot({ path: cp2s2Path });
  console.log('Saved Checkpoint 2 (Scene 2) screenshot to:', cp2s2Path);

  await sceneSelect.selectOption('scene3_articulated_drawer');
  await page.waitForTimeout(1500);
  const cp2s3Path = path.join(ARTIFACTS_DIR, 'checkpoint2_scene3.png');
  await page.screenshot({ path: cp2s3Path });
  console.log('Saved Checkpoint 2 (Scene 3) screenshot to:', cp2s3Path);

  // Checkpoint 3: Full 8-Stage Pipeline Execution
  console.log('\n[Checkpoint 3] Full 8-Stage Pipeline Execution on Scene 1...');
  await sceneSelect.selectOption('scene1_pick_place');
  await page.waitForTimeout(1000);

  const faultCheckbox = page.locator('input[type="checkbox"]');
  if (await faultCheckbox.isChecked()) {
    await faultCheckbox.uncheck();
  }

  const forgeBtn = page.getByRole('button', { name: /Forge & Validate Environment/i });
  console.log('Clicking Forge & Validate Environment...');
  await forgeBtn.click();

  console.log('Waiting for pipeline to complete...');
  await page.waitForFunction(() => {
    const forge = Array.from(document.querySelectorAll('button')).find(
      b => b.textContent && b.textContent.includes('Forge & Validate')
    );
    return forge && !forge.disabled;
  }, null, { timeout: 120000 });

  await page.waitForTimeout(2000);
  const cp3Complete = path.join(ARTIFACTS_DIR, 'checkpoint3_stage_complete.png');
  await page.screenshot({ path: cp3Complete });
  console.log('Saved Checkpoint 3 Complete screenshot to:', cp3Complete);

  // Verify Center Panel tabs (exact current UI labels)
  console.log('Checking Center Panel tabs...');
  const reasoningTab = page.getByRole('button', { name: 'Reasoning', exact: true });
  const sgTab = page.getByRole('button', { name: 'Scene Graph', exact: true });
  const mjcfTab = page.getByRole('button', { name: 'MJCF XML', exact: true });
  const rewardTab = page.getByRole('button', { name: /Reward Code/i });

  if ((await reasoningTab.count()) === 0) throw new Error('Reasoning tab not found');
  await reasoningTab.click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint3_reasoning.png') });

  if ((await sgTab.count()) === 0) throw new Error('Scene Graph tab not found');
  await sgTab.click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint3_scenegraph.png') });

  if ((await mjcfTab.count()) === 0) throw new Error('MJCF XML tab not found');
  await mjcfTab.click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint3_mjcf.png') });

  if ((await rewardTab.count()) === 0) throw new Error('Reward Code tab not found');
  await rewardTab.click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint3_reward.png') });

  // Verify Gym ZIP Export endpoint from link href
  const exportLink = page.getByRole('link', { name: /Export Gym/i });
  const exportHref = await exportLink.getAttribute('href');
  if (!exportHref) throw new Error('Export Gym link href missing');
  const exportUrl = exportHref.startsWith('http') ? exportHref : `http://localhost:5173${exportHref}`;
  const exportResp = await page.request.get(exportUrl);
  if (exportResp.status() !== 200) {
    throw new Error(`Export Gym ZIP failed with HTTP ${exportResp.status()}`);
  }
  const exportBuf = await exportResp.body();
  if (exportBuf.length < 100 || exportBuf[0] !== 0x50 || exportBuf[1] !== 0x4b) {
    throw new Error('Export Gym ZIP response is not a valid ZIP archive');
  }
  console.log(`Verified Gym ZIP export (${exportBuf.length} bytes).`);

  // Checkpoint 4: Rollout Video Playback & Perception Toggle
  console.log('\n[Checkpoint 4] Rollout Video Playback...');
  const ppoBtn = page.getByRole('button', { name: /PPO Policy/i });
  const oracleBtn = page.getByRole('button', { name: /Oracle Baseline/i });
  const percBtn = page.getByRole('button', { name: /Perception/i });

  await ppoBtn.click();
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint4_ppo_video.png') });

  await oracleBtn.click();
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint4_oracle_video.png') });

  await percBtn.click();
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(ARTIFACTS_DIR, 'checkpoint4_perception_overlay.png') });

  // Checkpoint 5: Fast Self-Healing Loop on Scene 3
  console.log('\n[Checkpoint 5] Fast Self-Healing Loop on Scene 3...');
  await sceneSelect.selectOption('scene3_articulated_drawer');
  await page.waitForTimeout(1000);

  await faultCheckbox.check();
  await page.waitForTimeout(400);

  const tStart = Date.now();
  console.log('Clicking Forge & Validate Environment with Fault Injection...');
  await forgeBtn.click();

  await page.waitForFunction(() => {
    const forge = Array.from(document.querySelectorAll('button')).find(
      b => b.textContent && b.textContent.includes('Forge & Validate')
    );
    return forge && !forge.disabled;
  }, null, { timeout: 90000 });

  const durationSec = (Date.now() - tStart) / 1000;
  console.log(`Self-healing finished in: ${durationSec.toFixed(2)}s`);

  await rewardTab.click();
  await page.waitForTimeout(800);
  const diffHeader = page.getByText(/Self-Healing Patch Diff:/i);
  if ((await diffHeader.count()) === 0) {
    throw new Error('Self-Healing Patch Diff did not render in Reward Code tab');
  }
  const cp5DiffPath = path.join(ARTIFACTS_DIR, 'checkpoint5_self_healing_diff.png');
  await page.screenshot({ path: cp5DiffPath });
  console.log('Saved Checkpoint 5 Self-Healing Diff to:', cp5DiffPath);

  // Checkpoint 6: Interactive 3D Workbench
  console.log('\n[Checkpoint 6] Interactive 3D Workbench Verification...');
  const workbenchBtn = page.getByRole('button', { name: /3D Workbench/i }).first();
  if ((await workbenchBtn.count()) === 0) throw new Error('3D Workbench button not found');
  await workbenchBtn.click();
  await page.waitForTimeout(2000);

  const canvasLocator = page.locator('[data-testid="mujoco-viewport-canvas"]');
  if ((await canvasLocator.count()) === 0) throw new Error('3D viewport canvas not rendered');
  const box = await canvasLocator.boundingBox();
  if (!box || box.width < 200 || box.height < 200) {
    throw new Error(`Unexpected 3D canvas bounding box: ${JSON.stringify(box)}`);
  }

  const cp6Init = path.join(ARTIFACTS_DIR, 'checkpoint6_workbench_initial.png');
  await page.screenshot({ path: cp6Init });
  console.log('Saved Checkpoint 6 Initial Workbench to:', cp6Init);

  const camPresets = ['Isometric Rig', 'MuJoCo render_cam', 'Top XY Plane', 'Front XZ'];
  for (const cam of camPresets) {
    const btn = page.getByRole('button', { name: new RegExp(cam, 'i') });
    if ((await btn.count()) === 0) throw new Error(`Camera preset button missing: ${cam}`);
    await btn.first().click();
    await page.waitForTimeout(300);
  }
  await page.getByRole('button', { name: /Isometric Rig/i }).first().click();
  await page.waitForTimeout(300);

  const rewardReadout = page.locator('[data-testid="sim-reward-readout"]');
  const initialRewardText = await rewardReadout.innerText();

  const plusX = page.getByRole('button', { name: '+X', exact: true });
  await plusX.click();
  await page.waitForTimeout(300);
  await plusX.click();
  await page.waitForTimeout(300);

  const oracleRunBtn = page.getByRole('button', { name: /Run Waypoint Oracle/i }).first();
  console.log('Executing Waypoint Oracle in 3D Workbench...');
  await oracleRunBtn.click();
  await page.waitForTimeout(4000);

  const solveBtn = page.getByRole('button', { name: /Solve Episode/i }).first();
  await solveBtn.click();
  await page.waitForTimeout(1500);

  const solvedRewardText = await rewardReadout.innerText();
  if (solvedRewardText === initialRewardText) {
    throw new Error(`Reward readout did not update after simulation steps (${initialRewardText})`);
  }

  const cp6Oracle = path.join(ARTIFACTS_DIR, 'checkpoint6_workbench_oracle.png');
  await page.screenshot({ path: cp6Oracle });
  console.log('Saved Checkpoint 6 Oracle to:', cp6Oracle);

  await page.getByRole('button', { name: /Reset Frame 0/i }).first().click();
  await page.waitForTimeout(500);

  await browser.close();

  if (networkErrors.length > 0) {
    throw new Error(`Network errors detected (${networkErrors.length}): ${JSON.stringify(networkErrors)}`);
  }
  if (consoleErrors.length > 0) {
    throw new Error(`Browser console/page errors detected (${consoleErrors.length}): ${consoleErrors.join(' | ')}`);
  }

  console.log('\n=== All Checkpoints 1-6 Successfully Executed & Verified! ===');
}

run().catch(err => {
  console.error('E2E Verification Failed:', err);
  process.exit(1);
});
