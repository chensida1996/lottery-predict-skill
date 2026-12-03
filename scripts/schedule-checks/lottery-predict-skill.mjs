// 上游变更巡检的前置闸门：没更新就不烧 token 跑 agent。
import { spawnSync } from 'node:child_process';

const r = spawnSync('python scripts/check_upstream.py', {
  shell: true,
  encoding: 'utf8',
  timeout: 5 * 60 * 1000,
  env: { ...process.env, PYTHONIOENCODING: 'utf-8' },
});

const out = `${r.stdout ?? ''}${r.stderr ?? ''}`.trim();
if (out) process.stdout.write(out + '\n');

if (r.error) {
  console.error('precheck 启动失败：' + r.error.message);
  process.exit(1);
}

// 0 = 上游无变化 → 跳过本轮（零 token）
if (r.status === 0) {
  console.log('上游无变化，跳过本轮');
  console.log('CINDY_PRECHECK_OK');
  process.exit(2);
}

// 10 = 上游有更新 → 放行，交给 agent 在 upstream-sync/<日期> 分支上适配并开 PR（不直接动 main）
if (r.status === 10) {
  console.log('CINDY_PRECHECK_OK');
  process.exit(0);
}

// 其它（网络失败、脚本异常）→ 阻止本轮并记为失败，避免静默漏检
console.error(`上游检查异常退出（status=${r.status}），阻止本轮`);
process.exit(1);
