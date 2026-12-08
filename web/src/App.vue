<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'

const tabs = [
  { id: 'overview', label: 'Overview' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'replay', label: 'Live replay' },
  { id: 'reports', label: 'Reports' },
]

const filters = ['All', 'Running', 'Completed']

const experiments = ref([
  { id: 'SWM-024', name: 'Parallel sweep', detail: 'rₒ 1.0 → 4.0 · 15 seeds', status: 'Running', progress: 72, updated: '2 min ago', phase: 'Parallel', order: 0.86, density: 0.42, agents: 128, duration: '04:12:36' },
  { id: 'SWM-023', name: 'Noise boundary', detail: 'tangent_azimuth · σ 0.20', status: 'Completed', progress: 100, updated: '38 min ago', phase: 'Torus', order: 0.73, density: 0.57, agents: 96, duration: '02:46:18' },
  { id: 'SWM-022', name: 'Phase 1 pilot', detail: 'Couzin baseline · 4 states', status: 'Completed', progress: 100, updated: '1 hr ago', phase: 'Swarm', order: 0.48, density: 0.81, agents: 64, duration: '01:18:42' },
  { id: 'SWM-021', name: 'Hysteresis path', detail: 'rₒ 1.0 → 5.0 → 1.0', status: 'Completed', progress: 100, updated: 'Yesterday', phase: 'Torus', order: 0.68, density: 0.61, agents: 128, duration: '05:01:08' },
])

const activeTab = ref('overview')
const selectedRunId = ref('SWM-024')
const activeFilter = ref('All')
const activeMetric = ref('Order')
const isPaused = ref(false)
const playbackSpeed = ref(1)
const timeTick = ref(0)
const showNewExperiment = ref(false)
const toastMessage = ref('')
const experimentName = ref('')
const agentCount = ref(128)
const noiseLevel = ref(0.2)
const duration = ref(2400)
const nextRunNumber = ref(25)

let simulationTimer
let toastTimer

const selectedRun = computed(() => experiments.value.find((e) => e.id === selectedRunId.value) ?? experiments.value[0])

const filteredExperiments = computed(() =>
  experiments.value.filter((e) => activeFilter.value === 'All' || e.status === activeFilter.value)
)

const kpis = computed(() => [
  { label: 'Agents', value: selectedRun.value.agents, hint: 'active' },
  { label: 'Group order', value: selectedRun.value.order.toFixed(2), hint: 'ρ' },
  { label: 'Density', value: selectedRun.value.density.toFixed(2), hint: 'ρₛ' },
  { label: 'Phase', value: selectedRun.value.phase, hint: 'current' },
])

const chartSeries = {
  Order: [0.34, 0.38, 0.36, 0.47, 0.44, 0.53, 0.58, 0.55, 0.63, 0.67, 0.64, 0.73, 0.76, 0.81, 0.79, 0.86],
  Density: [0.78, 0.75, 0.73, 0.69, 0.66, 0.64, 0.61, 0.58, 0.56, 0.54, 0.52, 0.49, 0.48, 0.46, 0.44, 0.42],
  Alignment: [0.25, 0.31, 0.29, 0.41, 0.46, 0.43, 0.51, 0.57, 0.61, 0.59, 0.68, 0.71, 0.75, 0.78, 0.84, 0.88],
}

const activeSeries = computed(() => chartSeries[activeMetric.value])
const latestMetric = computed(() => activeSeries.value.at(-1).toFixed(2))

const chartPoints = computed(() => {
  const width = 720
  const height = 220
  const pad = 10
  return activeSeries.value.map((value, i) => ({
    x: pad + (i / (activeSeries.value.length - 1)) * (width - pad * 2),
    y: height - pad - value * (height - pad * 2),
  }))
})
const chartLinePath = computed(() => chartPoints.value.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' '))
const chartAreaPath = computed(() => `${chartLinePath.value} L 710 220 L 10 220 Z`)

const swarmAgents = computed(() => {
  const total = 60
  const t = timeTick.value
  return Array.from({ length: total }, (_, i) => {
    const angle = (i / total) * Math.PI * 2 + t * 0.2
    const ring = 50 + (i % 6) * 12 + Math.sin(t * 1.2 + i * 0.7) * 6
    const x = 400 + Math.cos(angle) * ring * 1.6
    const y = 200 + Math.sin(angle) * ring * 0.9
    return { id: i, x, y, angle: (angle * 180) / Math.PI + 90, role: ['zor', 'zoo', 'zoa'][i % 3] }
  })
})

const elapsedLabel = computed(() => {
  const base = 4 * 3600 + 12 * 60 + 36 + Math.floor(timeTick.value * 6)
  const h = String(Math.floor(base / 3600)).padStart(2, '0')
  const m = String(Math.floor((base % 3600) / 60)).padStart(2, '0')
  const s = String(base % 60).padStart(2, '0')
  return `${h}:${m}:${s}`
})

function selectRun(id) {
  selectedRunId.value = id
}

function setSpeed() {
  const speeds = [0.5, 1, 2, 4]
  playbackSpeed.value = speeds[(speeds.indexOf(playbackSpeed.value) + 1) % speeds.length]
}

function createExperiment() {
  const name = experimentName.value.trim() || 'Untitled'
  const id = `SWM-${String(nextRunNumber.value).padStart(3, '0')}`
  nextRunNumber.value += 1
  experiments.value.unshift({
    id, name,
    detail: `mock · ${agentCount.value} agents · σ ${Number(noiseLevel.value).toFixed(2)}`,
    status: 'Running', progress: 6, updated: 'just now', phase: 'Swarm',
    order: 0.36, density: 0.78, agents: Number(agentCount.value), duration: '00:00:00',
  })
  selectedRunId.value = id
  showNewExperiment.value = false
  experimentName.value = ''
  notify(`${id} 已创建（假数据）`)
}

function notify(message) {
  toastMessage.value = message
  window.clearTimeout(toastTimer)
  toastTimer = window.setTimeout(() => { toastMessage.value = '' }, 2400)
}

onMounted(() => {
  simulationTimer = window.setInterval(() => {
    if (!isPaused.value) timeTick.value += 0.08 * playbackSpeed.value
  }, 80)
})

onUnmounted(() => {
  window.clearInterval(simulationTimer)
  window.clearTimeout(toastTimer)
})
</script>

<template>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <span class="brand-dot"></span>
        <span class="brand-name">SwarmScope</span>
      </div>
      <nav class="tabs">
        <button v-for="tab in tabs" :key="tab.id" type="button" class="tab" :class="{ active: activeTab === tab.id }" @click="activeTab = tab.id; tab.id !== 'overview' && notify(`${tab.label} 模块待接入`)">{{ tab.label }}</button>
      </nav>
      <div class="topbar-actions">
        <span class="status"><i class="status-dot"></i>engine online</span>
        <button class="btn btn-primary" type="button" @click="showNewExperiment = true">+ New run</button>
      </div>
    </header>

    <main class="page">
      <!-- KPI row -->
      <section class="kpis">
        <div v-for="kpi in kpis" :key="kpi.label" class="kpi">
          <span class="kpi-label">{{ kpi.label }}</span>
          <span class="kpi-value">{{ kpi.value }}<small>{{ kpi.hint }}</small></span>
        </div>
      </section>

      <!-- Simulation stage -->
      <section class="panel stage-panel">
        <div class="panel-head">
          <h2>{{ selectedRun.name }}</h2>
          <span class="head-meta">{{ selectedRun.id }} · {{ selectedRun.detail }}</span>
          <span class="badge" :class="selectedRun.status === 'Running' ? 'badge-live' : 'badge-done'">
            <i></i>{{ selectedRun.status === 'Running' ? 'recording' : 'completed' }}
          </span>
        </div>
        <div class="stage">
          <svg class="swarm" viewBox="0 0 800 400" role="img" aria-label="Swarm simulation">
            <defs>
              <radialGradient id="glow" cx="50%" cy="50%" r="50%">
                <stop offset="0%" stop-color="#7aa2f7" stop-opacity=".08" />
                <stop offset="100%" stop-color="#7aa2f7" stop-opacity="0" />
              </radialGradient>
            </defs>
            <rect width="800" height="400" fill="#0c1017" />
            <g class="grid">
              <path d="M0 80H800M0 160H800M0 240H800M0 320H800" />
              <path d="M100 0V400M200 0V400M300 0V400M400 0V400M500 0V400M600 0V400M700 0V400" />
            </g>
            <ellipse cx="400" cy="200" rx="280" ry="160" fill="url(#glow)" />
            <ellipse class="ring" cx="400" cy="200" rx="230" ry="132" />
            <ellipse class="ring" cx="400" cy="200" rx="140" ry="80" />
            <g v-for="a in swarmAgents" :key="a.id" class="agent" :class="`agent-${a.role}`" :transform="`translate(${a.x} ${a.y}) rotate(${a.angle})`">
              <path class="agent-trail" d="M-16 0h-10" />
              <path class="agent-dir" d="M-5 -3 5 0-5 3Z" />
              <circle r="4" />
            </g>
          </svg>
          <div class="stage-overlay">
            <span>t = {{ elapsedLabel }}</span>
            <span>{{ selectedRun.agents }} agents</span>
          </div>
        </div>
        <div class="stage-legend">
          <span><i class="sw zor"></i>ZOR</span>
          <span><i class="sw zoo"></i>ZOO</span>
          <span><i class="sw zoa"></i>ZOA</span>
        </div>
        <div class="controls">
          <button class="btn btn-play" type="button" :aria-label="isPaused ? 'Resume' : 'Pause'" @click="isPaused = !isPaused">
            <svg v-if="isPaused" viewBox="0 0 20 20"><path d="m7 4 9 6-9 6z" fill="currentColor" /></svg>
            <svg v-else viewBox="0 0 20 20"><path d="M6 4v12M14 4v12" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" /></svg>
          </button>
          <div class="timeline"><span :style="{ width: `${Math.min(94, 54 + timeTick % 28)}%` }"></span></div>
          <span class="time">{{ elapsedLabel }}</span>
          <button class="btn btn-ghost" type="button" @click="setSpeed">{{ playbackSpeed }}×</button>
        </div>
      </section>

      <!-- Charts + runs -->
      <section class="two-col">
        <div class="panel chart-panel">
          <div class="panel-head">
            <h2>Metrics</h2>
            <div class="metric-tabs">
              <button v-for="m in ['Order', 'Density', 'Alignment']" :key="m" type="button" :class="{ active: activeMetric === m }" @click="activeMetric = m">{{ m }}</button>
            </div>
          </div>
          <div class="chart-summary">
            <span class="big">{{ latestMetric }}</span>
            <span class="sub">{{ activeMetric }}</span>
          </div>
          <svg class="chart" viewBox="0 0 720 220" preserveAspectRatio="none">
            <defs>
              <linearGradient id="fill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#7aa2f7" stop-opacity=".18" />
                <stop offset="100%" stop-color="#7aa2f7" stop-opacity="0" />
              </linearGradient>
            </defs>
            <g class="chart-grid"><path d="M0 15H720M0 60H720M0 105H720M0 150H720M0 195H720" /></g>
            <path :d="chartAreaPath" fill="url(#fill)" />
            <path :d="chartLinePath" fill="none" stroke="#7aa2f7" stroke-width="2" stroke-linecap="round" />
            <circle :cx="chartPoints.at(-1).x" :cy="chartPoints.at(-1).y" r="4" fill="#7aa2f7" />
          </svg>
          <div class="chart-axis"><span>−20 min</span><span>−10</span><span>now</span></div>
        </div>

        <div class="panel runs-panel">
          <div class="panel-head">
            <h2>Recent runs</h2>
            <div class="metric-tabs">
              <button v-for="f in filters" :key="f" type="button" :class="{ active: activeFilter === f }" @click="activeFilter = f">{{ f }}</button>
            </div>
          </div>
          <ul class="runs">
            <li v-for="run in filteredExperiments" :key="run.id">
              <button type="button" class="run" :class="{ selected: selectedRunId === run.id }" @click="selectRun(run.id)">
                <i class="run-dot" :class="run.status.toLowerCase()"></i>
                <span class="run-name">{{ run.name }}</span>
                <span class="run-meta">{{ run.id }} · {{ run.updated }}</span>
                <span class="run-phase">{{ run.phase }}</span>
              </button>
            </li>
          </ul>
          <p v-if="filteredExperiments.length === 0" class="empty">No matching runs</p>
        </div>
      </section>

      <footer class="footer">
        <span>SwarmScope · simulated data</span>
      </footer>
    </main>

    <div v-if="showNewExperiment" class="backdrop" @click.self="showNewExperiment = false">
      <section class="modal">
        <h2>New run</h2>
        <form @submit.prevent="createExperiment">
          <label><span>Name</span><input v-model="experimentName" type="text" placeholder="e.g. noise sweep" /></label>
          <div class="form-row">
            <label><span>Agents</span><input v-model.number="agentCount" type="number" min="16" max="512" step="8" /></label>
            <label><span>Noise σ</span><input v-model.number="noiseLevel" type="number" min="0" max="1" step="0.05" /></label>
          </div>
          <label><span>Duration (s)</span><input v-model.number="duration" type="number" min="60" max="7200" step="60" /></label>
          <div class="modal-actions">
            <button class="btn btn-ghost" type="button" @click="showNewExperiment = false">Cancel</button>
            <button class="btn btn-primary" type="submit">Create</button>
          </div>
        </form>
      </section>
    </div>

    <transition name="toast"><div v-if="toastMessage" class="toast">{{ toastMessage }}</div></transition>
  </div>
</template>
