// Quality: ranking benchmark results over time, and per topic the labels and the ranker's weights.

import { getJson, query } from "../api.js";
import { signalBar, sparkline } from "../charts.js";
import { code, el, emptyState, facts, h, renderIfChanged, section, table } from "../dom.js";
import { formatCount, formatDayTime, formatNumber, words } from "../format.js";

const LABEL_SOURCES = [
  ["", "every label source"],
  ["graded_corpus", "graded corpus"],
  ["held_out_seeds", "held-out example papers"],
  ["assessor_ratings", "assessor ratings"],
  ["operator_grades", "your own grades"],
];

export function createQualityView() {
  const element = el("div", "view quality");
  const sourceSelect = el("select");
  sourceSelect.id = "label-source";
  for (const [value, label] of LABEL_SOURCES) {
    const option = el("option", "", label);
    option.value = value;
    sourceSelect.append(option);
  }
  const sourceLabel = el("label", "", "Labels");
  sourceLabel.htmlFor = sourceSelect.id;
  element.append(h("div", "toolbar", [el("h1", "", "Quality"), h("div", "field inline", [sourceLabel, sourceSelect])]));
  const runsRegion = el("div");
  const topicsRegion = el("div");
  element.append(runsRegion, topicsRegion);

  async function refresh() {
    const answer = await getJson(`quality${query({ label_source: sourceSelect.value, limit: 100 })}`);
    renderIfChanged(runsRegion, answer.runs, renderRuns);
    renderIfChanged(topicsRegion, answer.topics, renderTopics);
  }
  sourceSelect.addEventListener("change", () => {
    refresh().catch(() => {});
  });
  return { title: "Quality", refreshMs: 300000, element, refresh };
}

function renderRuns(runs) {
  const panel = section("Benchmark results over time", "panel");
  if (!runs.length) {
    panel.append(
      emptyState(
        "No evaluation has been run yet.",
        h("span", "", ["Run ", code("paperwatch evaluate"), " to measure how well the ranker finds relevant papers."]),
      ),
    );
    return [panel];
  }
  const oldestFirst = runs.slice().reverse();
  const series = {};
  for (const [index, run] of oldestFirst.entries()) {
    for (const score of run.scores || []) {
      const key = `${score.configuration} · ${score.metric}`;
      if (!series[key])
        series[key] = {
          values: new Array(oldestFirst.length).fill(null),
          configuration: score.configuration,
          metric: score.metric,
        };
      series[key].values[index] = score.value;
    }
  }
  const trendRows = Object.entries(series)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([key, entry]) => {
      const known = entry.values.filter((value) => value !== null);
      const latest = known.length ? known[known.length - 1] : null;
      const first = known.length ? known[0] : null;
      return [
        words(entry.configuration),
        entry.metric,
        formatNumber(latest, 3),
        known.length > 1 ? `${latest - first >= 0 ? "+" : ""}${formatNumber(latest - first, 3)}` : "—",
        sparkline(entry.values, `${key} over ${known.length} runs`),
      ];
    });
  panel.append(
    table(
      [
        ["Configuration", ""],
        ["Metric", ""],
        ["Latest", "num"],
        ["Since the first run", "num"],
        ["Trend", ""],
      ],
      trendRows,
      "Metrics over time",
    ),
  );
  panel.append(el("h3", "", "Runs"));
  panel.append(
    table(
      [
        ["When", "nowrap"],
        ["Labels", ""],
        ["Topics", "num"],
        ["Embedder", ""],
        ["Threshold", "num"],
      ],
      runs.map((run) => [
        formatDayTime(run.run_at),
        `${words(run.label_source)}${run.label_source_detail ? ` (${run.label_source_detail})` : ""}`,
        formatCount(run.topic_count),
        run.embedder_identity || "—",
        formatNumber(run.relevance_threshold),
      ]),
      "Evaluation runs",
    ),
  );
  return [panel];
}

function renderTopics(topics) {
  const panel = section("Ranker per topic", "panel");
  if (!topics.length) {
    panel.append(emptyState("No active topic.", null));
    return [panel];
  }
  for (const topic of topics) {
    const block = el("div", "quality-topic");
    block.append(el("h3", "", topic.topic_key));
    const labels = topic.labels || {};
    const fit = topic.fusion_fit;
    block.append(
      facts([
        [
          "Your verdicts",
          `${formatCount(labels.relevant)} relevant, ${formatCount(labels.not_relevant)} not relevant, ${formatCount(labels.seed)} marked as example papers (feedback given on papers, the latest per paper)`,
        ],
        [
          "Labels the ranker counted",
          fit
            ? `${formatCount(fit.relevant_labels)} relevant, ${formatCount(fit.not_relevant_labels)} not relevant at its last fit (${formatDayTime(fit.fitted_at)}): assessed readings, your verdicts, the topic's example papers and abstract ratings, each paper once; plus ${formatCount(fit.weak_negatives)} weak negatives that train but do not count`
            : null,
        ],
        ["Combination", fit ? words(fit.decision) : "not fitted yet"],
        ["Why", fit ? fit.decision_reason : null],
        [
          "Learned / default quality",
          fit && fit.learned_quality !== null
            ? `${formatNumber(fit.learned_quality, 3)} / ${formatNumber(fit.default_quality, 3)}`
            : null,
        ],
      ]),
    );
    const weights = fit && fit.weights ? Object.entries(fit.weights) : [];
    if (weights.length) {
      block.append(
        table(
          [
            ["Signal", ""],
            ["Weight", "signal-cell"],
          ],
          weights.map(([name, weight]) => [
            words(name),
            typeof weight === "number" && weight >= 0 && weight <= 1
              ? signalBar(weight, name)
              : formatNumber(weight, 3),
          ]),
          `Weights for ${topic.topic_key}`,
        ),
      );
    } else {
      block.append(
        el(
          "p",
          "subtle",
          "The default weights are used until there are enough labels of both kinds: readings, verdicts, example papers and abstract ratings all count.",
        ),
      );
    }
    panel.append(block);
  }
  return [panel];
}
