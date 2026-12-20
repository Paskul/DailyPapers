// Hosted model spend against its limits, for the overview and the Models view. What counts against a limit is the
// period's counted spend (`today_usd`, `this_month_usd`) plus what batch requests still without a result may cost.
// The counted spend is made of answered calls (cost known) and two reservations at the worst case: calls running
// now and calls whose outcome is unknown. Each part is drawn as its own segment and named in words.

import { meter } from "../charts.js";
import { el, h } from "../dom.js";
import { formatMoney } from "../format.js";

const RESERVED_PARTS = [
  ["running_usd", "reserved for calls running now", "part-1"],
  ["unknown_usd", "reserved for calls whose outcome is unknown", "part-2"],
];
const BATCH_PART = ["may_still_arrive_usd", "batch requests still without a result", "part-3"];

// [{value, label, className}] of one period: the reservations, and the batch requests that may still cost.
function partsOf(periodParts, spend) {
  const parts = [];
  for (const [key, words, className] of RESERVED_PARTS) {
    const value = periodParts ? periodParts[key] || 0 : 0;
    parts.push({ value, label: `${words}: ${formatMoney(value)}`, className, phrase: words });
  }
  const batch = spend.may_still_arrive_usd || 0;
  parts.push({
    value: batch,
    label: `${BATCH_PART[1]}: ${formatMoney(batch)}`,
    className: BATCH_PART[2],
    phrase: `that ${BATCH_PART[1]} may still cost`,
  });
  return parts;
}

// One sentence for a period: what is spent, what is reserved, what may still come, against the limit.
export function describePeriod(name, total, periodParts, limit, spend) {
  const answered = periodParts ? periodParts.answered_usd : total;
  const parts = partsOf(periodParts, spend);
  const counted = total + (spend.may_still_arrive_usd || 0);
  const pieces = [`${formatMoney(answered)} for answered calls`];
  for (const part of parts) if (part.value > 0) pieces.push(`${formatMoney(part.value)} ${part.phrase}`);
  const limitText = limit ? `of the ${formatMoney(limit)} limit` : "with no limit";
  return `${name}: ${formatMoney(counted)} counted ${limitText}: ${pieces.join(", ")}.`;
}

// Spend today and this month against their limits, each part apart, and the same in words.
export function spendMeters(spend) {
  const wrapper = el("div", "meters");
  const periods = [
    ["Spend today", "Today", spend.today_usd || 0, spend.today_parts, spend.daily_limit_usd],
    ["This month", "This month", spend.this_month_usd || 0, spend.this_month_parts, spend.monthly_limit_usd],
  ];
  const sentences = el("ul", "plain-list spend-words");
  for (const [label, name, total, periodParts, limit] of periods) {
    const counted = total + (spend.may_still_arrive_usd || 0);
    const parts = partsOf(periodParts, spend).filter((part) => part.value > 0);
    wrapper.append(
      meter(
        label,
        counted,
        limit || null,
        `${formatMoney(counted)} of ${limit ? formatMoney(limit) : "no limit"}`,
        null,
        parts,
      ),
    );
    sentences.append(el("li", "subtle", describePeriod(name, total, periodParts, limit, spend)));
  }
  wrapper.append(sentences);
  if (!spend.today_parts) wrapper.append(h("p", "subtle", ["This server does not split the spend into its parts."]));
  return wrapper;
}
