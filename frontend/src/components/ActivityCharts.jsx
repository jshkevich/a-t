const WEEKDAYS = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс'];

function normalizeCounts(value, length) {
  const source = Array.isArray(value) ? value : [];
  return Array.from({ length }, (_, index) => {
    const count = Number(source[index]);
    return Number.isFinite(count) && count > 0 ? count : 0;
  });
}

function pluralMessages(value) {
  const number = Math.abs(value) % 100;
  const last = number % 10;
  if (number > 10 && number < 20) return 'сообщений';
  if (last === 1) return 'сообщение';
  if (last >= 2 && last <= 4) return 'сообщения';
  return 'сообщений';
}

function ActivityChart({ title, caption, values, labels, showEvery = 1 }) {
  const total = values.reduce((sum, value) => sum + value, 0);
  const max = Math.max(1, ...values);
  const peaks = values
    .map((value, index) => ({ value, index }))
    .filter((item) => item.value === max)
    .map((item) => labels[item.index]);
  const description = total
    ? `${title}. ${total} ${pluralMessages(total)} с датами. Пик: ${peaks.join(', ')} — ${max}.`
    : `${title}. Нет сообщений с датами.`;

  return (
    <figure className="activity-chart">
      <figcaption>
        <b>{title}</b>
        {total ? <span>{total} {pluralMessages(total)}</span> : null}
      </figcaption>
      {total ? (
        <div
          className="activity-chart__plot"
          style={{ '--chart-columns': values.length }}
          role="img"
          aria-label={description}
        >
          <div className="activity-chart__bars" aria-hidden="true">
            {values.map((value, index) => (
              <span className="activity-bar" key={`${title}-${index}`} title={`${labels[index]}: ${value}`}>
                <span
                  className={`activity-bar__fill${value === max ? ' is-peak' : ''}`}
                  style={{ height: `${Math.max(2, (value / max) * 100)}%` }}
                />
              </span>
            ))}
          </div>
          <div className="activity-chart__axis" aria-hidden="true">
            {labels.map((label, index) => (
              <span key={`${title}-axis-${index}`}>
                {index % showEvery === 0 ? label : ''}
              </span>
            ))}
          </div>
        </div>
      ) : (
        <p className="activity-chart__empty">Нет сообщений с датами для графика.</p>
      )}
      {caption ? <p className="activity-chart__caption">{caption}</p> : null}
    </figure>
  );
}

export default function ActivityCharts({ activity }) {
  const data = activity || {};
  const hourly = normalizeCounts(data.hourlyCounts, 24).map((_, hour) => String(hour).padStart(2, '0'));
  const weekdays = normalizeCounts(data.weekdayCounts, 7).map((_, index) => WEEKDAYS[index]);

  return (
    <div className="activity-charts">
      <ActivityChart
        title="Активность по часам"
        values={normalizeCounts(data.hourlyCounts, 24)}
        labels={hourly}
        showEvery={3}
      />
      <ActivityChart
        title="Активность по дням недели"
        values={normalizeCounts(data.weekdayCounts, 7)}
        labels={weekdays}
      />
    </div>
  );
}
