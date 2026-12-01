import { sentimentPercentages } from './sentiment.js';

function pct(value) {
  const number = Number(value);
  return Number.isFinite(number) ? `${Math.round(number * 100)}%` : '—';
}

function confidence(value) {
  return Number(value) > 0 ? ` (${pct(value)})` : '';
}

function list(value) {
  return Array.isArray(value) ? value.filter(Boolean) : [];
}

function sourceLabel(value) {
  if (value === 'messages') return 'сообщения';
  if (value === 'subscriptions') return 'подписки';
  if (value === 'both') return 'сообщения и подписки';
  return value || '';
}

function severityLabel(value) {
  const labels = { low: 'низкая', medium: 'средняя', high: 'высокая', critical: 'критическая' };
  return labels[value] || value || 'не указана';
}

function historyLine(history) {
  if (!history?.available) return 'История профиля: в экспорте нет раздела «Информация об аккаунте».';
  const parts = [];
  if (history.avatarCount) {
    const period = history.avatarFirstDate
      ? ` (${history.avatarFirstDate}–${history.avatarLastDate || history.avatarFirstDate})`
      : '';
    parts.push(`аватарок: ${history.avatarCount}${period}`);
  }
  if (list(history.usernames).length) parts.push(`смен username: ${history.usernames.length}`);
  if (history.fields?.birthday) parts.push('дата рождения указана в профиле (значение не выводится)');
  return parts.length ? `История профиля: ${parts.join('; ')}.` : 'История профиля: данные есть в экспорте.';
}

function genderConsistencyLine(value) {
  if (!value?.mismatch) return '';
  const lead = value.source === 'llm'
    ? 'LLM видит намеренную смену рода'
    : 'в речи автора есть формы противоположного рода';
  return [
    `Согласованность рода: ${lead}${confidence(value.confidence)}.`,
    value.note || '',
    'Вердикт пола оставлен по морфологии, уверенность снижена.',
  ].filter(Boolean).join(' ');
}

function riskUnavailableLine(meta, chatScope) {
  const status = meta?.riskStatus || 'completed';
  if (status === 'completed') return '';
  const reason = status === 'error' ? 'не завершилась из-за ошибки' : 'не выполнялась: отключена настройками';
  return [
    `${chatScope ? 'Проверка категорий в сообщениях чата' : 'Проверка категорий риска'} ${reason}.`,
    meta?.riskNote || '',
  ].filter(Boolean).join(' ');
}

export function reportToText(data, options = {}) {
  const chatScope = data?.meta?.scope === 'chat';
  const demo = data?.demographics || {};
  const activity = data?.activity || {};
  const nlp = data?.nlpAnalysis || {};
  const sentiment = nlp.sentiment || nlp.tonality || {};
  const sentimentPct = sentimentPercentages(sentiment);
  const location = data?.location || {};
  const riskStatus = data?.meta?.riskStatus || 'completed';
  const risks = riskStatus === 'completed' ? list(data?.riskCategories) : [];
  const discovery = data?.riskDiscovery || {};
  const discoveryHits = ['completed', 'partial'].includes(discovery.status) ? list(discovery.hits) : [];
  const discoveryEnabled = data?.meta?.riskMode === 'high-recall';
  const interests = list(data?.topicsAndInterests).filter((item) => Number(item.confidence) > 0);
  const patterns = list(nlp.speechPatterns);
  const keywords = list(nlp.keywords);
  const identifiers = data?.identifiers || {};
  const links = data?.links || {};
  const locations = list(location.locations);
  const dateValue = options.createdAt || data?.meta?.createdAt || data?.meta?.analyzedAt;
  const date = dateValue && !Number.isNaN(new Date(dateValue).getTime())
    ? new Date(dateValue).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric' })
    : 'дата не указана';

  const summary = data?.report?.summary ?? [
    chatScope
      ? `Профиль чата ${data?.username || 'без названия'} построен по ${data?.meta?.processedMessages || 0} сообщениям.`
      : `Профиль ${data?.username || 'пользователя'} построен по ${data?.meta?.processedMessages || 0} сообщениям.`,
  ].filter(Boolean).join(' ');

  const contactSections = [
    ['Телефоны', identifiers.phones],
    ['Email', identifiers.emails],
    ['Адреса', identifiers.addresses],
    ['Соцсети', identifiers.socials],
    ['Мессенджеры', identifiers.messengers],
    ['Ссылки', identifiers.links],
  ].map(([label, items]) => {
    const values = list(items)
      .filter((item) => item?.value)
      .map((item) => `— ${item.value}${Number(item.count) > 1 ? ` (×${item.count})` : ''}`);
    return values.length ? `${label}:\n${values.join('\n')}` : '';
  }).filter(Boolean);

  const linkSections = [];
  if (Number(links.total) > 0) {
    linkSections.push(`Ссылки: ${links.total} в ${links.resourcesTotal || list(links.resources).length} ресурсах.`);
    if (list(links.kinds).length) {
      linkSections.push(`Типы ссылок: ${links.kinds.slice(0, 4).map((item) => `${item.label || item.kind} (${item.count})`).join(', ')}.`);
    }
    if (list(links.topics).length) {
      linkSections.push(`Темы ссылок: ${links.topics.slice(0, 4).map((item) => `${item.name} (${item.count})`).join(', ')}.`);
    }
    if (list(links.resources).length) {
      linkSections.push([
        'Ресурсы ссылок:',
        ...links.resources.map((item) => {
          const name = [item.name || item.host, item.path].filter(Boolean).join(' / ');
          const facts = [
            item.kindLabel || item.kind || 'тип не указан',
            item.topic ? `тема: ${item.topic}` : '',
            `ссылок: ${Number(item.count) || 0}`,
            item.restricted ? 'в списке РБ' : '',
          ].filter(Boolean).join('; ');
          return `— ${name || 'ресурс'} — ${facts}`;
        }),
      ].join('\n'));
    }
  } else {
    linkSections.push('Ссылки: в сообщениях автора не найдены.');
  }
  if (Number(links.restrictedCount) > 0) {
    linkSections.push(`Сверка со списком РБ выполнена: найдено совпадений — ${links.restrictedCount}.`);
    if (list(links.restrictedResources).length) {
      linkSections.push(`Совпадения со списком РБ: ${links.restrictedResources.join(', ')}.`);
    }
  }

  const legacyRiskLines = risks.length
    ? risks.map((risk) => [
      `${risk.name || risk.category} — ${pct(risk.confidence)}; серьёзность: ${severityLabel(risk.severity)}; упоминаний: ${Number(risk.mentions) || 0}.`,
      risk.legalBasis || '',
    ].filter(Boolean).join('\n')).join('\n\n')
    : chatScope
      ? 'Подтверждённых категорий риска в сообщениях чата не выявлено.'
      : 'Подтверждённых категорий риска не выявлено.';
  let riskBody = legacyRiskLines;
  if (discoveryEnabled) {
    if (discoveryHits.length) {
      const counts = new Map();
      discoveryHits.forEach((hit) => {
        const name = hit.name || hit.category || 'категория';
        counts.set(name, (counts.get(name) || 0) + 1);
      });
      riskBody = [
        `Найдено сообщений-кандидатов: ${discoveryHits.length}. Это релевантные сообщения для проверки, а не вывод об участии автора.`,
        [
          'Категории кандидатов:',
          ...Array.from(counts, ([name, count]) => `— ${name}: ${count}`),
        ].join('\n'),
        risks.length ? `Дополнительный каскад подтвердил категорий: ${risks.length} (${risks.map((item) => item.name || item.category).join(', ')}).` : '',
      ].filter(Boolean).join('\n\n');
    } else if (['completed', 'partial'].includes(discovery.status)) {
      riskBody = [
        'High-recall поиск не нашёл сообщений-кандидатов по категориям риска.',
        risks.length ? `Дополнительный каскад подтвердил категорий: ${risks.length} (${risks.map((item) => item.name || item.category).join(', ')}).` : '',
      ].filter(Boolean).join('\n\n');
    } else {
      riskBody = discovery.note || (discovery.status === 'error'
        ? 'Поиск сообщений-кандидатов не завершился.'
        : 'Поиск сообщений-кандидатов отключён.');
    }
  } else if (riskStatus !== 'completed') {
    riskBody = riskUnavailableLine(data?.meta, chatScope);
  }

  const sections = [
    ['КРАТКИЙ ВЫВОД', summary],
    ...(data?.report?.llmUsed && data?.report?.llmSummary
      ? [['ВЕРСИЯ ЯЗЫКОВОЙ МОДЕЛИ', data.report.llmSummary]]
      : []),
    chatScope
      ? ['1. КОНТЕКСТ ЧАТА', [
        `Участников с сообщениями: ${data?.meta?.authorCount ?? '—'}.`,
        'Пол, возраст, занятость и личная локация для группы не определяются: коллективные сообщения нельзя приписывать одному человеку.',
        'Подписки отдельных участников в этот профиль не входят.',
      ].join('\n\n')]
      : ['1. ДЕМОГРАФИЯ И КОНТЕКСТ', [
        `Пол: ${demo.gender || 'Не определено'}${confidence(demo.genderConfidence)}`,
        `Возраст: ${demo.age || 'Не определено'}${confidence(demo.ageConfidence)}`,
        `Занятость: ${demo.occupation || 'Не определена'}${confidence(demo.occupationConfidence)}`,
        `Места: ${locations.length ? locations.map((item) => `${item.name}${confidence(item.confidence)}`).filter(Boolean).join(', ') : `${location.value || 'Не определено'}${confidence(location.confidence)}`}`,
        location.timezoneNote || '',
        genderConsistencyLine(demo.genderConsistency),
        historyLine(data?.profileHistory),
      ].filter(Boolean).join('\n\n')],
    [chatScope ? '2. АКТИВНОСТЬ ЧАТА' : '2. АКТИВНОСТЬ И ПОВЕДЕНИЕ', [
      ...(chatScope ? [] : [`Хронотип: ${activity.chronotype || 'Не определён'}${confidence(activity.chronotypeConfidence)}.`]),
      `Окно активности: ${activity.activeWindow || '—'}.`,
      `Пиковые часы: ${list(activity.peakHours).map((hour) => `${String(hour).padStart(2, '0')}:00`).join(', ') || '—'}.`,
      `Пиковые дни: ${list(activity.peakWeekdays).join(', ') || '—'}.`,
      `Сообщений с датами: ${activity.totalWithDates ?? '—'}.`,
      activity.timezoneNote || '',
    ].filter(Boolean).join('\n')],
    ['3. КОММУНИКАЦИЯ', [
      chatScope ? 'Персональный стиль общения для профиля чата не оценивался.' : `Стиль общения: ${String(nlp.communicationStyle || 'Не определен').replace(/[.!?]+$/u, '')}${confidence(nlp.communicationStyleConfidence)}.`,
      sentimentPct
        ? `${chatScope ? 'Тональность сообщений чата' : 'Тональность'}: позитив ${sentimentPct.positive}%, нейтрально ${sentimentPct.neutral}%, негатив ${sentimentPct.negative}%.`
        : `${chatScope ? 'Тональность сообщений чата' : 'Тональность'}: не определена.`,
      Number(nlp.tonality?.confidence) > 0 ? `Уверенность тональности: ${pct(nlp.tonality.confidence)}.` : '',
      Number(sentiment.profanity?.messages) > 0 ? `Мат: ${sentiment.profanity.messages} сообщений.` : '',
      Number(sentiment.aggression?.messages) > 0 ? `Угрозы и прямые оскорбления: ${sentiment.aggression.messages} сообщений.` : '',
      patterns.length ? `Речевые паттерны:\n${patterns.map((item) => `— ${item.pattern} (${pct(item.confidence)})`).join('\n')}` : '',
      keywords.length ? `Ключевые слова: ${keywords.slice(0, 12).map((item) => item.keyword).filter(Boolean).join(', ')}.` : '',
    ].filter(Boolean).join('\n\n')],
    [chatScope ? '4. ТЕМЫ ОБСУЖДЕНИЙ' : '4. ИНТЕРЕСЫ', interests.length
      ? interests.map((item) => `— ${item.name} (${pct(item.confidence)})${sourceLabel(item.source) ? `, ${sourceLabel(item.source)}` : ''}`).join('\n')
      : chatScope ? 'Ярко выраженных тем обсуждений не найдено.' : 'Ярко выраженных интересов не найдено.'],
    [chatScope ? '5. КАТЕГОРИИ В СООБЩЕНИЯХ' : '5. КАТЕГОРИИ РИСКА', riskBody],
    ...(chatScope ? [] : [['6. КОНТАКТЫ И ССЫЛКИ', [
      contactSections.length ? contactSections.join('\n\n') : 'Контактных данных не найдено.',
      ...linkSections,
    ].filter(Boolean).join('\n\n')]]),
  ];

  return [
    chatScope ? 'ПОВЕДЕНЧЕСКИЙ И КОММУНИКАТИВНЫЙ ПРОФИЛЬ ЧАТА' : 'ПСИХОЛОГИЧЕСКИЙ И ПОВЕДЕНЧЕСКИЙ ПРОФИЛЬ',
    `${chatScope ? 'Чат' : 'Пользователь'}: ${data?.username || (chatScope ? 'Чат' : 'Пользователь')}\nСообщений: ${data?.meta?.processedMessages || 0}\nСообщений с датами: ${activity.totalWithDates ?? '—'}\nЯзык: ${data?.meta?.language || '—'}\nДата: ${date}`,
    ...sections.map(([heading, text]) => `${heading}\n\n${text}`),
  ].join('\n\n');
}
