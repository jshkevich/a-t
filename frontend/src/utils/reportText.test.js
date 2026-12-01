import { describe, expect, it } from 'vitest';
import { mockProfileData } from '../constants/mockProfileData.js';
import { reportToText } from './reportText.js';

describe('plain text report', () => {
  it('contains all report sections as ordinary text', () => {
    const text = reportToText(mockProfileData);
    expect(text).toContain('ПСИХОЛОГИЧЕСКИЙ И ПОВЕДЕНЧЕСКИЙ ПРОФИЛЬ');
    expect(text).toContain('1. ДЕМОГРАФИЯ И КОНТЕКСТ');
    expect(text).toContain('2. АКТИВНОСТЬ И ПОВЕДЕНИЕ');
    expect(text).toContain('5. КАТЕГОРИИ РИСКА');
    expect(text).toContain('6. КОНТАКТЫ И ССЫЛКИ');
    expect(text).toContain('Минск (96%), Гомель (84%), Москва (58%)');
  });

  it('converts sentiment message counts to percentages', () => {
    const text = reportToText({
      ...mockProfileData,
      nlpAnalysis: {
        ...mockProfileData.nlpAnalysis,
        sentiment: { positive: 21, neutral: 123, negative: 6 },
      },
    });
    expect(text).toContain('Тональность: позитив 14%, нейтрально 82%, негатив 4%.');
    expect(text).not.toContain('123%');
  });

  it('does not invent sentiment percentages when the model returned no counts', () => {
    const text = reportToText({
      ...mockProfileData,
      nlpAnalysis: {
        ...mockProfileData.nlpAnalysis,
        sentiment: { positive: 0, neutral: 0, negative: 0, label: 'Не определена' },
      },
    });
    expect(text).toContain('Тональность: не определена.');
    expect(text).not.toContain('позитив 0%');
  });

  it('does not duplicate demographics or add an empty analytical note', () => {
    const text = reportToText(mockProfileData);
    expect(text).not.toContain('ОСНОВНЫЕ ПОКАЗАТЕЛИ');
    expect(text).not.toContain('7. АНАЛИТИЧЕСКАЯ ЗАМЕТКА');
    expect(text).not.toContain('Добавьте собственные выводы');
    expect(text.match(/Возраст: 32 года/g)).toHaveLength(1);
  });

  it('does not present collective chat data as personal demographics', () => {
    const text = reportToText({
      ...mockProfileData,
      username: 'Рабочая группа',
      meta: { ...mockProfileData.meta, scope: 'chat', authorCount: 4, riskMode: 'gated' },
      demographics: {},
      location: {},
      identifiers: {},
      riskCategories: [],
    });
    expect(text).toContain('ПОВЕДЕНЧЕСКИЙ И КОММУНИКАТИВНЫЙ ПРОФИЛЬ ЧАТА');
    expect(text).toContain('Чат: Рабочая группа');
    expect(text).toContain('Участников с сообщениями: 4');
    expect(text).not.toContain('Пол:');
    expect(text).not.toContain('Возраст:');
    expect(text).not.toContain('Занятость:');
    expect(text).not.toContain('КОНТАКТЫ И ССЫЛКИ');
    expect(text).toContain('Подтверждённых категорий риска в сообщениях чата не выявлено');
    expect(text).not.toContain('Хронотип:');
  });

  it('uses the report record creation date when API metadata has none', () => {
    const text = reportToText(mockProfileData, { createdAt: '2026-11-24T10:00:00Z' });
    expect(text).toContain('Дата: 24 ноября 2026 г.');
    expect(text).not.toContain('дата не указана');
    expect(text).not.toContain('Режим:');
    expect(text).not.toContain('CUDA');
  });

  it('omits quote text and the limitations section while keeping facts and sources data', () => {
    const text = reportToText({
      ...mockProfileData,
      meta: { ...mockProfileData.meta, riskMode: 'gated' },
      demographics: { ...mockProfileData.demographics, genderEvidence: ['GENDER_SENTINEL'], ageDebug: { llmQuote: 'AGE_SENTINEL' } },
      location: { ...mockProfileData.location, evidence: ['LOCATION_SENTINEL'], locations: [{ name: 'Казань', confidence: 0.85, evidence: ['PLACE_SENTINEL'] }] },
      riskCategories: [{ category: 'drugs', name: 'Наркотики', confidence: 0.9, evidence: ['RISK_SENTINEL'], legalBasis: 'УК РБ' }],
      links: { checked: true, listEntries: 617, restrictedCount: 0 },
    });

    for (const sentinel of ['GENDER_SENTINEL', 'AGE_SENTINEL', 'LOCATION_SENTINEL', 'PLACE_SENTINEL', 'RISK_SENTINEL']) {
      expect(text).not.toContain(sentinel);
    }
    expect(text).not.toContain('Цитаты:');
    expect(text).not.toContain('ОГРАНИЧЕНИЯ');
    expect(text).not.toContain('Учебно-исследовательский прототип');
    expect(text).not.toContain('617');
    expect(text).not.toContain('Сверка со списком');
    expect(text).toContain('Наркотики — 90%');
    expect(text).toContain('УК РБ');
    expect(text).toContain('Казань (85%)');
  });

  it('reports the restricted list only when a real match was found', () => {
    const text = reportToText({
      ...mockProfileData,
      links: { checked: true, listEntries: 617, restrictedCount: 2 },
    });
    expect(text).toContain('Сверка со списком РБ выполнена: найдено совпадений — 2.');
    expect(text).not.toContain('617');
  });

  it('does not add the removed risk disclaimer to an empty result', () => {
    const text = reportToText({ ...mockProfileData, meta: { ...mockProfileData.meta, riskMode: 'gated' }, riskCategories: [] });
    expect(text).toContain('Подтверждённых категорий риска не выявлено.');
    expect(text).not.toContain('Это не означает отсутствие риска');
  });

  it('includes the same factual details as the downloadable report', () => {
    const text = reportToText({
      ...mockProfileData,
      meta: { ...mockProfileData.meta, language: 'ru', riskMode: 'gated' },
      demographics: {
        ...mockProfileData.demographics,
        ageDebug: { source: 'events', eventsLow: 27, eventsHigh: 30 },
        occupationSource: 'both',
        genderConsistency: {
          mismatch: true,
          source: 'morphology',
          confidence: 0.8,
          note: 'смена рода выглядит намеренной',
        },
      },
      profileHistory: {
        available: true,
        avatarCount: 2,
        avatarFirstDate: '2026-01-01',
        avatarLastDate: '2026-02-01',
        usernames: ['old_nick'],
        fields: { birthday: '01.01.1990' },
      },
      location: { ...mockProfileData.location, method: 'self-mention' },
      riskCategories: [{
        category: 'drugs',
        name: 'Наркотики',
        confidence: 0.9,
        severity: 'high',
        mentions: 3,
        legalBasis: 'УК РБ',
      }],
      report: {
        ...mockProfileData.report,
        llmUsed: true,
        llmSummary: 'Краткая версия от модели.',
      },
    });

    expect(text).toContain('Сообщений с датами: 68');
    expect(text).toContain('Язык: ru');
    expect(text).toContain('ВЕРСИЯ ЯЗЫКОВОЙ МОДЕЛИ');
    expect(text).toContain('Краткая версия от модели.');
    expect(text).not.toContain('источник: события в переписке');
    expect(text).not.toContain('источник: текст и LLM');
    expect(text).not.toContain('Метод определения места:');
    expect(text).toContain('Согласованность рода:');
    expect(text).toContain('История профиля: аватарок: 2 (2026-01-01–2026-02-01); смен username: 1; дата рождения указана в профиле (значение не выводится).');
    expect(text).toContain('Наркотики — 90%; серьёзность: высокая; упоминаний: 3.');
    expect(text).toContain('Ссылки: 4 в 4 ресурсах.');
    expect(text).toContain('Типы ссылок: код (2), видео (1), мессенджер (1).');
    expect(text).toContain('Темы ссылок: backend-разработка (1), кэш (1), путешествия (1).');
    expect(text).toContain('— GitHub / example/demo-profile — код');
    expect(text).toContain('Пиковые часы: 18:00, 09:00, 19:00.');
    expect(text).toContain('Уверенность тональности: 78%.');
  });

  it('does not present stale risk categories when the scan was not completed', () => {
    const text = reportToText({
      ...mockProfileData,
      meta: { ...mockProfileData.meta, riskStatus: 'error', riskMode: 'gated', riskNote: 'Модель недоступна.' },
      riskCategories: [{ category: 'drugs', name: 'Наркотики', confidence: 0.99 }],
    });
    expect(text).toContain('Проверка категорий риска не завершилась из-за ошибки.');
    expect(text).toContain('Модель недоступна.');
    expect(text).not.toContain('Наркотики — 99%');
    expect(text).not.toContain('не выявлено');
  });

  it('leads with high-recall candidate counts without exposing message quotes', () => {
    const text = reportToText({
      ...mockProfileData,
      meta: { ...mockProfileData.meta, riskStatus: 'completed', riskMode: 'high-recall' },
      riskCategories: [],
      riskDiscovery: {
        status: 'completed',
        hits: [
          { name: 'Мошенничество', category: 'fraud', quote: 'DISCOVERY_QUOTE_SENTINEL' },
          { name: 'Мошенничество', category: 'fraud', quote: 'DISCOVERY_QUOTE_SENTINEL' },
          { name: 'Наркотики', category: 'drugs', quote: 'DISCOVERY_QUOTE_SENTINEL' },
        ],
      },
    });
    expect(text).toContain('Найдено сообщений-кандидатов: 3');
    expect(text).toContain('Категории кандидатов:\n— Мошенничество: 2\n— Наркотики: 1');
    expect(text).not.toContain('DISCOVERY_QUOTE_SENTINEL');
    expect(text).not.toContain('Подтверждённых категорий риска не выявлено.');
  });


  it('does not show zero-confidence placeholder interests', () => {
    const text = reportToText({
      ...mockProfileData,
      topicsAndInterests: [{ name: 'Интересы не выражены', confidence: 0, source: 'messages' }],
    });
    expect(text).toContain('Ярко выраженных интересов не найдено.');
    expect(text).not.toContain('Интересы не выражены (0%)');
  });

  it('lists the extracted contact values instead of only their counts', () => {
    const text = reportToText(mockProfileData);
    expect(text).toContain('Телефоны:\n— +375 29 000-00-00');
    expect(text).toContain('Email:\n— alex.demo@example.org');
    expect(text).toContain('Соцсети:\n— https://github.com/example/demo-profile');
    expect(text).toContain('Мессенджеры:\n— t.me/demo_alex');
    expect(text).toContain('Ссылки:\n— https://habr.com/ru/articles/demo-cache/');
    expect(text).not.toContain('Найдено: телефоны: 1');
  });
});
