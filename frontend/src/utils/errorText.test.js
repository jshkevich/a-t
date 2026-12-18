import { describe, expect, it } from 'vitest';
import { formatApiErrorDetail, formatHttpError, formatJsonParseError } from './errorText.js';

describe('backend error explanations shown in UI', () => {
  it('names an unavailable backend behind 502/503/504 instead of a generic action error', () => {
    const text = formatHttpError(502, '', 'Не удалось получить состояние анализа');
    expect(text).toContain('Бэкенд недоступен (502 Bad Gateway)');
    expect(text).toContain('Не удалось получить состояние анализа');
    expect(text).toContain('docker compose up или uvicorn на порту 8000');
  });

  it('formats FastAPI/Pydantic 422 details without [object Object]', () => {
    const detail = [
      { loc: ['body', 'userId'], msg: 'Value error, Для scope=user нужен userId' },
      { loc: ['body', 'computeMode'], msg: "Input should be 'auto', 'cpu' or 'cuda'" },
    ];
    expect(formatApiErrorDetail(detail)).toContain('Для scope=user нужен userId');
    expect(formatApiErrorDetail(detail)).toContain('допустимые значения: auto, cpu или cuda');
    const text = formatHttpError(422, detail, 'fallback');
    expect(text).toContain('Ошибка проверки запроса (HTTP 422)');
    expect(text).not.toContain('[object Object]');
  });

  it('keeps detailed backend 400 error names', () => {
    const text = formatHttpError(400, 'Ошибка выбора чата: chatIndex=5 вне диапазона (доступно чатов: 2).', 'fallback');
    expect(text).toBe('Ошибка выбора чата: chatIndex=5 вне диапазона (доступно чатов: 2).');
  });

  it('describes truncated JSON', () => {
    expect(formatJsonParseError(new SyntaxError('Unexpected end of JSON input'))).toContain('JSON обрывается');
  });
});
