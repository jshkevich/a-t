import { History } from 'lucide-react';
import FeatureRow, { ExplainStat } from './FeatureRow.jsx';
import { NOTES } from '../../constants/modelNotes.js';

/**
 * История профиля из экспорта Telegram (сервис profile_history).
 *
 * Показывает только то, что реально есть в файле: поля профиля, историю
 * аватарок и смену username. «Нет данных» — честный ответ: экспорт могли
 * сделать без раздела «Информация об аккаунте», и это не значит, что
 * человек ничего не менял.
 */

const FIELD_LABELS = {
  first_name: 'Имя',
  last_name: 'Фамилия',
  birthday: 'Дата рождения',
  bio: 'Bio',
  about: 'О себе',
  location: 'Город в профиле',
  website: 'Сайт',
  phone_number: 'Телефон',
};

export default function ProfileHistoryBlock({ history }) {
  const data = history || {};
  const fields = data.fields || {};
  const usernames = data.usernames || [];
  const available = Boolean(data.available);

  const value = available
    ? [
        data.avatarCount ? `аватарок: ${data.avatarCount}` : null,
        usernames.length ? `смен ника: ${usernames.length}` : null,
        Object.keys(fields).length ? `полей профиля: ${Object.keys(fields).length}` : null,
      ]
        .filter(Boolean)
        .join(' · ') || 'данные есть'
    : 'нет данных в экспорте';

  return (
    <FeatureRow
      label="История профиля"
      value={<><History size={14} aria-hidden="true" /> {value}</>}
      note={available ? 'экспорт Telegram' : null}
      explanation={
        <>
          <p className="explain-text">{NOTES.profileHistory}</p>
          {available ? (
            <div className="explain-detail">
              {Object.entries(fields).map(([key, fieldValue]) => (
                <ExplainStat
                  key={key}
                  name={FIELD_LABELS[key] || key}
                  value={String(fieldValue)}
                />
              ))}
              {data.avatarCount ? (
                <ExplainStat
                  name="Аватарки"
                  value={
                    data.avatarFirstDate
                      ? `${data.avatarCount} · ${data.avatarFirstDate}–${data.avatarLastDate}`
                      : String(data.avatarCount)
                  }
                />
              ) : null}
              {usernames.map((name, index) => (
                <ExplainStat key={`${name}-${index}`} name="Бывший ник" value={`@${name}`} />
              ))}
            </div>
          ) : null}
          {data.note ? <p className="explain-muted">{data.note}</p> : null}
        </>
      }
    />
  );
}
