// Разбор большого экспорта Telegram в отдельном потоке.
//
// JSON.parse для файла на десятки мегабайт — это сотни миллисекунд, в течение
// которых главный поток занят и интерфейс не отвечает (не двигается спиннер,
// не нажимаются кнопки). В worker'е тот же разбор не блокирует страницу.
//
// Ошибку возвращаем значением, а не исключением: unhandled error в worker'е
// выглядит в консоли как «неизвестный сбой», а пользователю нужен текст.

self.onmessage = (event) => {
  try {
    const data = JSON.parse(event.data);
    self.postMessage({ ok: true, data });
  } catch (error) {
    self.postMessage({ ok: false, error: String(error?.message || error) });
  }
};
