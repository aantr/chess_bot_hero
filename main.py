import cv2
import numpy as np
import pyautogui  # trigger
import time
import chess
import chess.engine
import chess.polyglot
from ast import literal_eval
from functools import partial
from pathlib import Path
from random import choices
from PIL import ImageGrab
from tempfile import TemporaryDirectory
import mss      # trigger
import threading

import chess

from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

CHESS_MODEL_PATH = Path(__file__).with_name("best_chess_background.pt")
CHESS_MODEL_IMAGE_SIZE = 512
CHESS_MODEL_CONFIDENCE = 0.12
PATRICIA_DIR = Path(__file__).resolve().parent / "patricia"
PATRICIA_SKILL_LEVEL = 18
OPENING_BOOK_PATH = PATRICIA_DIR / "witty_alien.bin"

# if fuck i cannot do anything else so i wrote this ma fuck functinon instead of reading docs

def rotate_field(f):
    return [[f[7 - i][7 - j] for j in range(8)] for i in range(8)]

def rotate_sq(x):
    r, c = x % 8, x // 8
    r = 7 - r
    c = 7 - c
    return r + c * 8 

def change_fen_turn(fen_string, value):
    """
    Changes the active player in a FEN string.
    
    Args:
        fen_string (str): A valid FEN string
        
    Returns:
        str: FEN string with the active player changed
    """
    parts = fen_string.split(' ')
    
    if len(parts) < 2:
        raise ValueError("Invalid FEN string")
    
    # Change active color (second field, index 1)
    parts[1] = value
    
    return ' '.join(parts)

def create_board_from_index_array(index_array):
    """
    Create chess.Board from 2D array of indices based on the provided naming scheme
    """
    # Mapping from indices to piece symbols and empty squares
    index_to_piece = {
        0: '.',  # empty_white
        1: '.',  # empty_black
        2: 'P',  # white_pawn
        3: 'N',  # white_knight
        4: 'B',  # white_bishop
        5: 'R',  # white_rook
        6: 'Q',  # white_queen
        7: 'K',  # white_king
        8: 'p',  # black_pawn
        9: 'n',  # black_knight
        10: 'b', # black_bishop
        11: 'r', # black_rook
        12: 'q', # black_queen
        13: 'k'  # black_king
    }
    
    # Convert index array to FEN
    fen_rows = []
    
    for row in index_array:
        fen_row = ""
        empty_count = 0
        
        for index in row:
            piece_char = index_to_piece.get(index, '.')  # Default to empty if unknown index
            
            if piece_char == '.':
                empty_count += 1
            else:
                if empty_count > 0:
                    fen_row += str(empty_count)
                    empty_count = 0
                fen_row += piece_char
        
        if empty_count > 0:
            fen_row += str(empty_count)
        
        fen_rows.append(fen_row)
    
    # Create FEN string (assuming white to move, no castling, no en passant)
    fen = "/".join(fen_rows) + " w - - 0 1"
    
    return chess.Board(fen)


def save_board_image(filename, image):
    board_path = Path(filename)
    try:
        # Замена готового PNG требует доступа на запись к папке.
        with TemporaryDirectory(dir=board_path.parent, prefix=f'.{board_path.stem}-') as directory:
            temporary_path = Path(directory) / board_path.name
            if not cv2.imwrite(str(temporary_path), image):
                raise OSError('OpenCV не записал снимок')
            temporary_path.replace(board_path)
    except (OSError, cv2.error) as error:
        print(f'Не удалось сохранить {board_path}: {error}')


class ChessBot:
    def __init__(self):
        self.engine = None
        self.board_model = None
        self.is_running = False
        self.last_board_state = None
        self.unconfirmed_castling_rights = chess.BB_EMPTY
        self.screen_region = None
        self.piece_templates = self.load_piece_templates()
        
    def load_piece_templates(self):
        """Загрузка шаблонов шахматных фигур"""
        # В реальном проекте здесь должны быть изображения фигур
        pieces = {}
        piece_names = ['wp', 'wn', 'wb', 'wr', 'wq', 'wk',
                      'bp', 'bn', 'bb', 'br', 'bq', 'bk']
        
        # Заглушка - в реальном проекте загрузите PNG изображения фигур
        for piece in piece_names:
            pieces[piece] = None  # Здесь должны быть загруженные изображения
            
        return pieces
    
    def setup_engine(self, engine_path=PATRICIA_DIR / "patricia"):
        """Настройка шахматного движка"""
        engine = None
        try:
            engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
            engine.configure({"Skill_Level": PATRICIA_SKILL_LEVEL})
        except (OSError, chess.engine.EngineError, TimeoutError) as error:
            if engine is not None:
                engine.close()
            self.engine = None
            print(f"Не удалось запустить Patricia ({engine_path}): {error}")
            return

        self.engine = engine
        print(f"Patricia 5.1, уровень {PATRICIA_SKILL_LEVEL}/21.")
    
    def calibrate_screen(self):
        """Калибровка области экрана с шахматной доской"""
        print("Калибровка шахматной доски...")
        print("Наведите курсор на левый верхний угол доски и нажмите Enter")
        input()
        top_left = pyautogui.position()
        
        print("Наведите курсор на правый нижний угол доски и нажмите Enter")
        input()
        bottom_right = pyautogui.position()
        
        self.screen_region = {
            'left': top_left.x,
            'top': top_left.y,
            'width': bottom_right.x - top_left.x,
            'height': bottom_right.y - top_left.y
        }
        
        print(f"Область доски: {self.screen_region}")
        with open('screen.txt', 'w') as f:
            f.write(str(self.screen_region))

        return self.screen_region
    
    def capture_board(self):
        """Захват изображения шахматной доски"""
        if not self.screen_region:
            return None
            
        # with mss.mss() as sct:
        #     screenshot = sct.grab(self.screen_region)
        #     img = np.array(screenshot)
        #     return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        bbox = (
            self.screen_region["left"],
            self.screen_region["top"],
            self.screen_region["left"] + self.screen_region["width"],
            self.screen_region["top"] + self.screen_region["height"],
        )
        screenshot = ImageGrab.grab(
            bbox=bbox,
            scale_down=True  # Retina screen captures at 1x by default
        )
        img = np.array(screenshot)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    
    def preprocess_image(self, image):
        """Предобработка изображения для анализа"""
        # Конвертация в grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Применение Gaussian blur для уменьшения шума
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Бинаризация
        _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def detect_board_state(self, image, who):
        board, _ = self.recognize_board(image, who)
        return board

    def recognize_board(self, image, who, *, allow_incomplete=False, model=None, save_images=True):
        """Определение текущего состояния доски"""
        if model is None:
            if self.board_model is None:
                self.board_model = YOLO(str(CHESS_MODEL_PATH))
            model = self.board_model
        result, = model.predict(image, imgsz=CHESS_MODEL_IMAGE_SIZE,
                                conf=CHESS_MODEL_CONFIDENCE, verbose=False)
        if save_images:
            annotated_image = result.plot()
            save_board_image('result_board_test.png', annotated_image)

        height, width = image.shape[:2]
        cell_width = width / 8
        cell_height = height / 8
        cells = {}
        for left, top, right, bottom, confidence, label in result.boxes.data.tolist():
            row = int((top + bottom) / 2 / cell_height)
            column = int((left + right) / 2 / cell_width)
            if not (0 <= row < 8 and 0 <= column < 8):
                continue

            cell = (row, column)
            if cell not in cells or confidence > cells[cell][0]:
                cells[cell] = (confidence, int(label))

        if len(cells) != 64 and not allow_incomplete:
            raise ValueError(
                f"Распознано {len(cells)} из 64 клеток. "
                "Убедитесь, что доска целиком видна в откалиброванной области."
            )

        field = [[cells.get((row, column), (0, None))[1] for column in range(8)] for row in range(8)]
        missing = {chess.square(column, 7 - row) for row in range(8) for column in range(8)
                   if (row, column) not in cells}
        if save_images and not missing:
            save_board_image('result_board.png', annotated_image)
        if who == 'b':
            field = rotate_field(field)
            missing = {rotate_sq(square) for square in missing}
        return create_board_from_index_array(field), missing

    def find_changes(self, current_state, previous_state):
        """Сопоставляет расположение фигур с результатом легального хода."""
        visible_position = current_state.board_fen()
        if previous_state is None or visible_position == previous_state.board_fen():
            return None

        trial = previous_state.copy(stack=False)
        for move in previous_state.legal_moves:
            trial.push(move)
            if trial.board_fen() == visible_position:
                return move
            trial.pop()
        return None

    def get_opening_move(self, current_state, *, from_snapshot=False):
        """Выбирает легальный ход из дебютной книги Witty Alien."""
        try:
            with chess.polyglot.open_reader(OPENING_BOOK_PATH) as book:
                entries = list(book.find_all(current_state))
                if not entries and from_snapshot:
                    # Права на рокировку со снимка неизвестны. Проверяем
                    # возможные права только для поиска по ключу книги.
                    lookup = current_state.copy(stack=False)
                    lookup.castling_rights = chess.BB_CORNERS
                    lookup.castling_rights = lookup.clean_castling_rights()
                    if lookup.castling_rights != current_state.castling_rights:
                        entries = [entry for entry in book.find_all(lookup)
                                   if current_state.is_legal(entry.move)]
        except (OSError, ValueError) as error:
            print(f"Не удалось открыть дебютную книгу Witty Alien: {error}")
            return None

        if entries:
            entry = choices(entries, weights=[entry.weight for entry in entries])[0]
            return entry.move
        return None

    def get_best_move(self, current_state, time_limit=1.0, *, from_snapshot=False):
        """Выбирает ход из дебютной книги или запускает поиск Patricia."""
        engine = self.engine
        if engine is None:
            return None

        book_move = self.get_opening_move(current_state, from_snapshot=from_snapshot)
        if book_move is not None:
            print(f"Дебютная книга Witty Alien: {current_state.san(book_move)}")
            return book_move

        try:
            result = engine.play(current_state, chess.engine.Limit(time=time_limit))
        except chess.engine.EngineTerminatedError as error:
            if self.engine is engine:
                engine.close()
                self.engine = None
                print(f"Patricia завершилась: {error}")
            return None
        except TimeoutError:
            print("Patricia не ответила вовремя.")
            return None
        except chess.engine.EngineError as error:
            print(f"Ошибка Patricia: {error}")
            return None

        if result.move is None:
            print("Patricia не вернула ход.")
        return result.move
    
    def execute_move(self, move, who):
        """Выполнение хода на экране"""
        if not move:
            return
            
        # Преобразование хода в координаты экрана
        from_square = move.from_square
        to_square = move.to_square
        

        if who == 'b':
            from_square = rotate_sq(from_square)
            to_square = rotate_sq(to_square)
        
        # Конвертация шахматных координат в пиксели
        from_x, from_y = self.square_to_pixels(from_square)
        to_x, to_y = self.square_to_pixels(to_square)
        
        # Выполнение drag-and-drop
        pyautogui.moveTo(from_x, from_y)
        pyautogui.mouseDown()
        time.sleep(0.1)
        pyautogui.moveTo(to_x, to_y)
        pyautogui.mouseUp()
        
        print(f"Выполнен ход: {move}")
    
    def square_to_pixels(self, square):
        """Конвертация шахматного поля в координаты экрана"""
        if not self.screen_region:
            return (0, 0)
            
        # Получаем координаты поля (0-7, 0-7)
        file_idx = square % 8
        rank_idx = 7 - (square // 8)  # Инвертируем rank для правильного отображения
        
        # Вычисляем пиксельные координаты
        square_width = self.screen_region['width'] / 8
        square_height = self.screen_region['height'] / 8
        
        x = self.screen_region['left'] + (file_idx * square_width) + (square_width / 2)
        y = self.screen_region['top'] + (rank_idx * square_height) + (square_height / 2)
        
        return (int(x), int(y))
    
    def monitor_opponent_move(self, who):
        """Мониторинг ходов противника"""
        while self.is_running:
            try:
                image = self.capture_board()
                if image is not None:
                    self.update_game(self.detect_board_state(image, who), who)
            except Exception as error:
                print(f"Ошибка в мониторинге: {error}")
            time.sleep(0.5)

    def update_game(self, snapshot, who):
        """Сверяет снимок с партией, сохраняя права на рокировку между ходами."""
        our_color = who == 'w'
        board = self.last_board_state
        if board is None:
            if snapshot.board_fen() == chess.STARTING_BOARD_FEN:
                board = chess.Board()
            else:
                board = snapshot.copy(stack=False)
                board.turn = our_color
                if board.status() == chess.STATUS_OPPOSITE_CHECK:
                    board.turn = not our_color
                if not board.is_valid():
                    return

                # В середине партии возможные права соперника нужны только
                # для распознавания уже сделанной рокировки по снимку.
                board.castling_rights = chess.BB_RANK_8 if our_color else chess.BB_RANK_1
                board.castling_rights = board.clean_castling_rights()
                self.unconfirmed_castling_rights = board.castling_rights
            self.last_board_state = board
        else:
            move = self.find_changes(snapshot, board)
            if move is None:
                return
            if board.turn != our_color:
                print(f"Обнаружен ход противника: {move}")
            board.push(move)

        if board.turn == our_color and not board.is_game_over():
            self.make_our_move(board, who)

    def make_our_move(self, current_state, who):
        """Выполнение нашего хода"""
        print("Поиск лучшего хода...")
        engine_state = current_state
        if self.unconfirmed_castling_rights:
            # Движок получает только подтверждённые права на рокировку.
            engine_state = current_state.copy(stack=False)
            engine_state.castling_rights &= ~self.unconfirmed_castling_rights
        from_snapshot = current_state.root().board_fen() != chess.STARTING_BOARD_FEN
        best_move = self.get_best_move(engine_state, from_snapshot=from_snapshot)

        if best_move and best_move in current_state.legal_moves:
            self.execute_move(best_move, who)
            current_state.push(best_move)
            print(f"Сделан ход: {best_move}")
        else:
            print("Не удалось найти допустимый ход")

    def calibrate(self):
        self.calibrate_screen()

    def run_move_session(self, who):
        """Рассчитывает ход по каждому нажатию Enter."""
        # Загрузка области экрана
        try:
            with open('screen.txt') as f:
                self.screen_region = eval(f.read())
        except Exception as e:
            print(f"Не удалось загрузить screen.txt: {e}")
            print("Сначала выполните калибровку (пункт 2).")
            return

        try:
            while True:
                if not input("Enter — рассчитать ход, Ctrl+C — выйти. ").strip():
                    self.run_single_move(who)
        except (EOFError, KeyboardInterrupt):
            print("\nВыход из режима расчёта хода.")
        finally:
            engine = self.engine
            self.engine = None
            if engine is not None:
                try:
                    engine.quit()
                except (chess.engine.EngineError, TimeoutError):
                    engine.close()

    def run_single_move(self, who):
        """Считывает текущую позицию и выводит ход движка."""
        # Захват доски
        print("Захват доски...")
        image = self.capture_board()
        if image is None:
            print("Не удалось захватить изображение доски")
            return

        # Распознавание позиции
        print("Распознавание позиции...")
        try:
            state = self.detect_board_state(image, who)
        except Exception as e:
            print(f"Ошибка распознавания: {e}")
            return

        # Выставляем правильную очередь хода
        turn = 'w' if who == 'w' else 'b'
        state = chess.Board(change_fen_turn(state.fen(), turn))

        print(f"\nТекущая позиция:\n{state}")
        print(f"FEN: {state.fen()}")
        print(f"Ход: {'белые' if turn == 'w' else 'чёрные'}")

        status = state.status()
        if status != chess.STATUS_VALID:
            print(f"Распознана недопустимая позиция ({status.name}). Проверьте доску и выбранный цвет.")
            return

        if state.is_game_over():
            print("Игра уже окончена.")
            return

        # Поиск лучшего хода
        if self.engine is None:
            self.setup_engine()
            if self.engine is None:
                return

        print("\nПоиск лучшего хода...")
        best_move = self.get_best_move(state, from_snapshot=True)

        if best_move is None:
            return

        if best_move not in state.legal_moves:
            print(f"Движок вернул недопустимый ход: {best_move}")
            return

        # Вывод информации о ходе
        san = state.san(best_move)
        print(f"\nЛучший ход: {best_move} ({san})")
        print(f"  Откуда: {chess.square_name(best_move.from_square)}")
        print(f"  Куда:   {chess.square_name(best_move.to_square)}")
        if state.is_capture(best_move):
            print("  Тип:    взятие")
        if state.is_castling(best_move):
            print("  Тип:    рокировка")
        if best_move.promotion:
            print(f"  Тип:    превращение в {chess.piece_name(best_move.promotion)}")

        print("Готово.")

    def run_analysis(self):
        try:
            self.screen_region = literal_eval(Path('screen.txt').read_text(encoding='utf-8'))
        except (OSError, ValueError, SyntaxError) as error:
            print(f"Не удалось загрузить область доски: {error}")
            print("Сначала выполните калибровку (пункт 2).")
            return

        print("Оставьте доску видимой в откалиброванной области.")
        try:
            turn = input("Чей ход (w — белые, b — чёрные): ").strip().lower()
            bottom = input("Кто внизу доски (w/b, Enter — белые): ").strip().lower() or 'w'
        except (EOFError, KeyboardInterrupt):
            return
        if turn not in ('w', 'b') or bottom not in ('w', 'b'):
            print("Укажите w для белых или b для чёрных.")
            return

        try:
            read_position = partial(self.read_analysis_position, bottom=bottom)
            board, missing = read_position(self.capture_board(), turn == 'w')
        except Exception as error:
            print(f"Не удалось распознать доску: {error}")
            return

        from game_analysis import show_analysis

        engine_path = Path(__file__).resolve().parent / 'stockfish' / 'stockfish-macos-universal'
        try:
            self.setup_engine()
            show_analysis(board, bottom == 'w', engine_path, missing,
                          capture=self.capture_board, read_position=read_position,
                          match_move=self.find_changes, screen_region=self.screen_region,
                          find_patricia_move=self.get_best_move if self.engine is not None else None)
        except (OSError, chess.engine.EngineError, TimeoutError) as error:
            print(f"Не удалось запустить анализ: {error}")
        finally:
            engine, self.engine = self.engine, None
            if engine is not None:
                engine.close()

    def read_analysis_position(self, image, white_to_move, *, bottom, model=None, save_images=True):
        if image is None:
            raise ValueError("Не удалось захватить изображение доски.")
        board, missing = self.recognize_board(image, bottom, allow_incomplete=True,
                                              model=model, save_images=save_images)
        board.turn = white_to_move
        board.castling_rights = chess.BB_CORNERS
        board.castling_rights = board.clean_castling_rights()
        return board, missing

    def start(self, who):
        """Запуск бота"""
        print("Запуск шахматного бота...")
        
        # Калибровка
        with open('screen.txt') as f:
            self.screen_region = eval(f.read())
        
        # Настройка движка
        self.setup_engine()
        
        if not self.engine:
            print("Ошибка: шахматный движок не доступен")
            return
        
        self.last_board_state = None
        self.unconfirmed_castling_rights = chess.BB_EMPTY
        self.is_running = True
        
        # Запуск мониторинга в отдельном потоке
        monitor_thread = threading.Thread(target=self.monitor_opponent_move, args=(who,))
        monitor_thread.daemon = True
        monitor_thread.start()
        
        print("Бот запущен. Нажмите Ctrl+C для остановки.")
        
        try:
            while self.is_running:
                time.sleep(1)
        except KeyboardInterrupt:
            self.stop()
    
    def stop(self):
        """Остановка бота"""
        print("Остановка бота...")
        self.is_running = False
        if self.engine:
            self.engine.quit()

def main():
    bot = ChessBot()

    print("Шахматный бот")
    print("1. Запустить бота")
    print("2. Калибровка")
    print("3. Ход движка по Enter")
    print("4. Анализ партии")
    print("5. Выход")

    choice = input("Выберите опцию: ").strip()

    if choice == "1":
        who_moves = 'w' if input('who moves (w/b): ').strip().lower() == 'w' else 'b'
        bot.start(who_moves)
    elif choice == "2":
        bot.calibrate()
    elif choice == "3":
        who_moves = 'w' if input('who moves (w/b): ').strip().lower() == 'w' else 'b'
        bot.run_move_session(who_moves)
    elif choice == "4":
        bot.run_analysis()
    else:
        print("Выход")

if __name__ == "__main__":
    main()
