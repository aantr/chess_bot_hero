"""Интерактивная доска для анализа позиции из снимка экрана."""

from concurrent.futures import ThreadPoolExecutor
from math import hypot, tanh
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont

import chess
import chess.engine
from PIL import Image, ImageColor, ImageDraw, ImageTk

from analysis_hotkey import RefreshHotkey, SHORTCUT_LABEL


CELL = 62
BOARD = CELL * 8
AUTO_REFRESH_MS = 2000
HOTKEY_POLL_MS = 20
LIGHT, DARK = '#ebecd3', '#7a945a'
BACKGROUND, FOREGROUND, MUTED = '#172328', '#f3eddf', '#b6c4c6'
MOVE_STYLES = (('#ffa440', 0), ('#62d8ef', -12), ('#d4acff', 12))
PATRICIA_ARROW_ALPHA = 179
COLOR_NAME = {chess.WHITE: 'Белые', chess.BLACK: 'Чёрные'}
PROMOTION_NAME = {chess.QUEEN: 'Ферзь', chess.ROOK: 'Ладья',
                  chess.BISHOP: 'Слон', chess.KNIGHT: 'Конь'}
PIECE_ROWS = ((chess.WHITE, 'KQRBNP'), (chess.BLACK, 'kqrbnp'))
POSITION_ERRORS = {
    chess.STATUS_NO_WHITE_KING: 'Поставьте белого короля.',
    chess.STATUS_NO_BLACK_KING: 'Поставьте чёрного короля.',
    chess.STATUS_TOO_MANY_KINGS: 'Оставьте по одному королю каждого цвета.',
    chess.STATUS_PAWNS_ON_BACKRANK: 'Уберите пешки с первой и восьмой горизонталей.',
    chess.STATUS_OPPOSITE_CHECK: 'Король стороны, которая ждёт хода, под шахом.',
}


def evaluation_label(score):
    mate = score.mate()
    if mate is not None:
        leader = score > chess.engine.Cp(0)
        return float(leader), f'{COLOR_NAME[leader]} ставят мат · M{abs(mate)}'

    centipawns = score.score()
    share = 0.5 + 0.5 * tanh(centipawns / 400)
    balance = COLOR_NAME[centipawns > 0] + ' лучше' if centipawns else 'Равная позиция'
    return share, f'{balance} · {centipawns / 100:+.2f}'


class AnalysisWindow:
    def __init__(self, root, board, white_at_bottom, engine, missing, *,
                 capture, read_position, match_move, screen_region, find_patricia_move=None):
        self.root = root
        self.board = board
        self.white_at_bottom = white_at_bottom
        self.engine = engine
        self.find_patricia_move = find_patricia_move
        self.infer_castling_on_edit = True
        self.capture = capture
        self.read_position = read_position
        self.match_move = match_move
        self.screen_region = screen_region
        self.snapshot_turn = tk.BooleanVar(master=root, value=board.turn)
        self.snapshot_status = tk.StringVar(master=root)
        self.hotkey = None
        self.hotkey_timer = None
        self.snapshot_timer = None
        self.snapshot_future = None
        self.auto_refresh = tk.BooleanVar(master=root, value=False)
        self.auto_timer = None
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.patricia_worker = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.patricia_future = None
        self.poll = None
        self.selected = None
        self.pressed = None
        self.top_moves: dict[chess.Move, float | None] = {}
        self.patricia_move: chess.Move | None = None
        self.win_label_font = tkfont.Font(root=root, family='Menlo', size=11, weight='bold')
        self.white_share = 0.5
        self.arrow_image = None
        self.missing_squares = set(missing)
        self.draft = None
        self.draft_missing = set()
        self.piece_images, self.palette_images = self.load_piece_images()

        root.title('Анализ партии')
        root.configure(background=BACKGROUND)
        root.resizable(False, False)
        root.protocol('WM_DELETE_WINDOW', root.quit)
        root.bind('<BackSpace>', lambda event: self.undo())
        panel = tk.Frame(root, background=BACKGROUND, padx=22, pady=17)
        panel.pack()

        header = tk.Frame(panel, bg=BACKGROUND)
        header.grid(row=0, column=0, sticky='ew')
        title = tk.Label(header, text='Анализ партии', font=('Helvetica Neue', 25, 'bold'),
                         bg=BACKGROUND, fg=FOREGROUND)
        title.pack(side='left')
        actions = tk.Frame(header, bg=BACKGROUND)
        actions.pack(side='right', padx=(10, 0))
        self.edit_button = tk.Button(actions, text='Исправить фигуры', command=self.begin_edit)
        self.edit_button.pack(side='left')
        self.undo_button = tk.Button(actions, text='Отменить ход', command=self.undo)
        self.undo_button.pack(side='left')
        self.turn_text = tk.StringVar(master=root)
        subtitle = tk.Label(panel, textvariable=self.turn_text, font=('Helvetica Neue', 14),
                            bg=BACKGROUND, fg=MUTED)
        subtitle.grid(row=1, column=0, sticky='w', pady=(0, 10))
        options = tk.Frame(panel, bg=BACKGROUND)
        options.grid(row=1, column=0, sticky='e', pady=(0, 10))
        tk.Checkbutton(options, text='Автообновление', variable=self.auto_refresh,
                       command=self.toggle_auto_refresh, bg=BACKGROUND, fg=FOREGROUND).pack(side='left')
        self.rights_button = tk.Button(options, text='Рокировка и взятие на проходе',
                                       command=self.edit_position_rights)
        self.rights_button.pack(side='left')

        refresh_controls = tk.Frame(panel, bg=BACKGROUND)
        refresh_controls.grid(row=2, column=0, sticky='e', pady=(0, 10))
        tk.Label(panel, textvariable=self.snapshot_status, bg=BACKGROUND, fg=MUTED,
                 font=('Helvetica Neue', 11)).grid(row=2, column=0, sticky='w', pady=(0, 10))
        tk.Label(refresh_controls, text='Ход на снимке', bg=BACKGROUND, fg=MUTED).pack(side='left')
        for color in (chess.WHITE, chess.BLACK):
            tk.Radiobutton(refresh_controls, text=COLOR_NAME[color], variable=self.snapshot_turn, value=color,
                           bg=BACKGROUND, fg=FOREGROUND).pack(side='left')
        self.refresh_button = tk.Button(refresh_controls, text='Обновить снимок', command=self.refresh_snapshot)
        self.refresh_button.pack(side='left', padx=(6, 0))
        if root.tk.call('tk', 'windowingsystem') == 'aqua':
            try:
                self.hotkey = RefreshHotkey()
            except (OSError, AttributeError) as error:
                print(f'Не удалось назначить {SHORTCUT_LABEL}: {error}')
            else:
                self.refresh_button.configure(text=f'Обновить снимок  {SHORTCUT_LABEL}')
                self.hotkey_timer = root.after(HOTKEY_POLL_MS, self.poll_hotkey)

        self.canvas = tk.Canvas(panel, width=BOARD + 47, height=BOARD, bg=BACKGROUND,
                                borderwidth=0, highlightthickness=0, cursor='hand2')
        self.canvas.grid(row=3, column=0)
        self.canvas.bind('<ButtonPress-1>', self.press_square)
        self.canvas.bind('<ButtonRelease-1>', self.release_square)
        self.promotion_menu = tk.Menu(self.canvas, tearoff=False)

        self.move_text = tk.StringVar(master=root)
        self.score_text = tk.StringVar(master=root)
        self.analysis_footer = tk.Frame(panel, bg=BACKGROUND)
        self.analysis_footer.grid(row=4, column=0, sticky='ew', pady=(12, 0))
        move_list = tk.Frame(self.analysis_footer, bg=BACKGROUND)
        move_list.pack(side='left')
        move_font = ('Helvetica Neue', 15, 'bold')
        tk.Label(move_list, textvariable=self.move_text, font=move_font,
                 bg=BACKGROUND, fg=FOREGROUND).grid(row=0, column=0, sticky='w')
        self.move_labels = []
        for rank, (color, _) in enumerate(MOVE_STYLES, start=1):
            label = tk.Label(move_list, font=move_font, bg=BACKGROUND, fg=color)
            label.grid(row=0, column=rank, sticky='w', padx=(0, 10))
            label.grid_remove()
            self.move_labels.append(label)
        tk.Label(self.analysis_footer, textvariable=self.score_text, font=('Helvetica Neue', 14),
                 bg=BACKGROUND, fg=MUTED).pack(side='right')
        self.build_editor(panel)
        self.request_analysis()
        if self.needs_correction():
            self.begin_edit()

    def load_piece_images(self):
        # Спрайты в атласе взяты из image.png и размеченных кадров chess_dataset.
        pieces, palette = {}, {}
        with Image.open(Path(__file__).with_name('analysis_theme.png')) as atlas:
            tile = atlas.height // 2
            for row, (color, symbols) in enumerate(PIECE_ROWS):
                for column, symbol in enumerate(symbols):
                    x, y = column * tile, row * tile
                    piece = atlas.crop((x, y, x + tile, y + tile))
                    pieces[symbol] = ImageTk.PhotoImage(piece.resize((CELL, CELL), Image.Resampling.LANCZOS),
                                                       master=self.root)
                    icon = Image.new('RGBA', (27, 27), DARK if color else LIGHT)
                    icon.alpha_composite(piece.resize(icon.size, Image.Resampling.LANCZOS))
                    palette[symbol] = ImageTk.PhotoImage(icon, master=self.root)
        return pieces, palette

    def poll_hotkey(self):
        if self.hotkey.take_request():
            self.refresh_snapshot()
        self.hotkey_timer = self.root.after(HOTKEY_POLL_MS, self.poll_hotkey)

    def toggle_auto_refresh(self):
        if self.auto_timer is not None:
            self.root.after_cancel(self.auto_timer)
            self.auto_timer = None
        self.snapshot_status.set('')
        if self.auto_refresh.get():
            self.poll_auto_refresh()

    def auto_refresh_paused(self):
        return (self.draft is not None or bool(self.board.move_stack) or self.needs_correction()
                or self.selected is not None or self.pressed is not None or self.root.grab_current() is not None)

    def poll_auto_refresh(self):
        self.auto_timer = self.root.after(AUTO_REFRESH_MS, self.poll_auto_refresh)
        if self.auto_refresh_paused():
            self.snapshot_status.set('Авто на паузе')
        else:
            self.refresh_snapshot(automatic=True)

    def refresh_snapshot(self, *, automatic=False):
        if self.refresh_button.cget('state') != 'normal' or self.root.grab_current() is not None:
            return
        if not automatic:
            self.snapshot_status.set('')
        self.refresh_button.configure(state='disabled')
        opacity = None
        if self.overlaps_source_board():
            # Прозрачность исключает окно из снимка, сохраняя фокус другого приложения.
            opacity = self.root.attributes('-alpha')
            self.root.attributes('-alpha', 0)
        self.snapshot_timer = self.root.after(80 if opacity is not None else 0,
                                              self.capture_new_position, self.snapshot_turn.get(), opacity, automatic)

    def overlaps_source_board(self):
        if self.root.state() != 'normal':
            return False
        region = self.screen_region
        left, top = self.root.winfo_rootx(), self.root.winfo_rooty()
        right, bottom = left + self.root.winfo_width(), top + self.root.winfo_height()
        # Учитываем рамку и заголовок окна за пределами клиентской области.
        return (left - 8 < region['left'] + region['width'] and right + 8 > region['left']
                and top - 40 < region['top'] + region['height'] and bottom + 8 > region['top'])

    def capture_new_position(self, white_to_move, opacity, automatic):
        self.snapshot_timer = None
        try:
            image = self.capture()
        except Exception as error:
            self.snapshot_error(error, automatic)
            return
        finally:
            if opacity is not None:
                self.root.attributes('-alpha', opacity)

        self.snapshot_future = self.worker.submit(self.read_position, image, white_to_move,
                                                  save_images=not automatic)
        self.snapshot_timer = self.root.after(60, self.finish_snapshot, automatic)

    def snapshot_error(self, error, automatic):
        self.refresh_button.configure(state='normal')
        self.snapshot_status.set('Ошибка снимка')
        if not automatic:
            print(f'Не удалось загрузить новую позицию: {error}')

    def finish_snapshot(self, automatic):
        if not self.snapshot_future.done():
            self.snapshot_timer = self.root.after(60, self.finish_snapshot, automatic)
            return
        self.snapshot_timer = None
        future, self.snapshot_future = self.snapshot_future, None
        self.refresh_button.configure(state='normal')
        if automatic and (not self.auto_refresh.get() or self.auto_refresh_paused()):
            return
        try:
            board, missing = future.result()
        except Exception as error:
            self.snapshot_error(error, automatic)
            return

        if automatic:
            self.follow_snapshot(board, missing)
            return

        self.snapshot_status.set('')
        self.board = board
        self.infer_castling_on_edit = True
        self.missing_squares = set(missing)
        self.top_moves.clear()
        self.patricia_move = None
        self.cancel_edit()
        self.request_analysis()
        if self.needs_correction():
            self.begin_edit()

    def follow_snapshot(self, board, missing):
        if missing:
            self.snapshot_status.set('Неполный снимок')
            return
        if board.board_fen() == self.board.board_fen():
            self.snapshot_status.set('')
            return
        move = self.match_move(board, self.board)
        if move is None:
            self.refresh_snapshot()
            self.snapshot_status.set('Обновляю снимок…')
            return
        self.board.push(move)
        self.infer_castling_on_edit = False
        # Отмена в окне анализа относится только к ходам, сделанным на этой доске.
        self.board.clear_stack()
        self.snapshot_status.set('')
        self.request_analysis()

    def build_editor(self, panel):
        self.editor = tk.Frame(panel, bg=BACKGROUND)
        self.editor.grid(row=4, column=0, sticky='ew', pady=(10, 0))
        self.editor.grid_remove()
        self.tool = tk.StringVar(master=self.root, value='move')
        self.edit_message = tk.StringVar(master=self.root)
        tools = tk.Frame(self.editor, bg=BACKGROUND)
        tools.grid(row=0, column=0, rowspan=2, padx=(0, 10))
        for label, value in (('Переставить', 'move'), ('Убрать', 'erase')):
            tk.Radiobutton(tools, text=label, variable=self.tool, value=value,
                           bg=BACKGROUND, fg=FOREGROUND, command=self.change_tool).pack(anchor='w')

        for row, (color, symbols) in enumerate(PIECE_ROWS):
            tk.Label(self.editor, text=COLOR_NAME[color], bg=BACKGROUND, fg=FOREGROUND).grid(
                row=row, column=1, sticky='w', padx=(0, 5))
            for column, symbol in enumerate(symbols, start=2):
                tk.Radiobutton(self.editor, image=self.palette_images[symbol],
                               variable=self.tool, value=symbol, indicatoron=False, padx=3, pady=1,
                               command=self.change_tool).grid(row=row, column=column)

        buttons = tk.Frame(self.editor, bg=BACKGROUND)
        buttons.grid(row=0, column=8, rowspan=2, padx=(12, 0), sticky='e')
        self.editor.columnconfigure(8, weight=1)
        tk.Button(buttons, text='Применить', command=self.apply_edit).pack(fill='x')
        tk.Button(buttons, text='Отмена', command=self.cancel_edit).pack(fill='x')
        tk.Label(self.editor, textvariable=self.edit_message, wraplength=BOARD + 40,
                 justify='left', bg=BACKGROUND, fg=MUTED).grid(row=2, column=0, columnspan=9, sticky='w')

    def needs_correction(self):
        return bool(self.missing_squares) or not self.board.is_valid()

    def begin_edit(self):
        if self.board.move_stack or self.draft is not None:
            return
        self.draft = self.board.copy(stack=False)
        self.draft_missing = self.missing_squares.copy()
        self.tool.set('move')
        self.pressed = None
        self.analysis_footer.grid_remove()
        self.editor.grid()
        self.change_tool()

    def change_tool(self):
        self.selected = None
        self.editor_hint()
        self.draw()

    def editor_hint(self):
        tool = self.tool.get()
        if self.draft_missing:
            message = 'Проверьте выделенные клетки. Пока они считаются пустыми.'
        elif tool == 'move':
            message = 'Выберите фигуру и клетку назначения. Две фигуры на выбранных клетках поменяются местами.'
        elif tool == 'erase':
            message = 'Щёлкните по фигуре, которую хотите убрать.'
        else:
            message = 'Щёлкните по клетке, чтобы поставить выбранную фигуру.'
        self.edit_message.set(message)

    def apply_edit(self):
        candidate = self.draft.copy(stack=False)
        if self.infer_castling_on_edit:
            candidate.castling_rights = chess.BB_CORNERS
        candidate.castling_rights = candidate.clean_castling_rights()
        if candidate.status() & (chess.STATUS_INVALID_EP_SQUARE | chess.STATUS_IMPOSSIBLE_CHECK):
            candidate.ep_square = None
        status = candidate.status()
        if status != chess.STATUS_VALID:
            messages = [message for flag, message in POSITION_ERRORS.items() if status & flag]
            self.edit_message.set(' '.join(messages) or f'Проверьте расстановку ({status.name}).')
            return

        self.board = candidate
        self.missing_squares.clear()
        self.top_moves.clear()
        self.patricia_move = None
        self.cancel_edit()
        self.request_analysis()

    def cancel_edit(self):
        self.draft = None
        self.draft_missing.clear()
        self.selected = None
        self.pressed = None
        self.editor.grid_remove()
        self.analysis_footer.grid()
        self.draw()

    def display_cell(self, square):
        row, column = 7 - chess.square_rank(square), chess.square_file(square)
        return (row, column) if self.white_at_bottom else (7 - row, 7 - column)

    def square_at(self, x, y):
        if not (0 <= x < BOARD and 0 <= y < BOARD):
            return None
        row, column = y // CELL, x // CELL
        if self.white_at_bottom:
            return chess.square(column, 7 - row)
        return chess.square(7 - column, row)

    def draw(self):
        canvas = self.canvas
        canvas.delete('all')
        editing = self.draft is not None
        board = self.draft if editing else self.board
        destinations = set()
        if not editing and self.selected is not None:
            destinations = {move.to_square for move in board.legal_moves if move.from_square == self.selected}
        for square in chess.SQUARES:
            row, column = self.display_cell(square)
            x, y = column * CELL, row * CELL
            light = (row + column) % 2 == 0
            color = '#ddaa54' if square == self.selected else (LIGHT if light else DARK)
            canvas.create_rectangle(x, y, x + CELL, y + CELL, fill=color, width=0)
            if editing and square in self.draft_missing:
                canvas.create_rectangle(x + 2, y + 2, x + CELL - 2, y + CELL - 2,
                                        outline='#db732c', width=3)
            ink = '#374a4c' if light else '#fff3de'
            if column == 0:
                canvas.create_text(x + 5, y + 3, anchor='nw', fill=ink, font=('Menlo', 10),
                                   text=str(chess.square_rank(square) + 1))
            if row == 7:
                canvas.create_text(x + CELL - 5, y + CELL - 3, anchor='se', fill=ink,
                                   font=('Menlo', 10), text=chess.FILE_NAMES[chess.square_file(square)])
            if square in destinations:
                mid_x, mid_y = x + CELL / 2, y + CELL / 2
                canvas.create_oval(mid_x - 8, mid_y - 8, mid_x + 8, mid_y + 8,
                                   fill='#526760', width=0)

        win_labels = self.draw_arrows() if not editing else ()
        for square, piece in board.piece_map().items():
            row, column = self.display_cell(square)
            x, y = (column + 0.5) * CELL, (row + 0.5) * CELL
            canvas.create_image(x, y, image=self.piece_images[piece.symbol()])
        self.draw_win_labels(win_labels)

        unfinished = self.needs_correction()
        turn = 'Ход белых' if board.turn else 'Ход чёрных'
        if editing:
            turn = 'Редактор позиции'
        elif not unfinished:
            self.draw_evaluation_bar()
            if board.is_game_over():
                turn = 'Партия завершена'
        self.turn_text.set(turn)
        has_moves = bool(self.board.move_stack)
        self.edit_button.configure(state='disabled' if editing or has_moves else 'normal')
        self.undo_button.configure(state='normal' if has_moves and not editing else 'disabled')
        self.rights_button.configure(state='disabled' if editing or has_moves or unfinished else 'normal')

    def draw_evaluation_bar(self):
        width, bar_x = 29, BOARD + 15
        top_share = 1 - self.white_share if self.white_at_bottom else self.white_share
        top, bottom = ('#101719', '#fffdf5') if self.white_at_bottom else ('#fffdf5', '#101719')
        split = round(BOARD * top_share)
        self.canvas.create_rectangle(bar_x, 0, bar_x + width, BOARD, fill=bottom, width=0)
        self.canvas.create_rectangle(bar_x, 0, bar_x + width, split, fill=top, width=0)
        self.canvas.create_rectangle(bar_x, 0, bar_x + width, BOARD - 1, outline='#91a0a0', width=1)

    def draw_arrows(self):
        if not self.top_moves and self.patricia_move is None:
            self.arrow_image = None
            return ()
        overlay = Image.new('RGBA', (BOARD, BOARD))
        drawing = ImageDraw.Draw(overlay)
        styled_moves = tuple(zip(self.top_moves.items(), MOVE_STYLES))
        if self.patricia_move is not None:
            move = self.patricia_move
            # Разводим стрелки, если движки выбрали те же клетки.
            offsets = [offset for (other, _), (_, offset) in styled_moves
                       if (other.from_square, other.to_square) == (move.from_square, move.to_square)]
            offset = min((min(offsets) - 20, max(offsets) + 20), key=abs) if offsets else 0
            self.draw_arrow(drawing, move, '#000000', offset, alpha=PATRICIA_ARROW_ALPHA,
                            outline=(0, 0, 0, PATRICIA_ARROW_ALPHA))
        labels = []
        for (move, chance), (color, offset) in reversed(styled_moves):
            anchor = self.draw_arrow(drawing, move, color, offset)
            text = '—' if chance is None else f'{chance * 100:.1f}'.removesuffix('.0').replace('.', ',') + '%'
            labels.append((anchor, text, color))
        self.arrow_image = ImageTk.PhotoImage(overlay, master=self.root)
        self.canvas.create_image(0, 0, anchor='nw', image=self.arrow_image)
        return reversed(labels)

    def draw_arrow(self, drawing, move, color, offset, *, alpha=215, outline=(30, 30, 30, 185)):
        start_row, start_column = self.display_cell(move.from_square)
        end_row, end_column = self.display_cell(move.to_square)
        x, y = (start_column + 0.5) * CELL, (start_row + 0.5) * CELL
        dx, dy = (end_column - start_column) * CELL, (end_row - start_row) * CELL
        length = hypot(dx, dy)
        ux, uy = dx / length, dy / length
        x -= uy * offset
        y += ux * offset

        def point(distance, offset):
            return x + ux * distance - uy * offset, y + uy * distance + ux * offset

        tip = length - 10
        head = tip - 21
        vertices = [point(11, -5), point(head, -5), point(head, -13), point(tip, 0),
                    point(head, 13), point(head, 5), point(11, 5)]
        drawing.polygon(vertices, fill=(*ImageColor.getrgb(color), alpha), outline=outline)
        return point(length / 2, 0)

    def draw_win_labels(self, labels):
        half_height = self.win_label_font.metrics('linespace') / 2 + 2
        offsets = ((0, 0), (0, -1), (0, 1), (-1, 0), (1, 0), (0, -2), (0, 2))
        placed = []
        for anchor, text, color in labels:
            half_width = self.win_label_font.measure(text) / 2 + 5
            for dx, dy in offsets:
                x = min(max(anchor[0] + dx * (2 * half_width + 5), half_width + 2), BOARD - half_width - 2)
                y = min(max(anchor[1] + dy * (2 * half_height + 5), half_height + 2), BOARD - half_height - 2)
                bounds = (x - half_width, y - half_height, x + half_width, y + half_height)
                if all(bounds[2] + 3 <= left or bounds[0] >= right + 3 or
                       bounds[3] + 3 <= top or bounds[1] >= bottom + 3
                       for (left, top, right, bottom), _, _, _ in placed):
                    break
            center = (x, y)
            if center != anchor:
                self.canvas.create_line(*anchor, *center, fill=color, width=2)
            placed.append((bounds, center, text, color))

        for bounds, center, text, color in placed:
            self.canvas.create_rectangle(*bounds, fill=BACKGROUND, outline=color)
            self.canvas.create_text(*center, text=text, fill=color, font=self.win_label_font)

    def press_square(self, event):
        self.pressed = self.square_at(event.x, event.y)

    def release_square(self, event):
        square = self.square_at(event.x, event.y)
        source, self.pressed = self.pressed, None
        if source is None or square is None:
            return
        if self.draft is not None:
            self.edit_square(source, square)
            return
        if self.needs_correction():
            return
        if source != square and self.board.color_at(source) == self.board.turn:
            self.selected = source
        if self.board.color_at(square) == self.board.turn:
            self.selected = None if self.selected == square else square
            self.draw()
            return

        moves = [move for move in self.board.legal_moves
                 if move.from_square == self.selected and move.to_square == square]
        if len(moves) == 1:
            self.play(moves[0])
        elif moves:
            menu = self.promotion_menu
            menu.delete(0, 'end')
            for move in moves:
                menu.add_command(label=PROMOTION_NAME[move.promotion],
                                 command=lambda move=move: self.play(move))
            try:
                menu.tk_popup(event.x_root, event.y_root)
            finally:
                menu.grab_release()

    def edit_square(self, source, target):
        tool = self.tool.get()
        if tool == 'move':
            if source != target:
                self.selected = source if self.draft.piece_at(source) else None
            if self.selected is None or self.selected == target:
                self.selected = target if self.draft.piece_at(target) and self.selected != target else None
            else:
                piece = self.draft.piece_at(self.selected)
                self.draft.set_piece_at(self.selected, self.draft.piece_at(target))
                self.draft.set_piece_at(target, piece)
                self.draft_missing.difference_update((self.selected, target))
                self.selected = None
        else:
            piece = None if tool == 'erase' else chess.Piece.from_symbol(tool)
            self.draft.set_piece_at(target, piece)
            self.draft_missing.discard(target)
        self.editor_hint()
        self.draw()

    def play(self, move):
        self.board.push(move)
        self.selected = None
        self.request_analysis()

    def undo(self):
        if self.board.move_stack:
            self.board.pop()
            self.selected = None
            self.request_analysis()

    def edit_position_rights(self):
        dialog = tk.Toplevel(self.root)
        dialog.title('Права исходной позиции')
        dialog.transient(self.root)
        dialog.resizable(False, False)
        form = tk.Frame(dialog, padx=16, pady=14)
        form.pack()

        tk.Label(form, text='Отметьте сохранившиеся права на рокировку.').grid(
            row=0, column=0, columnspan=3, sticky='w', pady=(0, 8))
        available = self.board.copy(stack=False)
        available.castling_rights = chess.BB_CORNERS
        available_rights = available.clean_castling_rights()
        rights = {}
        for row, (color, rooks) in enumerate(
            ((chess.WHITE, (chess.H1, chess.A1)), (chess.BLACK, (chess.H8, chess.A8))), start=1
        ):
            tk.Label(form, text=COLOR_NAME[color]).grid(row=row, column=0, sticky='w')
            for column, (rook, label) in enumerate(zip(rooks, ('Короткая', 'Длинная')), start=1):
                bit = chess.BB_SQUARES[rook]
                value = tk.BooleanVar(master=dialog, value=bool(self.board.castling_rights & bit))
                rights[bit] = value
                checkbox = tk.Checkbutton(form, text=label, variable=value,
                                          state='normal' if available_rights & bit else 'disabled')
                checkbox.grid(row=row, column=column, sticky='w')

        tk.Label(form, text='Клетка взятия на проходе').grid(row=3, column=0, sticky='w', pady=(10, 0))
        entry = tk.Entry(form, width=7)
        entry.grid(row=3, column=1, sticky='w', pady=(10, 0))
        if self.board.ep_square is not None:
            entry.insert(0, chess.square_name(self.board.ep_square))
        tk.Label(form, text='Например, e6. Если взятие недоступно, оставьте поле пустым.').grid(
            row=4, column=0, columnspan=3, sticky='w')
        error_text = tk.StringVar(master=dialog)
        tk.Label(form, textvariable=error_text, fg='#be3535', justify='left', wraplength=360).grid(
            row=5, column=0, columnspan=3, sticky='w')

        def apply():
            castling = sum(bit for bit, value in rights.items() if value.get())
            try:
                self.set_position_rights(castling, entry.get())
            except ValueError as error:
                error_text.set(str(error))
                return
            dialog.destroy()

        buttons = tk.Frame(form)
        buttons.grid(row=6, column=0, columnspan=3, sticky='e', pady=(8, 0))
        tk.Button(buttons, text='Отмена', command=dialog.destroy).pack(side='left')
        tk.Button(buttons, text='Применить', command=apply, default='active').pack(side='left')
        dialog.bind('<Escape>', lambda event: dialog.destroy())
        dialog.bind('<Return>', lambda event: apply())
        dialog.grab_set()
        entry.focus_set()

    def set_position_rights(self, castling, ep_name):
        if self.board.move_stack:
            raise ValueError('Сначала отмените ходы до исходной позиции.')
        candidate = self.board.copy(stack=False)
        candidate.castling_rights = castling
        ep_name = ep_name.strip().lower()
        try:
            candidate.ep_square = chess.parse_square(ep_name) if ep_name not in ('', '-') else None
        except ValueError:
            raise ValueError('Укажите клетку в формате e6 или оставьте поле пустым.') from None

        status = candidate.status()
        if status & chess.STATUS_BAD_CASTLING_RIGHTS:
            raise ValueError('Для выбранной рокировки король и ладья должны стоять на исходных клетках.')
        if status & chess.STATUS_INVALID_EP_SQUARE:
            raise ValueError('Клетка должна соответствовать последнему двойному ходу пешки соперника.')
        if status != chess.STATUS_VALID:
            raise ValueError(f'Права несовместимы с позицией ({status.name}).')

        self.board.castling_rights = candidate.castling_rights
        self.board.ep_square = candidate.ep_square
        self.infer_castling_on_edit = False
        self.selected = None
        self.request_analysis()

    def request_analysis(self):
        if self.poll is not None:
            self.root.after_cancel(self.poll)
            self.poll = None
        if self.future is not None:
            self.future.cancel()
            self.future = None
        if self.patricia_future is not None:
            self.patricia_future.cancel()
            self.patricia_future = None

        self.top_moves.clear()
        self.patricia_move = None
        for label in self.move_labels:
            label.grid_remove()
        self.white_share = 0.5
        if self.needs_correction():
            self.move_text.set('Исправьте расстановку')
            self.score_text.set('Оценка · …')
            self.draw()
            return
        outcome = self.board.outcome()
        if outcome is None:
            self.move_text.set('Расчёт Stockfish…')
            self.score_text.set('Оценка · …')
            self.future = self.worker.submit(self.engine.analyse, self.board.copy(), chess.engine.Limit(time=1),
                                             multipv=len(MOVE_STYLES))
            if self.find_patricia_move is not None:
                self.patricia_future = self.patricia_worker.submit(
                    self.find_patricia_move, self.board.copy())
            self.poll = self.root.after(60, self.finish_analysis)
        else:
            self.move_text.set('Партия завершена')
            if outcome.winner is None:
                self.score_text.set('Ничья')
            else:
                self.white_share = float(outcome.winner)
                self.score_text.set(f'{COLOR_NAME[outcome.winner]} выиграли')
        self.draw()

    def finish_analysis(self):
        self.poll = None
        stockfish_ready = self.future is not None and self.future.done()
        patricia_ready = self.patricia_future is not None and self.patricia_future.done()
        if stockfish_ready:
            self.finish_stockfish()
        if patricia_ready:
            future, self.patricia_future = self.patricia_future, None
            try:
                move = future.result()
            except (OSError, chess.engine.EngineError, TimeoutError) as error:
                print(f'Ошибка анализа Patricia: {error}')
            else:
                if move is not None and self.board.is_legal(move):
                    self.patricia_move = move
        if stockfish_ready or patricia_ready:
            self.draw()
        if self.future is not None or self.patricia_future is not None:
            self.poll = self.root.after(60, self.finish_analysis)

    def finish_stockfish(self):
        future, self.future = self.future, None
        try:
            results = future.result()
        except (OSError, chess.engine.EngineError, TimeoutError) as error:
            self.move_text.set('Ошибка анализа Stockfish')
            self.score_text.set('Оценка недоступна')
            print(f'Ошибка анализа Stockfish: {error}')
        else:
            for result in results[:len(MOVE_STYLES)]:
                line = result.get('pv')
                if line and self.board.is_legal(line[0]) and line[0] not in self.top_moves:
                    wdl = result.get('wdl')
                    self.top_moves[line[0]] = wdl.pov(self.board.turn).winning_chance() if wdl is not None else None
            if self.top_moves:
                self.move_text.set('')
                for rank, (label, move) in enumerate(zip(self.move_labels, self.top_moves), start=1):
                    label.configure(text=f'{rank}. {self.board.san(move)}')
                    label.grid()
            else:
                self.move_text.set('Варианты недоступны')
            score = results[0].get('score') if results else None
            if score is None:
                self.score_text.set('Оценка недоступна')
            else:
                self.white_share, label = evaluation_label(score.white())
                self.score_text.set(label)

    def close(self):
        if self.auto_timer is not None:
            self.root.after_cancel(self.auto_timer)
        if self.hotkey_timer is not None:
            self.root.after_cancel(self.hotkey_timer)
        if self.snapshot_timer is not None:
            self.root.after_cancel(self.snapshot_timer)
        if self.poll is not None:
            self.root.after_cancel(self.poll)
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.patricia_worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def show_analysis(board, white_at_bottom, engine_path, missing, *, capture, read_position, match_move,
                  screen_region, find_patricia_move=None):
    with chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=5) as engine:
        if 'UCI_ShowWDL' in engine.options:
            engine.configure({'UCI_ShowWDL': True})
        try:
            root = tk.Tk()
        except tk.TclError as error:
            raise OSError(f'Не удалось открыть окно анализа: {error}') from error
        window = AnalysisWindow(root, board, white_at_bottom, engine, missing, capture=capture,
                                read_position=read_position, match_move=match_move, screen_region=screen_region,
                                find_patricia_move=find_patricia_move)
        try:
            root.mainloop()
        finally:
            window.close()
