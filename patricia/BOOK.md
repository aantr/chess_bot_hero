# Дебютная книга Witty Alien

Книга `witty_alien.bin` в формате Polyglot собрана из 13 710 публичных партий [Witty_Alien](https://www.chess.com/member/witty_alien) в стандартные шахматы за июнь–ноябрь 2026 года. Источник данных — [открытый архив Chess.com](https://api.chess.com/pub/player/witty_alien/games/archives).

Веса ходов соответствуют частоте, с которой сам Witty Alien играл их в первых десяти ходах за белых или чёрных. В общий репертуар вошли ходы, встретившиеся хотя бы в трёх партиях. Для [Alien Gambit](https://www.chess.com/openings/Caro-Kann-Defense-Alien-Gambit) приоритет получили `1.e4`, `2.d4`, `3.Nc3` или `3.Nd2`, затем `4.Nxe4`, `5.Ng5` и `6.Nxf7`, если соперник следует этому варианту. В исходной выборке 538 партий дошли до этой жертвы в указанном порядке ходов.

В пунктах 1 и 3 бот берёт легальный ход из книги, если позиция в ней есть. В остальных позициях ход рассчитывает [Patricia 5.1](https://github.com/Adam-Kulju/Patricia/releases/tag/5.1).
