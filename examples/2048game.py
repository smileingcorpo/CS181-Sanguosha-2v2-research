import random
import copy
import statistics
from typing import List, Tuple, Optional

# ============================================================
# 1. 游戏逻辑（保持随机，不固定种子）
# ============================================================

class Game2048:
    def __init__(self, size: int = 4):
        self.size = size
        self.board = [[0] * size for _ in range(size)]
        self.score = 0
        self.add_random_tile()
        self.add_random_tile()

    def add_random_tile(self):
        empty = [(r, c) for r in range(self.size) for c in range(self.size)
                 if self.board[r][c] == 0]
        if not empty:
            return False
        r, c = random.choice(empty)
        self.board[r][c] = 2 if random.random() < 0.9 else 4
        return True

    def compress(self, row):
        return [x for x in row if x != 0]

    def merge(self, row):
        new_row = []
        score = 0
        i = 0
        while i < len(row):
            if i + 1 < len(row) and row[i] == row[i + 1]:
                merged = row[i] * 2
                new_row.append(merged)
                score += merged
                i += 2
            else:
                new_row.append(row[i])
                i += 1
        return new_row, score

    def move_left(self, board):
        new_board = []
        total_score = 0
        for row in board:
            compressed = self.compress(row)
            merged, score = self.merge(compressed)
            merged += [0] * (self.size - len(merged))
            new_board.append(merged)
            total_score += score
        return new_board, total_score

    def move_right(self, board):
        reversed_board = [row[::-1] for row in board]
        new_board, score = self.move_left(reversed_board)
        return [row[::-1] for row in new_board], score

    def transpose(self, board):
        return [list(row) for row in zip(*board)]

    def move_up(self, board):
        transposed = self.transpose(board)
        new_board, score = self.move_left(transposed)
        return self.transpose(new_board), score

    def move_down(self, board):
        transposed = self.transpose(board)
        new_board, score = self.move_right(transposed)
        return self.transpose(new_board), score

    def get_moves(self, board):
        moves = {}
        for name, func in [('left', self.move_left), ('right', self.move_right),
                           ('up', self.move_up), ('down', self.move_down)]:
            new_board, score = func(board)
            if new_board != board:
                moves[name] = (new_board, score)
        return moves

    def is_game_over(self, board=None):
        if board is None:
            board = self.board
        if any(0 in row for row in board):
            return False
        return len(self.get_moves(board)) == 0

    def step(self, direction: str) -> bool:
        moves = self.get_moves(self.board)
        if direction not in moves:
            return False
        self.board, score = moves[direction]
        self.score += score
        self.add_random_tile()
        return True


# ============================================================
# 2. 评估函数
# ============================================================

class Evaluator:
    def __init__(self):
        self.weights = {
            'empty': 2.7,
            'monotonicity': 1.0,
            'max_corner': 1.0,
            'smoothness': 0.1,
            'merge_potential': 0.5,
        }

    def count_empty(self, board):
        return sum(1 for row in board for x in row if x == 0)

    def monotonicity(self, board):
        def mono_line(line):
            inc = sum(1 for i in range(len(line) - 1) if line[i] <= line[i + 1])
            dec = sum(1 for i in range(len(line) - 1) if line[i] >= line[i + 1])
            return max(inc, dec) / (len(line) - 1)
        total = 0
        count = 0
        for row in board:
            total += mono_line(row)
            count += 1
        for col in self.transpose(board):
            total += mono_line(col)
            count += 1
        return total / count

    def transpose(self, board):
        return [list(row) for row in zip(*board)]

    def max_corner(self, board):
        max_val = max(max(row) for row in board)
        corners = [board[0][0], board[0][-1], board[-1][0], board[-1][-1]]
        return 1.0 if max_val in corners else 0.0

    def smoothness(self, board):
        diff = 0
        count = 0
        for r in range(len(board)):
            for c in range(len(board[0]) - 1):
                diff += abs(board[r][c] - board[r][c + 1])
                count += 1
        for r in range(len(board) - 1):
            for c in range(len(board[0])):
                diff += abs(board[r][c] - board[r + 1][c])
                count += 1
        avg_diff = diff / count if count > 0 else 0
        return 1.0 / (1.0 + avg_diff)

    def merge_potential(self, board):
        pairs = 0
        total = 0
        for r in range(len(board)):
            for c in range(len(board[0]) - 1):
                total += 1
                if board[r][c] != 0 and board[r][c] == board[r][c + 1]:
                    pairs += 1
        for r in range(len(board) - 1):
            for c in range(len(board[0])):
                total += 1
                if board[r][c] != 0 and board[r][c] == board[r + 1][c]:
                    pairs += 1
        return pairs / total if total > 0 else 0

    def evaluate(self, board):
        if self.count_empty(board) == 0 and len(Game2048().get_moves(board)) == 0:
            return -10000
        score = 0
        score += self.weights['empty'] * self.count_empty(board)
        score += self.weights['monotonicity'] * self.monotonicity(board) * 10
        score += self.weights['max_corner'] * self.max_corner(board) * 10
        score += self.weights['smoothness'] * self.smoothness(board) * 10
        score += self.weights['merge_potential'] * self.merge_potential(board) * 10
        return score


# ============================================================
# 3. Expectimax AI（确定性决策）
# ============================================================

class ExpectimaxAI:
    def __init__(self, evaluator: Evaluator, depth: int = 3):
        self.evaluator = evaluator
        self.depth = depth
        self.game = Game2048()

    def get_afterstates(self, board):
        moves = self.game.get_moves(board)
        return [(name, new_board, score) for name, (new_board, score) in moves.items()]

    def get_chance_nodes(self, board):
        empty = [(r, c) for r in range(len(board)) for c in range(len(board[0]))
                 if board[r][c] == 0]
        if not empty:
            return [(board, 1.0)]
        results = []
        prob_each = 1.0 / len(empty)
        for r, c in empty:
            for val, val_prob in [(2, 0.9), (4, 0.1)]:
                new_board = copy.deepcopy(board)
                new_board[r][c] = val
                results.append((new_board, prob_each * val_prob))
        return results

    def expectimax(self, board, depth: int, is_player_turn: bool) -> float:
        if depth == 0:
            return self.evaluator.evaluate(board)
        if is_player_turn:
            afterstates = self.get_afterstates(board)
            if not afterstates:
                return self.evaluator.evaluate(board)
            best = -float('inf')
            for _, new_board, score in afterstates:
                val = self.expectimax(new_board, depth - 1, False)
                best = max(best, val)
            return best
        else:
            chance_nodes = self.get_chance_nodes(board)
            if not chance_nodes:
                return self.evaluator.evaluate(board)
            expected = 0.0
            for new_board, prob in chance_nodes:
                val = self.expectimax(new_board, depth - 1, True)
                expected += prob * val
            return expected

    def choose_move(self, board) -> Optional[str]:
        afterstates = self.get_afterstates(board)
        if not afterstates:
            return None
        best_move = None
        best_val = -float('inf')
        for name, new_board, score in afterstates:
            val = self.expectimax(new_board, self.depth - 1, False)
            if val > best_val:
                best_val = val
                best_move = name
        return best_move


# ============================================================
# 4. 单次运行（不固定种子，游戏随机）
# ============================================================

def run_single_game(ai: ExpectimaxAI, max_steps: int = 10000, verbose: bool = False):
    game = Game2048()
    step = 0
    while step < max_steps and not game.is_game_over():
        move = ai.choose_move(game.board)
        if move is None:
            break
        game.step(move)
        step += 1
        if verbose and step % 50 == 0:
            print(f"  步骤 {step}, 分数 {game.score}")
    return game.score, step


# ============================================================
# 5. 多次评估（核心：固定 AI，随机游戏）
# ============================================================

def evaluate_ai(ai: ExpectimaxAI, num_games: int = 20, max_steps: int = 10000):
    print(f"评估 AI（depth={ai.depth}），运行 {num_games} 局...\n")
    scores = []
    steps_list = []

    for i in range(num_games):
        score, steps = run_single_game(ai, max_steps)
        scores.append(score)
        steps_list.append(steps)
        print(f"  第 {i+1:2d} 局: 分数 = {score:6d}, 步数 = {steps:4d}")

    print("\n" + "=" * 50)
    print("统计结果")
    print("=" * 50)
    print(f"  平均分:   {statistics.mean(scores):.1f}")
    print(f"  最高分:   {max(scores)}")
    print(f"  最低分:   {min(scores)}")
    print(f"  中位数:   {statistics.median(scores):.1f}")
    print(f"  标准差:   {statistics.stdev(scores):.1f}" if len(scores) > 1 else "")
    print(f"  平均步数: {statistics.mean(steps_list):.1f}")
    print(f"  最高块:   {max(max(row) for row in [[2**i for i in range(1, 20)]])}")

    return scores


if __name__ == "__main__":
    # 固定 AI 参数，不固定游戏种子
    evaluator = Evaluator()
    ai = ExpectimaxAI(evaluator, depth=4)  # depth=2 较快，可改 3

    # 跑 20 局，统计平均表现
    evaluate_ai(ai, num_games=20, max_steps=10000)