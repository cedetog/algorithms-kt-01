import argparse
import csv
import heapq
import itertools
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter


@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    is_end: bool = False
    frequency: int = 0
    best: tuple[int, str] = (0, "")

    def update_best(self, word: str) -> None:
        candidate = (self.frequency, word) if self.is_end else (0, "")
        self.best = max((candidate, *(child.best for child in self.children.values())))


class Trie:
    def __init__(self) -> None:
        self.root = TrieNode()

    def insert(self, word: str, count: int = 1) -> None:
        word = word.strip().casefold()
        if not word or count <= 0:
            raise ValueError("Нужно непустое слово с положительной частотой")
        node = self.root
        path = [node]
        for char in word:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]
            path.append(node)
        node.is_end = True
        node.frequency += count
        rank = (node.frequency, word)
        for ancestor in path:
            ancestor.best = max(ancestor.best, rank)

    def _find(self, prefix: str) -> TrieNode | None:
        node = self.root
        for char in prefix:
            node = node.children.get(char)
            if node is None:
                return None
        return node

    def search(self, word: str) -> bool:
        node = self._find(word.strip().casefold())
        return node is not None and node.is_end

    def delete(self, word: str) -> bool:
        word = word.strip().casefold()
        node = self.root
        path = [node]
        for char in word:
            node = node.children.get(char)
            if node is None:
                return False
            path.append(node)
        if not node.is_end:
            return False
        node.is_end = False
        node.frequency = 0
        for index in range(len(path) - 1, -1, -1):
            current = path[index]
            current.update_best(word[:index])
            if index > 0 and not current.best[0]:
                del path[index - 1].children[word[index - 1]]
        return True

    def autocomplete(self, prefix: str, limit: int = 5) -> list[str]:
        prefix = prefix.strip().casefold()
        root = self._find(prefix)
        if root is None or limit <= 0:
            return []
        best = []
        stack = [(root, prefix)]
        while stack:
            node, word = stack.pop()
            if len(best) == limit and node.best <= best[0]:
                continue
            if node.is_end:
                item = (node.frequency, word)
                if len(best) < limit:
                    heapq.heappush(best, item)
                elif item > best[0]:
                    heapq.heapreplace(best, item)
            children = sorted(node.children.items(), key=lambda entry: entry[1].best)
            stack.extend((child, word + char) for char, child in children)
        return [word for _, word in sorted(best, reverse=True)]

    def autocomplete_max_heap(self, prefix: str, limit: int = 5) -> list[str]:
        prefix = prefix.strip().casefold()
        root = self._find(prefix)
        if root is None or not root.best[0] or limit <= 0:
            return []
        counter = itertools.count()
        frontier: list[MaxEntry] = []

        def push(rank, word, node):
            heapq.heappush(frontier, MaxEntry(rank, next(counter), word, node))

        push(root.best, prefix, root)
        answers = []
        while frontier and len(answers) < limit:
            item = heapq.heappop(frontier)
            if item.node is None:
                answers.append(item.word)
                continue
            if item.node.is_end:
                push((item.node.frequency, item.word), item.word, None)
            for char, child in item.node.children.items():
                push(child.best, item.word + char, child)
        return answers


@dataclass
class MaxEntry:
    rank: tuple[int, str]
    order: int
    word: str
    node: TrieNode | None

    def __lt__(self, other):
        return (self.rank, -self.order) > (other.rank, -other.order)


@dataclass(frozen=True)
class Request:
    action: str
    query: str


class PriorityQueue:
    def __init__(self) -> None:
        self.entries = []
        self.counter = itertools.count()

    def enqueue(self, request: Request, priority: int) -> None:
        heapq.heappush(self.entries, (-priority, next(self.counter), request))

    def dequeue(self) -> Request:
        return heapq.heappop(self.entries)[-1]

    def __bool__(self) -> bool:
        return bool(self.entries)


def load_words(path: Path) -> Trie:
    trie = Trie()
    with path.open(encoding="utf-8-sig") as file:
        for index, row in enumerate(csv.reader(file, delimiter="\t"), 1):
            if row:
                if len(row) != 2:
                    raise ValueError(f"{path.name}, строка {index}: нужны слово и частота")
                trie.insert(row[0], int(row[1]))
    return trie


def run_queue(trie: Trie, queue: PriorityQueue, autocomplete):
    while queue:
        request = queue.dequeue()
        if request.action == "delete":
            yield request, trie.delete(request.query)
        elif request.action == "autocomplete":
            yield request, autocomplete(request.query)
        else:
            raise ValueError(f"Неизвестная операция: {request.action}")


def measure(trie: Trie, size: int = 10000) -> None:
    prefixes = ("b", "app", "ba", "bi", "c", "")
    outputs = []
    for name, method in (("min-heap", trie.autocomplete), ("max-heap", trie.autocomplete_max_heap)):
        queue = PriorityQueue()
        start = perf_counter()
        for index in range(size):
            queue.enqueue(Request("autocomplete", prefixes[index % len(prefixes)]), index % 2)
        answers = [result for _, result in run_queue(trie, queue, method)]
        elapsed = perf_counter() - start
        outputs.append(answers)
        print(f"{name}: {size} запросов, {elapsed:.6f} с, {size / elapsed:,.0f} запр./с".replace(",", " "))
    assert outputs[0] == outputs[1], "Две стратегии должны выдавать одинаковые результаты"


def self_check() -> None:
    trie = Trie()
    for word, count in (("book", 8), ("bee", 7), ("bat", 4), ("banana", 3), ("ball", 2), ("binary", 1)):
        trie.insert(word, count)
    expected = ["book", "bee", "bat", "banana", "ball"]
    assert trie.autocomplete("b") == trie.autocomplete_max_heap("b") == expected
    trie.insert("bell", 8)
    assert trie.autocomplete("b") == trie.autocomplete_max_heap("b")
    assert trie.delete("book") and not trie.search("book") and not trie.delete("book")
    assert trie.autocomplete("b") == trie.autocomplete_max_heap("b")
    assert trie.search("bee") and not trie.search("be") and trie.autocomplete("xyz") == []
    queue = PriorityQueue()
    queue.enqueue(Request("autocomplete", "b"), 0)
    queue.enqueue(Request("delete", "bat"), 1)
    queue.enqueue(Request("autocomplete", "ba"), 1)
    assert list(run_queue(trie, queue, trie.autocomplete)) == [
        (Request("delete", "bat"), True),
        (Request("autocomplete", "ba"), ["banana", "ball"]),
        (Request("autocomplete", "b"), ["bell", "bee", "banana", "ball", "binary"]),
    ]


def main():
    directory = Path(__file__).parent
    parser = argparse.ArgumentParser(description="Автодополнение и приоритетная обработка запросов")
    parser.add_argument("--words", type=Path, default=directory / "words.tsv")
    parser.add_argument("--requests", type=Path, default=directory / "requests.csv")
    parser.add_argument("--benchmark", action="store_true", help="Замерить 10 000 запросов")
    args = parser.parse_args()
    self_check()
    trie = load_words(args.words)
    queue = PriorityQueue()
    with args.requests.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            queue.enqueue(Request(row["action"], row["query"]), int(row["priority"]))
    for request, result in run_queue(trie, queue, trie.autocomplete):
        print(f"{request.action} {request.query!r} -> {result}")
    print("Проверки пройдены.")
    if args.benchmark:
        measure(load_words(args.words))


if __name__ == "__main__":
    main()
