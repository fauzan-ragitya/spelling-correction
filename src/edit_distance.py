"""Minimum edit distance with a dynamic programming (DP) table.

table[i][j] = distance between the first i characters of `source` and the first
j characters of `target`; the bottom-right cell is the full distance.

    sub_cost=1       standard Levenshtein (insert / delete / substitute)
    sub_cost=2       substitution counts as delete + insert (textbook version)
    transposition    also allow swapping two adjacent characters (Damerau)
"""


def edit_distance_table(source, target, sub_cost=1, transposition=False):
    m, n = len(source), len(target)
    table = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        table[i][0] = i                      # i deletions
    for j in range(1, n + 1):
        table[0][j] = j                      # j insertions

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            same = source[i - 1] == target[j - 1]
            best = min(table[i - 1][j] + 1,                               # delete
                       table[i][j - 1] + 1,                               # insert
                       table[i - 1][j - 1] + (0 if same else sub_cost))   # substitute
            if (transposition and i > 1 and j > 1
                    and source[i - 1] == target[j - 2]
                    and source[i - 2] == target[j - 1]):
                best = min(best, table[i - 2][j - 2] + 1)                 # transpose
            table[i][j] = best
    return table


def edit_distance(source, target, sub_cost=1, transposition=False):
    return edit_distance_table(source, target, sub_cost, transposition)[-1][-1]


def damerau_levenshtein(source, target):
    """Levenshtein plus adjacent transposition ('teh' -> 'the' costs 1)."""
    return edit_distance(source, target, transposition=True)


def backtrace(source, target, sub_cost=1, transposition=False):
    """List of edits (operation, source_chars, target_chars) from the DP table."""
    table = edit_distance_table(source, target, sub_cost, transposition)
    i, j, edits = len(source), len(target), []
    while i > 0 or j > 0:
        here = table[i][j]
        if (transposition and i > 1 and j > 1 and source[i - 1] == target[j - 2]
                and source[i - 2] == target[j - 1] and here == table[i - 2][j - 2] + 1):
            edits.append(("transpose", source[i - 2:i], target[j - 2:j]))
            i, j = i - 2, j - 2
        elif i and j and source[i - 1] == target[j - 1] and here == table[i - 1][j - 1]:
            edits.append(("match", source[i - 1], target[j - 1]))
            i, j = i - 1, j - 1
        elif i and j and here == table[i - 1][j - 1] + sub_cost:
            edits.append(("substitute", source[i - 1], target[j - 1]))
            i, j = i - 1, j - 1
        elif i and here == table[i - 1][j] + 1:
            edits.append(("delete", source[i - 1], ""))
            i -= 1
        else:
            edits.append(("insert", "", target[j - 1]))
            j -= 1
    return edits[::-1]