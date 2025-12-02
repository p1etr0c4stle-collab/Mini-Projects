import math

# The maximizing player, in each turn, asks  “if I take this action, a new state will result.
# If the minimizing player plays optimally, what action can that player take to bring to the lowest
# value?” However, to answer this question, the maximizing player has to ask: “To know what the
# minimizing player will do, I need to simulate the same process in the minimizer’s mind: the
# minimizing player will try to ask: ‘if I take this action, what action can the maximizing player take
# to bring to the highest value?’”

# In this project, states are in "3×3 list-of-lists grid, containing: 'X', 'O', or None" format
# for instance: 
#    ['X', 'O', None]
#    [None, 'X', None]
#    ['O', None, None]

def players(s):
    # returns the player whose turn it is in state s.
    
    # Thr rule is:
    # Count X’s moves and O’s moves.
    # If X has played more, it’s O’s turn. Otherwise, it's X’s turn.

    x_count = sum(row.count('X') for row in s)
    o_count = sum(row.count('O') for row in s)

    if x_count > o_count:
        return 'O'
    else:
        return 'X'

def action(s):
    # returns set of all possible actions in state s.

    # action is represented as (row, column)
    
    actions = set()
    for i in range(3):
        for j in range(3):
            if s[i][j] is None:
                actions.add((i, j)) 

    return actions

def results(s, a):
    # returns the resulting state from applying action a to state s.
    
    if s[a[0]][a[1]] is not None:
        raise Exception("Invalid action: Cell is already occupied.")
    new_state = [row[:] for row in s]  # Create a deep copy of the state
    new_state[a[0]][a[1]] = players(s)
    return new_state

def winner(s):
    # Check rows
    for i in range(3):
        if s[i][0] == s[i][1] == s[i][2] and s[i][0] is not None:
            return s[i][0]

    # Check columns
    for j in range(3):
        if s[0][j] == s[1][j] == s[2][j] and s[0][j] is not None:
            return s[0][j]

    # Check diagonals
    if s[0][0] == s[1][1] == s[2][2] and s[0][0] is not None:
        return s[0][0]

    if s[0][2] == s[1][1] == s[2][0] and s[0][2] is not None:
        return s[0][2]

    return None

def terminal(s):
    # Someone won
    if winner(s) is not None:
        return True

    # No empty cells → draw → terminal
    for row in s:
        if None in row:
            return False

    return True
            

def utility(s):
    w = winner(s)
    if w == 'X':
        return 1
    elif w == 'O':
        return -1
    else:
        return 0

def min_value(s):
    v = math.inf
    if terminal(s):
        return utility(s)
    for a in action(s):
        v = min(v, max_value(results(s, a)))
    return v

def max_value(s):
    v = -math.inf
    if terminal(s):
        return utility(s)
    for a in action(s):
        v = max(v, min_value(results(s, a)))
    return v



