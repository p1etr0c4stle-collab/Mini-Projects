# csp_ac3.py
# Used for testing and demoing purposes only

import copy
from collections import deque
from typing import Callable, Dict, Iterable, List, Tuple, Any


def revise(xi: str, xj: str, domains: Dict[str, List[Any]], constraints: Callable[[str, Any, str, Any], bool]) -> bool:
    revised = False
    # iterate over a copy since we may remove items
    for val_i in domains[xi][:]:
        # if no y in domain[xj] satisfies the binary constraint between xi and xj, remove val_i
        supported = any(constraints(xi, val_i, xj, val_j) for val_j in domains[xj])
        if not supported:
            domains[xi].remove(val_i)
            revised = True
    return revised


def _build_neighbors(arcs: Iterable[Tuple[str, str]]) -> Dict[str, List[str]]:
    neighbors: Dict[str, List[str]] = {}
    for xi, xj in arcs:
        neighbors.setdefault(xi, [])
        neighbors.setdefault(xj, [])
        # neighbors in both directions (graph is undirected in terms of adjacency)
        if xj not in neighbors[xi]:
            neighbors[xi].append(xj)
        if xi not in neighbors[xj]:
            neighbors[xj].append(xi)
    return neighbors


def ac3(arcs: Iterable[Tuple[str, str]], domains: Dict[str, List[Any]], constraints: Callable[[str, Any, str, Any], bool]) -> bool:
    queue = deque((xi, xj) for xi, xj in arcs)
    neighbors = _build_neighbors(arcs)

    while queue:
        xi, xj = queue.popleft()
        if revise(xi, xj, domains, constraints):
            if not domains[xi]:
                return False
            # for every neighbor xk of xi except xj, add (xk, xi) back to the queue
            for xk in neighbors.get(xi, []):
                if xk == xj:
                    continue
                queue.append((xk, xi))
    return True


def select_unassigned_variable(variables: List[str], domains: Dict[str, List[Any]], assignment: Dict[str, Any]) -> str:
    unassigned = [v for v in variables if v not in assignment]
    if not unassigned:
        return None
    # Pick the variable with the smallest domain size (tie-breaker: first encountered)
    return min(unassigned, key=lambda v: len(domains[v]))


def _is_consistent_with_assignment(var: str, val: Any, assignment: Dict[str, Any], constraints: Callable[[str, Any, str, Any], bool]) -> bool:
    for assigned_var, assigned_val in assignment.items():
        if not constraints(var, val, assigned_var, assigned_val):
            return False
    return True


def backtracking_search(variables: List[str],
                        domains: Dict[str, List[Any]],
                        constraints: Callable[[str, Any, str, Any], bool],
                        arcs: Iterable[Tuple[str, str]]) -> Dict[str, Any]:


    def backtrack(current_domains: Dict[str, List[Any]], assignment: Dict[str, Any]) -> Dict[str, Any]:
        # If all variables assigned, return assignment
        if len(assignment) == len(variables):
            return dict(assignment)

        var = select_unassigned_variable(variables, current_domains, assignment)
        if var is None:
            return dict(assignment)  # guard, though above check should catch completeness

        # iterate over a copy of domain to avoid modification during loops
        for value in list(current_domains[var]):
            # check consistency with current partial assignment
            if not _is_consistent_with_assignment(var, value, assignment, constraints):
                continue

            new_domains = copy.deepcopy(current_domains)
            new_domains[var] = [value]
            if ac3(arcs, new_domains, constraints):
                if any(len(new_domains[v]) == 0 for v in variables):
                    continue

                # Update assignment and recurse
                assignment[var] = value
                result = backtrack(new_domains, assignment)
                if result is not None:
                    return result
                # undo assignment
                assignment.pop(var, None)
            else:
                # AC-3 detected inconsistency; try next value
                continue

        return None

    start_domains = copy.deepcopy(domains)
    if not ac3(arcs, start_domains, constraints):
        return None
    return backtrack(start_domains, {})



# Tiny demo 
if __name__ == "__main__":
    # Toy CSP:
    # Variables: A, B, C
    # Domains: {1,2,3} each
    # Constraints:
    #   A != B
    #   B != C
    #   A < C

    variables = ["A", "B", "C"]
    domains = {v: [1, 2, 3] for v in variables}
    arcs = [(a, b) for a in variables for b in variables if a != b]

    def constraints(xi, vi, xj, vj):
        # enforce A != B, B != C, A < C
        if {xi, xj} == {"A", "B"}:
            return vi != vj
        if {xi, xj} == {"B", "C"}:
            return vi != vj
        if {xi, xj} == {"A", "C"}:
            if xi == "A" and xj == "C":
                return vi < vj
            if xi == "C" and xj == "A":
                return vj < vi
        return True

    solution = backtracking_search(variables, domains, constraints, arcs)
    print("Solution:", solution)
