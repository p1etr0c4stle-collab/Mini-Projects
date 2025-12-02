# Used for testing and demoing purposes only

import numpy as np
import copy

variables = np.array(["X1", "X2", "X3"])
domains = np.array([np.arange(1, 4) for _ in variables], dtype=object)

def not_equal(val1, val2):
    if val1 is None or val2 is None:
        return True
    return val1 != val2

constraints = np.array([
    ("X1", "X2", not_equal),
    ("X2", "X3", not_equal),
    ("X1", "X3", not_equal)
], dtype=object)


def index_of(var):
    """Return index of var in variables array."""
    idx = np.where(variables == var)[0]
    if idx.size == 0:
        raise ValueError(f"Unknown variable: {var}")
    return idx[0]


def domain_clone(dom):
    """Deep copy of domains array (dtype=object with arrays inside)."""
    return copy.deepcopy(dom)


def revise(domains_local, Xi, Xj, constraint_func):
    """
    Try to prune domain of Xi given constraint with Xj.
    domains_local: numpy array dtype=object (array of arrays) - mutated in place.
    Returns True if changed (revised), False otherwise.
    """
    revised = False
    i = index_of(Xi)
    j = index_of(Xj)
    dom_i = domains_local[i]
    dom_j = domains_local[j]

    for x in dom_i.copy():
        has_support = any(constraint_func(x, y) for y in dom_j)
        if not has_support:
            domains_local[i] = np.delete(domains_local[i], np.where(domains_local[i] == x))
            revised = True

    return revised


def ac3(domains_in):
    """
    Run AC-3 on a copy of the provided domains.
    Returns (True, pruned_domains) if successful, or (False, None) if a domain is emptied.
    Also prints propagation steps showing what changed.
    """
    domains_local = domain_clone(domains_in)

    queue = [(Xi, Xj, func) for Xi, Xj, func in constraints] + [(Xj, Xi, func) for Xi, Xj, func in constraints]

    step = 0
    while queue:
        Xi, Xj, constraint_func = queue.pop(0)
        step += 1
        old_dom = domains_local[index_of(Xi)].copy()

        if revise(domains_local, Xi, Xj, constraint_func):
            new_dom = domains_local[index_of(Xi)]
            print(f"Propagation step {step}: Revised {Xi} based on {Xj}")
            print(f"  Domain {Xi}: {old_dom.tolist()} -> {new_dom.tolist()}")

            if len(domains_local[index_of(Xi)]) == 0:
                print(f"  Domain of {Xi} became empty. AC-3 fails.")
                return False, None

            for (Xk1, Xk2, c_func) in constraints:
                if Xk2 == Xi and Xk1 != Xj:
                    queue.append((Xk1, Xi, c_func))
                elif Xk1 == Xi and Xk2 != Xj:
                    queue.append((Xk2, Xi, c_func))

    return True, domains_local


def select_unassigned_variable(domains_local, assignment):
    """
    domains_local: current domains (numpy dtype=object)
    assignment: dict of assigned variables -> value
    Returns the variable name (string) to assign next.
    """
    unassigned = [v for v in variables if v not in assignment]
    best_var = None
    best_size = None
    for v in unassigned:
        size = len(domains_local[index_of(v)])
        if best_var is None or size < best_size:
            best_var = v
            best_size = size
    return best_var


def consistent_with_assignment(var, value, assignment):
    """
    Check whether assigning var=value is consistent with already assigned variables in assignment,
    according to all binary constraints.
    """
    for Xi, Xj, func in constraints:
        if Xi == var and Xj in assignment:
            if not func(value, assignment[Xj]):
                return False
        if Xj == var and Xi in assignment:
            if not func(assignment[Xi], value):
                return False
    return True


def backtrack(assignment, domains_in):
    """
    assignment: dict mapping variable->value (partial)
    domains_in: current domains (numpy dtype=object)
    Returns a complete assignment dict or None if failure.
    """
    if len(assignment) == len(variables):
        return assignment

    var = select_unassigned_variable(domains_in, assignment)

    for value in domains_in[index_of(var)].copy():
        if not consistent_with_assignment(var, value, assignment):
            continue

        local_assignment = assignment.copy()
        local_assignment[var] = value

        local_domains = domain_clone(domains_in)
        local_domains[index_of(var)] = np.array([value])

        success, pruned_domains = ac3(local_domains)
        if not success:
            continue

        result = backtrack(local_assignment, pruned_domains)
        if result is not None:
            return result

    return None


if __name__ == "__main__":
    print("Initial domains:")
    for v in variables:
        print(f"  {v}: {domains[index_of(v)].tolist()}")

    solution = backtrack({}, domains)
    if solution is not None:
        print("\nSolution found:")
        for v in variables:
            print(f"  {v} = {solution[v]}")
    else:
        print("\nNo solution found.")
