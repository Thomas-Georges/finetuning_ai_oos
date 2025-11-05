#!/usr/bin/env python3
"""
Ultra-fast Fibonacci sequence calculator with multiple optimized implementations.
"""

import time
from functools import lru_cache


def fib_iterative(n):
    """
    Fast iterative approach - O(n) time, O(1) space.
    Best for small to medium values of n.
    """
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b


def fib_matrix(n):
    """
    Matrix exponentiation approach - O(log n) time.
    Fastest method for very large values of n.

    Uses the matrix formula:
    [[F(n+1), F(n)  ],     [[1, 1],  ^n
     [F(n),   F(n-1)]]  =   [1, 0]]
    """
    if n <= 1:
        return n

    def matrix_mult(A, B):
        """Multiply two 2x2 matrices."""
        return [
            [A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]],
            [A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]]
        ]

    def matrix_power(M, p):
        """Compute matrix M raised to power p using fast exponentiation."""
        if p == 1:
            return M
        if p % 2 == 0:
            half = matrix_power(M, p // 2)
            return matrix_mult(half, half)
        else:
            return matrix_mult(M, matrix_power(M, p - 1))

    base_matrix = [[1, 1], [1, 0]]
    result_matrix = matrix_power(base_matrix, n)
    return result_matrix[0][1]


@lru_cache(maxsize=None)
def fib_memoized(n):
    """
    Memoized recursive approach - O(n) time with caching.
    Very fast due to caching, elegant code.
    """
    if n <= 1:
        return n
    return fib_memoized(n - 1) + fib_memoized(n - 2)


def fib_generator(limit):
    """
    Generator for Fibonacci sequence up to limit terms.
    Memory efficient for generating sequences.
    """
    a, b = 0, 1
    count = 0
    while count < limit:
        yield a
        a, b = b, a + b
        count += 1


def fib_binet(n):
    """
    Binet's formula - O(1) closed-form solution.
    Fast but has floating-point precision issues for large n (n > 70).
    """
    sqrt5 = 5 ** 0.5
    phi = (1 + sqrt5) / 2
    psi = (1 - sqrt5) / 2
    return int((phi ** n - psi ** n) / sqrt5)


# Try to import numba for JIT compilation (extreme speed)
try:
    from numba import jit

    @jit(nopython=True)
    def fib_numba(n):
        """
        JIT-compiled version using Numba - fastest pure computation.
        Requires: pip install numba
        """
        if n <= 1:
            return n
        a, b = 0, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        return b

    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False


def benchmark_all(n=30):
    """Benchmark all implementations."""
    print(f"\n{'='*70}")
    print(f"Fibonacci Benchmarks for n={n}")
    print(f"{'='*70}\n")

    methods = [
        ("Iterative (fast)", fib_iterative),
        ("Matrix Exponentiation (fastest for large n)", fib_matrix),
        ("Memoized Recursive", fib_memoized),
        ("Binet's Formula (O(1) but precision limited)", fib_binet),
    ]

    if NUMBA_AVAILABLE:
        # Warm up JIT
        fib_numba(10)
        methods.append(("Numba JIT Compiled (fastest)", fib_numba))

    results = []
    for name, func in methods:
        start = time.perf_counter()
        result = func(n)
        elapsed = time.perf_counter() - start
        results.append((name, elapsed, result))
        print(f"{name:45s}: {elapsed*1e6:10.3f} μs  |  Result: {result}")

    print(f"\n{'='*70}")
    fastest = min(results, key=lambda x: x[1])
    print(f"🏆 Fastest: {fastest[0]} ({fastest[1]*1e6:.3f} μs)")
    print(f"{'='*70}\n")


def main():
    """Main function with examples and benchmarks."""
    print("🚀 Ultra-Fast Fibonacci Calculator\n")

    # Example usage
    n = 20
    print(f"Computing Fibonacci({n}):")
    print(f"  Iterative:  {fib_iterative(n)}")
    print(f"  Matrix:     {fib_matrix(n)}")
    print(f"  Memoized:   {fib_memoized(n)}")
    print(f"  Binet:      {fib_binet(n)}")
    if NUMBA_AVAILABLE:
        print(f"  Numba JIT:  {fib_numba(n)}")

    # Generate first 15 numbers
    print(f"\nFirst 15 Fibonacci numbers:")
    print(list(fib_generator(15)))

    # Benchmarks
    benchmark_all(n=30)
    benchmark_all(n=100)

    # Large number test (matrix is fastest here)
    print("\n🔥 Large Number Test (n=1000):")
    start = time.perf_counter()
    large_fib = fib_matrix(1000)
    elapsed = time.perf_counter() - start
    print(f"Matrix method: {elapsed*1e6:.3f} μs")
    print(f"Result has {len(str(large_fib))} digits")

    if NUMBA_AVAILABLE:
        start = time.perf_counter()
        large_fib_numba = fib_numba(1000)
        elapsed = time.perf_counter() - start
        print(f"Numba method: {elapsed*1e6:.3f} μs")

    print("\n✨ Recommendations:")
    print("  • Small n (< 100):        Use iterative or numba (if available)")
    print("  • Large n (> 100):        Use matrix exponentiation")
    print("  • Repeated calls:         Use memoized version")
    print("  • Generating sequences:   Use generator")
    print("  • Maximum speed:          Install numba: pip install numba")


if __name__ == "__main__":
    main()
