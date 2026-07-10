/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6541
 * Dataset record id: teacher::codenet_1e6fad351ae0e21e_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1e6fad351ae0e21e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int select_local_consensus(int n, int trustSize, const int trust[][2], int radius, int neighborhood[n + 1][n + 1]) {
    if (n <= 0 || trustSize < 0 || neighborhood == 0 || (trustSize > 0 && trust == 0)) {
        return -1;
    }
    if (radius < 0) {
        radius = 0;
    }

    int incoming[n + 1];
    int outgoing[n + 1];
    int adjacency[n + 1][n + 1];
    int prefix[n + 1][n + 1];

    for (int i = 0; i <= n; ++i) {
        incoming[i] = 0;
        outgoing[i] = 0;
        for (int j = 0; j <= n; ++j) {
            adjacency[i][j] = 0;
            prefix[i][j] = 0;
            neighborhood[i][j] = 0;
        }
    }

    for (int i = 0; i < trustSize; ++i) {
        int from = trust[i][0];
        int to = trust[i][1];
        if (from < 1 || from > n || to < 1 || to > n) {
            continue;
        }
        adjacency[from][to] += 1;
        outgoing[from] += 1;
        incoming[to] += 1;
    }

    for (int r = 1; r <= n; ++r) {
        int rowSum = 0;
        for (int c = 1; c <= n; ++c) {
            rowSum += adjacency[r][c];
            prefix[r][c] = prefix[r - 1][c] + rowSum;
        }
    }

    for (int r = 1; r <= n; ++r) {
        int top = r - radius;
        int bottom = r + radius;
        if (top < 1) {
            top = 1;
        }
        if (bottom > n) {
            bottom = n;
        }

        for (int c = 1; c <= n; ++c) {
            int left = c - radius;
            int right = c + radius;
            if (left < 1) {
                left = 1;
            }
            if (right > n) {
                right = n;
            }

            neighborhood[r][c] =
                prefix[bottom][right]
                - prefix[top - 1][right]
                - prefix[bottom][left - 1]
                + prefix[top - 1][left - 1];
        }
    }

    int bestPerson = -1;
    long long bestValue = 0;

    for (int p = 1; p <= n; ++p) {
        long long value = (long long)neighborhood[p][p] * 3
                        + (long long)incoming[p] * 2
                        - (long long)outgoing[p];

        for (int block = 1; block <= n; block += 8) {
            int end = block + 7;
            if (end > n) {
                end = n;
            }
            for (int k = block; k <= end; ++k) {
                value += neighborhood[k][p];
                value -= neighborhood[p][k];
            }
        }

        if (bestPerson == -1 || value > bestValue) {
            bestValue = value;
            bestPerson = p;
        }
    }

    return bestPerson;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_local_consensus(int n, int trustSize, const int trust[][2], int radius, int neighborhood[n + 1][n + 1])
{
    if (n <= 0 || trustSize < 0 || neighborhood == 0 || (trustSize > 0 && trust == 0)) {
        return -1;
    }
    if (radius < 0) {
        radius = 0;
    }

    int incoming[n + 1];
    int outgoing[n + 1];
    int adjacency[n + 1][n + 1];
    int prefix[n + 1][n + 1];

    for (int i = 0; i <= n; ++i) {
        incoming[i] = 0;
        outgoing[i] = 0;
        int j = 0;
        while (j <= n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n + 1 - j));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&adjacency[i][j], z, vl);
            __riscv_vse32_v_i32m1((int32_t *)&prefix[i][j], z, vl);
            __riscv_vse32_v_i32m1((int32_t *)&neighborhood[i][j], z, vl);
            j += (int)vl;
        }
    }

    for (int i = 0; i < trustSize; ++i) {
        int from = trust[i][0];
        int to = trust[i][1];
        if (from < 1 || from > n || to < 1 || to > n) {
            continue;
        }
        adjacency[from][to] += 1;
        outgoing[from] += 1;
        incoming[to] += 1;
    }

    for (int r = 1; r <= n; ++r) {
        int rowSum = 0;
        for (int c = 1; c <= n; ++c) {
            rowSum += adjacency[r][c];
            prefix[r][c] = prefix[r - 1][c] + rowSum;
        }
    }

    for (int r = 1; r <= n; ++r) {
        int top = r - radius;
        int bottom = r + radius;
        if (top < 1) {
            top = 1;
        }
        if (bottom > n) {
            bottom = n;
        }

        int leftBound = radius + 1;
        int rightBound = n - radius;

        if (leftBound <= rightBound) {
            for (int c = 1; c < leftBound; ++c) {
                int left = c - radius;
                int right = c + radius;
                if (left < 1) {
                    left = 1;
                }
                if (right > n) {
                    right = n;
                }
                neighborhood[r][c] =
                    prefix[bottom][right]
                    - prefix[top - 1][right]
                    - prefix[bottom][left - 1]
                    + prefix[top - 1][left - 1];
            }

            int c = leftBound;
            while (c <= rightBound) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(rightBound - c + 1));
                vint32m1_t v_br = __riscv_vle32_v_i32m1((const int32_t *)&prefix[bottom][c + radius], vl);
                vint32m1_t v_tr = __riscv_vle32_v_i32m1((const int32_t *)&prefix[top - 1][c + radius], vl);
                vint32m1_t v_bl = __riscv_vle32_v_i32m1((const int32_t *)&prefix[bottom][c - radius - 1], vl);
                vint32m1_t v_tl = __riscv_vle32_v_i32m1((const int32_t *)&prefix[top - 1][c - radius - 1], vl);

                vint32m1_t v_neg_tr = __riscv_vmul_vx_i32m1(v_tr, -1, vl);
                vint32m1_t v_neg_bl = __riscv_vmul_vx_i32m1(v_bl, -1, vl);

                vint32m1_t v_sum = __riscv_vadd_vv_i32m1(v_br, v_tl, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_neg_tr, vl);
                v_sum = __riscv_vadd_vv_i32m1(v_sum, v_neg_bl, vl);

                __riscv_vse32_v_i32m1((int32_t *)&neighborhood[r][c], v_sum, vl);
                c += (int)vl;
            }

            for (int c = rightBound + 1; c <= n; ++c) {
                int left = c - radius;
                int right = c + radius;
                if (left < 1) {
                    left = 1;
                }
                if (right > n) {
                    right = n;
                }
                neighborhood[r][c] =
                    prefix[bottom][right]
                    - prefix[top - 1][right]
                    - prefix[bottom][left - 1]
                    + prefix[top - 1][left - 1];
            }
        } else {
            for (int c = 1; c <= n; ++c) {
                int left = c - radius;
                int right = c + radius;
                if (left < 1) {
                    left = 1;
                }
                if (right > n) {
                    right = n;
                }
                neighborhood[r][c] =
                    prefix[bottom][right]
                    - prefix[top - 1][right]
                    - prefix[bottom][left - 1]
                    + prefix[top - 1][left - 1];
            }
        }
    }

    int bestPerson = -1;
    long long bestValue = 0;

    for (int p = 1; p <= n; ++p) {
        long long value = (long long)neighborhood[p][p] * 3
                        + (long long)incoming[p] * 2
                        - (long long)outgoing[p];

        for (int block = 1; block <= n; block += 8) {
            int end = block + 7;
            if (end > n) {
                end = n;
            }
            for (int k = block; k <= end; ++k) {
                value += neighborhood[k][p];
                value -= neighborhood[p][k];
            }
        }

        if (bestPerson == -1 || value > bestValue) {
            bestValue = value;
            bestPerson = p;
        }
    }

    return bestPerson;
}
