/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3825
 * Dataset record id: teacher::codenet_92902251870024a8_variant_b::grounded_direct_v1
 * sample_id: codenet_92902251870024a8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int compute_queen_threat_map(const int *board, int n, int *threat) {
    if (!board || !threat || n <= 0) {
        return -1;
    }

    int directed_conflicts = 0;

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            threat[r * n + c] = 0;
        }
    }

    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            int src = r * n + c;
            if (board[src] != 1) {
                continue;
            }

            for (int k = 0; k < n; ++k) {
                if (k != c) {
                    int idx = r * n + k;
                    threat[idx] += 1;
                    if (board[idx] == 1) {
                        directed_conflicts++;
                    }
                }
                if (k != r) {
                    int idx = k * n + c;
                    threat[idx] += 1;
                    if (board[idx] == 1) {
                        directed_conflicts++;
                    }
                }
            }

            for (int i = r - 1, j = c - 1; i >= 0 && j >= 0; --i, --j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }
            for (int i = r + 1, j = c + 1; i < n && j < n; ++i, ++j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }
            for (int i = r - 1, j = c + 1; i >= 0 && j < n; --i, ++j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }
            for (int i = r + 1, j = c - 1; i < n && j >= 0; ++i, --j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }

            threat[src] = -1;
        }
    }

    return directed_conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_queen_threat_map(const int *board, int n, int *threat)
{
    if (!board || !threat || n <= 0) {
        return -1;
    }

    int directed_conflicts = 0;
    int total = n * n;

    for (int i = 0; i < total;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(total - i));
        vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8((int32_t *)(threat + i), vz, vl);
        i += (int)vl;
    }

    for (int r = 0; r < n; ++r) {
        int row_base = r * n;
        for (int c = 0; c < n; ++c) {
            int src = row_base + c;
            if (board[src] != 1) {
                continue;
            }

            int k = 0;
            while (k < c) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(c - k));
                vint32m8_t vt = __riscv_vle32_v_i32m8((const int32_t *)(threat + row_base + k), vl);
                vt = __riscv_vadd_vx_i32m8(vt, 1, vl);
                __riscv_vse32_v_i32m8((int32_t *)(threat + row_base + k), vt, vl);
                k += (int)vl;
            }

            k = c + 1;
            while (k < n) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(n - k));
                vint32m8_t vt = __riscv_vle32_v_i32m8((const int32_t *)(threat + row_base + k), vl);
                vt = __riscv_vadd_vx_i32m8(vt, 1, vl);
                __riscv_vse32_v_i32m8((int32_t *)(threat + row_base + k), vt, vl);
                k += (int)vl;
            }

            for (k = 0; k < c; ++k) {
                if (board[row_base + k] == 1) {
                    directed_conflicts++;
                }
            }
            for (k = c + 1; k < n; ++k) {
                if (board[row_base + k] == 1) {
                    directed_conflicts++;
                }
            }

            for (k = 0; k < n; ++k) {
                if (k != r) {
                    int idx = k * n + c;
                    threat[idx] += 1;
                    if (board[idx] == 1) {
                        directed_conflicts++;
                    }
                }
            }

            for (int i = r - 1, j = c - 1; i >= 0 && j >= 0; --i, --j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }
            for (int i = r + 1, j = c + 1; i < n && j < n; ++i, ++j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }
            for (int i = r - 1, j = c + 1; i >= 0 && j < n; --i, ++j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }
            for (int i = r + 1, j = c - 1; i < n && j >= 0; ++i, --j) {
                int idx = i * n + j;
                threat[idx] += 1;
                if (board[idx] == 1) {
                    directed_conflicts++;
                }
            }

            threat[src] = -1;
        }
    }

    return directed_conflicts;
}
